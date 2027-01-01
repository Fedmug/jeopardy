"""Screen layout detectors for 16:9 NTV recordings."""

import json
import subprocess
from functools import cache as memoize
import numpy as np
import cv2

from .speech import identify, write

FPS = 5
OCR_VERSION = 2


def frames(source, work):
    work.mkdir(parents=True, exist_ok=True)
    meta = work / "frames.json"
    key = dict(**identify(source), fps=FPS)
    target = work / "frames.bgr"
    if meta.exists() and json.loads(meta.read_bytes()) != key:
        raise ValueError("Recording mismatch")
    pending = work / "frames-source.json"
    if pending.exists() and json.loads(pending.read_bytes()) != key:
        raise ValueError("Different partial frame cache")
    if not meta.exists() or not target.exists():
        if not pending.exists() and target.exists():
            raise ValueError("Unknown partial frame cache")
        write(pending, key)
        stride = 320 * 180 * 3
        offset = (
            max(0, target.stat().st_size // stride // FPS - 2) if target.exists() else 0
        )
        with target.open("r+b" if target.exists() else "wb") as out:
            out.seek(offset * stride * FPS)
            out.truncate()
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-threads",
                    "3",
                    "-skip_frame",
                    "noref",
                    "-ss",
                    str(offset),
                    "-i",
                    str(source),
                    "-an",
                    "-filter_threads",
                    "1",
                    "-vf",
                    f"fps={FPS},scale=320:180:flags=fast_bilinear",
                    "-pix_fmt",
                    "bgr24",
                    "-f",
                    "rawvideo",
                    "-",
                ],
                stdout=out,
                check=True,
            )
        write(meta, key)
    return np.memmap(target, dtype="uint8", mode="r").reshape(-1, 180, 320, 3)


CENTERS = [27, 52, 77, 102, 127, 152]
COLUMNS = [126, 164, 202, 240, 278]


# Earlier widescreen broadcasts filmed the screen at a slight angle.
# Map the outer corners of the six rows to the standard preview coordinates.
COMPACT_BOARD = cv2.getPerspectiveTransform(
    np.float32([[30, 18], [288, 21], [289, 156], [31, 159]]),
    np.float32([[24, 16], [296, 16], [296, 163], [24, 163]]),
)
COMPACT_CENTERS = [29, 53, 77, 100, 124, 148]


def compact_selection(frame):
    if np.mean(frame[26:155:5, 38:104:5, 1] > 145) < 0.70:
        return
    return board(cv2.warpPerspective(frame, COMPACT_BOARD, (320, 180)), compact=True)


def board(frame, *, compact=False):
    # Neutral panels at the left, yellow highlight, then the chosen value or icon.
    strip = frame[19:161:25, 27:101:4, :]
    # The compact board has cyan panels and sometimes fades to the question
    # before the yellow highlight reaches full saturation.
    blue_limit = 145 if compact else 110
    if np.count_nonzero(strip[:, :, 1 if compact else 2] > 160) < 90:
        return
    if np.count_nonzero(strip[:, :, 0] > 155) < 73:
        return
    topics = frame[20:161:25, 28:99:3, :].astype(int)
    yellow = np.mean((topics[:, :, 2] > 170) & (topics[:, :, 0] < blue_limit), axis=1)
    amounts = frame[20:161:25, 112:301, :].reshape(6, 189, 3).astype(int)
    col = np.array(
        [
            (
                (amounts[:, x - 123 : x - 101, 2] > 175)
                & (amounts[:, x - 123 : x - 101, 0] < blue_limit - 5)
            ).mean(axis=1)
            for x in COLUMNS
        ]
    ).T
    row = int(yellow.argmax())
    if yellow[row] > 0.32 and col[row].max() > 0.55 and (col > 0.5).sum() == 1:
        return dict(row=row, col=int(col[row].argmax()), kind="normal")
    if compact:
        # A promo can cover the top scanline. During a fade even the last
        # visible frame may only have a pale highlight (2169, round one).
        # Require a single warm price and a matching warm title in its row.
        panels = np.stack([frame[y - 6 : y + 7] for y in CENTERS])
        warmth = panels[:, :, :, 2].astype(np.int16) - panels[:, :, :, 0]
        titles = warmth[:, :, 43:99].mean(axis=(1, 2))
        prices = np.stack(
            [warmth[:, :, x - 10 : x + 10].mean(axis=(1, 2)) for x in COLUMNS],
            axis=1,
        )
        hits = np.argwhere(prices > 12)
        if len(hits) == 1:
            r, c = map(int, hits[0])
            if titles[r] > 15 and np.count_nonzero(titles > 15) == 1:
                return dict(row=r, col=c, kind="normal")
    if (amounts[:, :, 1] > 155).mean() > 0.78:
        cells = np.array(
            [
                np.count_nonzero(frame[y - 6 : y + 7, x - 15 : x + 15, 1] < 125)
                for y in CENTERS
                for x in COLUMNS
            ]
        )
        if (cells > 30).sum() == 1 and cells.max() < 145:
            row, col = divmod(int(cells.argmax()), 5)
            return dict(row=row, col=col, kind="normal")
    icon = frame[46:132, 158:243, :]
    if (icon[:, :, 1] < 38).mean() > 0.48 and (icon[:, :, 2] > 190).mean() > 0.06:
        return dict(
            row=row if yellow[row] > 0.35 else None,
            col=None,
            kind="auction" if yellow[row] > 0.35 else "cat",
        )


def screen(frame):
    # Dark green full-screen captions. Blank borders exclude wide studio shots.
    roi = frame[16:164:3, 22:298:3]
    b, g, r = cv2.split(roi)
    if np.mean((g > r) & (g < 160) & (b < 155)) < 0.80:
        return False
    yellow = (r > 175) & (g > 145) & (b < 125)
    if yellow.sum() <= 25:
        return False
    # A small centred coat of arms can also contain yellow on a green field.
    # Caption letters have no large patches of saturated red.
    return (
        np.ptp(np.where(yellow)[1]) >= 37
        or np.count_nonzero(r.astype(int) - g > 90) < 18
    )


def board_offset(frame):
    """Track the horizontal seams above the six topic panels, in preview pixels."""
    return min(
        (-4, 0), key=lambda dy: frame[14 + dy : 140 + dy : 25, 30:100:4, 1].mean()
    )


def selection(frame):
    event = board(frame)
    # In some recordings even adjacent plays use different camera positions.
    if event is None and np.count_nonzero(frame[15:156:25, 27:101:4, 2] > 160) >= 90:
        event = board(np.roll(frame, 4, axis=0))
    return event


def detect(movies, *, compact=False):
    events = []
    captions = []
    for i, frame in enumerate(movies):
        event = compact_selection(frame) if compact else selection(frame)
        if event:
            if events and (
                i - events[-1]["last"] < FPS * 6
                or (
                    event["kind"] != "normal"
                    and event["kind"] == events[-1]["kind"]
                    and event["row"] == events[-1]["row"]
                    and (
                        i - events[-1]["first"] < FPS * 40
                        or (
                            event["kind"] == "auction"
                            and i - events[-1]["first"] < FPS * 75
                            # Returning to the completed stack of coins during
                            # bidding/reading, not a new opening animation.
                            and np.count_nonzero(frame[47:79, 170:231, 2] > 190) > 100
                        )
                    )
                    # An intervening price board starts a new selection even
                    # when two bags follow one another in under 40 seconds.
                    and not any(
                        (g := grid(movies[j])) is not None and g.sum() >= 3
                        for j in range(events[-1]["last"] + 1, i)
                    )
                )
            ):
                events[-1]["last"] = i
                if event["kind"] != "normal":
                    events[-1].update(event)
            else:
                events.append(dict(first=i, last=i, **event))
        if screen(frame):
            if captions and i - captions[-1][1] <= 3:
                captions[-1][1] = i
            else:
                captions.append([i, i])
    return events, [(a, b) for a, b in captions if b - a >= 3]


def grid(frame):
    """Read which values are still in play in a full, unhighlighted board."""
    if (
        np.mean(frame[20:161:25, 28:300, 1] > 160) < 0.70
        or np.mean(frame[20:161:25, 28:300, 0] > 150) < 0.67
    ):
        return None
    return np.array(
        [
            [
                np.count_nonzero(frame[y - 6 : y + 7, x - 15 : x + 15, 1] < 125) > 32
                for x in COLUMNS
            ]
            for y in CENTERS
        ]
    )


def schedule(movies):
    events, captions = detect(movies)
    compact = False
    if len(events) < 60:
        alternate, alternate_captions = detect(movies, compact=True)
        if 60 <= len(alternate) <= 90:
            events, captions = alternate, alternate_captions
            compact = True
    boards = []
    if not compact:
        for i, frame in enumerate(movies):
            g = grid(frame)
            if g is not None and g.sum() >= 2:
                boards.append((i, g))
    if not 60 <= len(events) <= 90:
        raise ValueError(
            f"На табло найдено выборов: {len(events)}. Проверьте полноту записи и расположение табло."
        )

    # Jointly choose two breaks. A long auction or advert inside a round
    # must not force the last round to exceed the 30 playable cells.
    def break_score(pair):
        gaps = sum(events[k]["first"] - events[k - 1]["last"] for k in pair)
        repeats = 0
        for start, end in zip((0, *pair), (*pair, len(events))):
            cells = [
                (e["row"], e["col"])
                for e in events[start:end]
                if e["kind"] == "normal" and e["col"] is not None
            ]
            repeats += len(cells) - len(set(cells))
        return gaps - repeats * 5 * FPS

    pairs = [
        (a, b)
        for a in range(20, 31)
        for b in range(a + 20, a + 31)
        if 20 <= len(events) - b <= 30
    ]
    starts = [0, *max(pairs, key=break_score)]
    rounds = []
    single_rounds = []
    for start, end in zip(starts, starts[1:] + [len(events)]):
        t = events[start]["first"]
        group = events[start:end]
        if compact:
            rounds.append(t)
            single_rounds.append(t)
            for event in group:
                row = event["row"]
                event["board_dy"] = (
                    COMPACT_CENTERS[row] - CENTERS[row] if row is not None else 0
                )
                event["compact"] = True
            continue
        normal = [movies[e["first"]] for e in group if e["kind"] == "normal"]
        singles = sum(
            (g := grid(np.roll(f, -board_offset(f), axis=0))) is not None
            and g.sum() <= 1
            for f in normal
        )
        candidates = [(i, g) for i, g in boards if t - 5 * FPS <= i < t + 180 * FPS]
        # A transition can look like a full grid for one frame. A shifted
        # grid cannot safely supply fixed-position OCR or auction prices.
        usable = (
            sum(g.sum() >= 15 for _, g in candidates) >= 2
            and sum(board_offset(f) == 0 for f in normal) >= len(normal) / 2
        )
        if not usable and singles >= 8 and singles > len(normal) / 2:
            single_rounds.append(t)
            for event in group:
                event["board_dy"] = board_offset(movies[event["first"]])
            # Stable round key for the six topics collected from separate shots.
            rounds.append(t)
            continue
        if not candidates:
            raise ValueError(f"Missing full board at {t/FPS}")

        def score(item):
            i, g = item
            f = movies[i]
            labels = sum(
                np.count_nonzero(f[y - 8 : y + 8, 26:103, 1] < 130) > 15
                for y in CENTERS
            )
            return (
                labels * 5
                + int(g.sum())
                - np.count_nonzero(f[20:161:25, 28:300, 0] < 150) // 8
            )

        rounds.append(max(candidates, key=score)[0])
    for number, event in enumerate(events):
        i = event["first"]
        rnd = sum(start <= number for start in starts)
        event["round"] = rnd
        if event["kind"] == "auction" and "board_dy" not in event:
            # Repeated price cells in the special-effect animation are not new plays.
            row = event["row"]
            past = [g for t, g in boards if i - 5 * FPS <= t < i and g[row].any()]
            future = [(t, g) for t, g in boards if i + 6 * FPS < t < i + 115 * FPS]
            if past:
                available = set(map(int, np.flatnonzero(past[0][row])))
                following = [
                    e
                    for e in events[number + 1 :]
                    if e["row"] == row
                    and e["col"] is not None
                    and e["first"] < i + 115 * FPS
                ]
                candidates = available - {e["col"] for e in following}
                if future:
                    t, g = future[0]
                    remaining = set(map(int, np.flatnonzero(g[row])))
                    if remaining <= available:
                        candidates -= remaining
                if len(candidates) == 1:
                    event["col"] = candidates.pop()
                    event["price_inferred"] = True
        if event["col"] is not None:
            event["price"] = 100 * rnd * (event["col"] + 1)
    if not events:
        raise ValueError("No selections detected")
    finals = [(a, b) for a, b in captions if a > events[-1]["last"] + 40 * FPS]
    if finals:
        a, b = max(finals, key=lambda p: p[1] - p[0])
        events.append(
            dict(first=a, last=a, round="final", kind="final", row=None, col=None)
        )
    for j, event in enumerate(events):
        event["stop"] = events[j + 1]["first"] if j + 1 < len(events) else len(movies)
        candidates = [
            (a, b) for a, b in captions if event["first"] <= a < event["stop"]
        ]
        if candidates:
            event["caption"] = candidates[0]
    for event in events:
        if event["kind"] != "auction" or event["col"] is not None:
            continue
        same = [
            other
            for other in events
            if other["round"] == event["round"] and other["row"] == event["row"]
        ]
        unplayed = set(range(5)) - {x["col"] for x in same}
        if len(unplayed) == 1 and len(same) == 5:
            event["col"] = unplayed.pop()
            event["price"] = 100 * event["round"] * (event["col"] + 1)
            event["price_inferred"] = True
    plan = dict(layout="ntv26", rounds=rounds, events=events)
    if single_rounds:
        plan["single_selection"] = True
        plan["single_rounds"] = single_rounds
    return plan


def highres(source, tick):
    # ffmpeg also handles interlaced recordings that fail OpenCV BGR conversion.
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "2",
            "-ss",
            str((tick + 0.5) / FPS),
            "-i",
            str(source),
            "-an",
            "-filter_threads",
            "1",
            "-frames:v",
            "1",
            "-vf",
            "scale=1280:720",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    return np.frombuffer(raw, np.uint8).reshape(720, 1280, 3)


def line_ranges(mask):
    """Attach isolated upper marks (ё, й) before discarding short bands."""
    rows = np.flatnonzero(np.count_nonzero(mask, axis=1) > 2)
    if not len(rows):
        return []
    bands = [
        (int(b[0]), int(b[-1]) + 1)
        for b in np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)
    ]
    result = []
    for top, bottom in reversed(bands):
        height = bottom - top
        if result:
            start, end = result[-1]
            body = end - start
            # The small band must sit directly over ink in the following line.
            if height <= body * 0.32 and start - bottom <= max(2, body * 0.25):
                marks = mask[top:bottom].any(axis=0)
                letters = mask[start:end].any(axis=0)
                if (marks & letters).sum() >= 0.5 * marks.sum():
                    result[-1] = (top, end)
                    continue
        if height >= 5:
            result.append((top, bottom))
    return result[::-1]


def read_lines(reader, mask):
    lines = []
    for top, bottom in line_ranges(mask):
        line = mask[top:bottom]
        x, y, w, h = cv2.boundingRect(line)
        if w < 8:
            continue
        crop = cv2.copyMakeBorder(
            255 - line[:, x : x + w], 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=255
        )
        words = reader.recognize(crop, detail=0, paragraph=False)
        lines.extend(words)
    return " ".join(lines)


def easy_reader():
    import easyocr
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    return easyocr.Reader(
        ["ru", "en"], gpu=False, detector=False, download_enabled=False, verbose=False
    )


def ocr(source, work, plan):
    reader = memoize(easy_reader)
    path = work / "ocr.json"
    version = work / "ocr-version.json"
    current = version.exists() and json.loads(version.read_bytes()) == OCR_VERSION
    cache = json.loads(path.read_bytes()) if current and path.exists() else {}
    if not current:
        write(path, {})
        write(version, OCR_VERSION)
    for i in plan["rounds"]:
        if str(i) in cache:
            continue
        if plan.get("single_selection") and i in plan.get(
            "single_rounds", plan["rounds"]
        ):
            cache[str(i)] = [""] * len(CENTERS)
            continue
        img = highres(source, i)
        topics = []
        for y in CENTERS:
            part = img[(y - 9) * 4 : (y + 10) * 4, 100:418]
            mask = cv2.inRange(part, (0, 0, 0), (145, 140, 140))
            if y == 152:
                mask[:, :42] = 0
            topics.append(read_lines(reader(), mask).capitalize())
        cache[str(i)] = topics
        write(path, cache)
        print(i, topics, flush=True)
    for e in plan["events"]:
        if e["row"] is not None and e["kind"] == "normal":
            board_key = str(plan["rounds"][e["round"] - 1])
            if not cache[board_key][e["row"]] or any(
                c in cache[board_key][e["row"]] for c in "@|=[]#"
            ):
                y = CENTERS[e["row"]] + e.get("board_dy", 0)
                img = highres(source, e["first"])
                left, right = (128, 432) if e.get("compact") else (100, 418)
                part = img[(y - 9) * 4 : (y + 10) * 4, left:right]
                yellow = part[:, :, 0].mean() < 135
                mask = (
                    cv2.inRange(part, (160, 205, 210), (255, 255, 255))
                    if yellow
                    else cv2.inRange(part, (0, 0, 0), (145, 140, 140))
                )
                if e["row"] == 5:
                    # The network logo overlaps the lower left corner.
                    mask[mask.shape[0] // 2 :, :102] = 0
                cache[board_key][e["row"]] = read_lines(reader(), mask).capitalize()
                write(path, cache)
        if not e.get("caption"):
            continue
        i = sum(e["caption"]) // 2
        if str(i) not in cache:
            img = highres(source, i)
            mask = cv2.inRange(img[50:670, 76:1204], (0, 135, 145), (150, 255, 255))
            cache[str(i)] = read_lines(reader(), mask)
            write(path, cache)
    return cache


def screen_shift(frame):
    # The feed may switch cameras between a price board and the illustration.
    # A dark photo can have a stronger lower edge than its upper edge.
    # Require a strong right border and a top seam at row 8 rather than 7.
    def seam(y):
        return np.mean(cv2.absdiff(frame[y - 1, 28:294], frame[y + 1, 28:294]))

    if (
        np.mean(cv2.absdiff(frame[19:163, 298], frame[19:163, 300])) > 55
        and seam(8) > seam(7) + 12
    ):
        return 0
    return max(
        (-4, 0),
        key=lambda dy: sum(
            np.mean(cv2.absdiff(frame[y + dy - 2, 28:294], frame[y + dy + 2, 28:294]))
            for y in (10, 168)
        ),
    )


def choice_sequence(movies, ticks):
    """Require four distinct close-ups followed by the matching 2x2 slide."""

    def slide(tick):
        frame = movies[tick]
        y = 9 + screen_shift(frame)
        # Reduce sensitivity to different resampling of detailed photos on the sheet.
        return cv2.GaussianBlur(frame[y : y + 158, 15:299], (5, 5), 1)

    for i in range(4, len(ticks)):
        sheet = slide(ticks[i])
        tiles = [
            sheet[y + 10 : y + 69, x + 20 : x + 122] for y in (0, 79) for x in (0, 142)
        ]
        for j, tick in enumerate(ticks[i - 4 : i]):
            small = cv2.resize(slide(tick), (142, 79), interpolation=cv2.INTER_AREA)
            scores = [cv2.absdiff(small[10:-10, 20:-20], tile).mean() for tile in tiles]
            if scores[j] > 32 or scores[j] + 4 >= min(scores[:j] + scores[j + 1 :]):
                break
        else:
            return ticks[i - 4 : i + 1]
    return []


def compact_choices(movies, event):
    # A numbered photo can look like another board selection (2169, Q4).
    # Search from the first detection, accepting only a verified 2x2 match.
    groups = []
    for i in range(event["first"], min(len(movies), event["stop"]) - 1):
        frame = movies[i]
        if (
            max(
                cv2.absdiff(frame[19:163, x - 2], frame[19:163, x + 2]).mean()
                for x in (292, 294)
            )
            < 50
        ):
            continue
        # Some slides last just three frames at the sampling rate.
        crop = frame[15:162, 25:290]
        if cv2.absdiff(crop, movies[i + 1, 15:162, 25:290]).mean() > 5:
            continue
        if not groups or i > groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(i)
    ticks = [(g[0] + g[-1] + 1) // 2 for g in groups if len(g) >= 2]
    if len(ticks) < 5:
        return []
    normalized = {
        t: cv2.warpPerspective(movies[t], COMPACT_BOARD, (320, 180)) for t in ticks
    }
    return choice_sequence(normalized, ticks)


def alternate_screen(frame):
    """Detect the narrower camera crop independently of the price board."""

    def seam(y):
        return cv2.absdiff(frame[y - 1, 28:294], frame[y + 1, 28:294]).mean()

    top = max(seam(8), seam(9), seam(10))
    if top < 26 or top < seam(6) + 8:
        return False
    sides = [
        max(
            cv2.absdiff(frame[19:163, x - 1], frame[19:163, x + 1]).mean()
            for x in positions
        )
        for positions in ((13, 14, 15), (298, 299, 300))
    ]
    edges = [top, max(seam(166), seam(167), seam(168)), *sides]
    return min(edges) >= 12 and np.mean(edges) >= 32


def compact_music_card(frame):
    """A bright central note panel with two thin lines on its dark left margin."""
    if frame[44:134, 117:206, 1].mean() < 100:
        return False
    for y in (67, 113):
        profile = frame[y - 6 : y + 7, 40:112, 1].mean(axis=1)
        if profile.max() - np.median(profile) < 45:
            return False
    return True


def pictures(movies, event):
    """Candidate stills on the large screen, excluding titles, boards and studio shots."""
    if event.get("compact") and event["kind"] == "cat":
        choices = compact_choices(movies, event)
        if choices:
            return choices
    samples = []
    for i in range(event["last"] + 2, min(len(movies) - 3, event["stop"] - 2), 2):
        frame = movies[i]
        crop = frame[13:167, 19:301]
        if screen(frame) and np.mean(crop[:, :, 0] > crop[:, :, 2]) > 0.7:
            continue
        if grid(frame) is not None and (
            "board_dy" not in event
            or frame[14 + board_offset(frame) : 140 : 25, 30:290, 1].mean() < 120
        ):
            continue
        # The picture fills the central rectangle. The broadcast surround is blue.
        if np.mean(cv2.absdiff(crop, movies[i + 2, 13:167, 19:301])) > 5:
            continue
        adaptive = "board_dy" in event
        dy = screen_shift(frame) if adaptive else 0
        if event.get("compact"):
            rows, columns = (14, 164), (24, 294)
        elif adaptive:
            rows = (10 + dy, 168 + dy)
            columns = (15, 302) if dy else (14, 300)
        else:
            rows, columns = (11, 169), (17, 303)
        edges = [
            np.mean(cv2.absdiff(frame[y - 2, 28:294], frame[y + 2, 28:294]))
            for y in rows
        ]
        sides = [
            np.mean(cv2.absdiff(frame[19:163, x - 2], frame[19:163, x + 2]))
            for x in columns
        ]
        if event.get("compact"):
            # The right edge stays bright even for dark or blue-tinted photos.
            if sides[1] < 50:
                # A caption can be followed by an illustrated answer. Don't
                # search the inset border on the caption itself or its intro.
                if event.get("caption") and i <= event["caption"][1]:
                    continue
                sides[1] = cv2.absdiff(frame[19:163, 290], frame[19:163, 294]).mean()
                blue, green, red = frame[30:140, 295:300].mean(axis=(0, 1))
                # The surround can turn dark green between rounds. Require
                # a stronger seam and reject plain black padding.
                dark_green = max(blue, green, red) < 40 and green - red > 5
                if blue - red < 25 and not (dark_green and sides[1] >= 80):
                    continue
            if sides[1] < 50 or min(edges + sides) < 12 or np.mean(edges + sides) < 34:
                continue
            if compact_music_card(frame):
                continue
        elif (
            min(edges + sides) < (12 if adaptive else 18) or np.mean(edges + sides) < 45
        ):
            if not alternate_screen(frame):
                continue
        if np.std(crop) < 27 or (
            not event.get("compact") and np.mean(crop[:, :, 0] > crop[:, :, 2]) > 0.95
        ):
            continue
        if (
            not samples
            or i - samples[-1][-1] > (2 if event["kind"] == "cat" else 4)
            or (
                event["kind"] == "cat"
                and np.mean(cv2.absdiff(crop, movies[samples[-1][-1], 13:167, 19:301]))
                > 15
            )
        ):
            samples.append([])
        samples[-1].append(i)
    import imagehash
    from PIL import Image

    if event["kind"] == "cat" and len(samples) >= 5:
        # Even a very brief overview is usable if all four quadrants match.
        choices = choice_sequence(movies, [g[len(g) // 2] for g in samples])
        if choices:
            return choices
    unique = []
    hashes = []
    for group in samples:
        if len(group) < 2 or (
            event["kind"] != "cat" and group[0] > event["last"] + FPS * 40
        ):
            continue
        tick = group[len(group) // 2]
        dy = screen_shift(movies[tick]) if adaptive else 0
        fingerprint = imagehash.phash(
            Image.fromarray(movies[tick, 13 + dy : 167 + dy, 19:301, ::-1])
        )
        if event["kind"] == "cat" and unique:
            # The same covered slide may appear twice before the reveal.
            # A small changed patch can leave the global hash identical.
            first = movies[unique[0], 13:167, 19:301]
            diff = cv2.absdiff(first, movies[tick, 13:167, 19:301])
            changed = np.mean(diff.max(axis=2) > 35)
            if changed < 0.003:
                continue
        elif any(fingerprint - h <= 7 for h in hashes):
            continue
        unique.append(tick)
        hashes.append(fingerprint)
    if event["kind"] == "cat" and len(unique) > 2:
        return choice_sequence(movies, unique) or [unique[0], unique[-1]]
    return unique


def compact_screen(image):
    h, w = image.shape[:2]
    scale = np.diag([w / 320, h / 180, 1])
    matrix = scale @ COMPACT_BOARD @ np.linalg.inv(scale)
    left, top = round(w * 18 / 320), round(h * 12 / 180)
    matrix[:2] -= np.outer([left, top], matrix[2])
    size = round(w * 282 / 320), round(h * 155 / 180)
    return cv2.warpPerspective(image, matrix, size), matrix


def extract_pictures(source, work, ticks, *, previews=None, compact=False):
    cache = work / "stills"
    cache.mkdir(exist_ok=True)
    for tick in ticks:
        file = cache / f"{tick}.jpg"
        if not file.exists():
            img = highres(source, tick)
            if compact:
                crop, _ = compact_screen(img)
            elif previews is not None:
                dy = screen_shift(previews[tick]) * 4
                crop = img[44 + dy : 668 + dy, 68:1200]
            else:
                crop = img[46:674, 70:1210]
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError(f"Cannot encode frame {tick}")
            tmp = file.with_suffix(".tmp")
            tmp.write_bytes(buf.tobytes())
            tmp.replace(file)


def content_rect(image):
    """Find matching edges of a centred photo on blue-green studio padding."""
    height, width = image.shape[:2]
    # Compare opposing borders independently: the studio gradient runs left to right.
    for vertical, view in [(True, image), (False, image.transpose(1, 0, 2))]:
        a, b = view.shape[:2]
        band = view[a // 12 : 4 * a // 5].astype(np.int16)
        blue, green, red = band.transpose(2, 0, 1)
        padding = ((blue - red > 17) & (green - red > 9) & (blue >= green - 14)).mean(
            axis=0
        )
        boundary = np.abs(band[:, 4:] - band[:, :-4]).mean(axis=(0, 2))
        margins = []
        for colors, edges in ((padding, boundary), (padding[::-1], boundary[::-1])):
            limit = next(
                (j for j in range(6, b * 2 // 5) if colors[j : j + 4].mean() < 0.82),
                b * 2 // 5,
            )
            if limit < b * 0.025 or colors[5:limit].mean() < 0.9:
                break
            candidates = np.flatnonzero(edges[: limit + 4] > 22)
            if not len(candidates):
                break
            margin = int(candidates[0])
            if margin < b * 0.022:
                break
            margins.append(margin)
        if len(margins) == 2 and abs(margins[0] - margins[1]) < b * 0.025:
            start, end = margins[0], b - margins[1]
            return (start, 0, end, height) if vertical else (0, start, width, end)
    return 0, 0, width, height


def compact_margins(image):
    # Include the heading above a revealed photo, but not the lower NTV logo.
    h, w = image.shape[:2]
    band = image[: 4 * h // 5].astype(np.int16)
    b, g, r = band.transpose(2, 0, 1)
    padding = ((g - r > 4) & (b - r > 3)).mean(axis=0)
    step = max(2, round(w / 140))
    edges = np.abs(band[:, step:] - band[:, :-step]).mean(axis=(0, 2))
    margins = []
    for colors, profile in ((padding, edges), (padding[::-1], edges[::-1])):
        start = round(w * 0.011)
        hits = np.flatnonzero(profile[start : int(w * 0.41)] > 14)
        if not len(hits):
            return 0, w
        margin = start + int(hits[0])
        if margin < w * 0.022 or colors[:margin].mean() < 0.9:
            return 0, w
        margins.append(margin)
    left, right = margins
    return (left, w - right) if abs(left - right) < w * 0.025 else (0, w)


def auto_frame(image, layout):
    """Return the slide and its source bounding box, or None for a studio shot."""
    h, w = image.shape[:2]
    frame = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)

    def matches(x1, y1, x2, y2):
        edges = [
            cv2.absdiff(
                frame[y - 2, x1 + 5 : x2 - 5], frame[y + 2, x1 + 5 : x2 - 5]
            ).mean()
            for y in (y1, y2)
        ] + [
            cv2.absdiff(
                frame[y1 + 5 : y2 - 5, x - 2], frame[y1 + 5 : y2 - 5, x + 2]
            ).mean()
            for x in (x1, x2)
        ]
        return min(edges) >= 12 and np.mean(edges) >= 32

    if layout != "ntv22" and (matches(24, 14, 294, 164) or matches(24, 14, 292, 164)):
        screen_image, matrix = compact_screen(image)
        left, right = compact_margins(screen_image)
        bottom = screen_image.shape[0]
        corners = np.float64([[[left, 0], [right, 0], [left, bottom], [right, bottom]]])
        points = cv2.perspectiveTransform(corners, np.linalg.inv(matrix))[0]
        x, y = points.min(axis=0)
        width, height = np.ptp(points, axis=0)
        return screen_image[:, left:right], [x / w, y / h, width / w, height / h]
    if layout == "ntv22":
        bounds = [(43, 22, 278, 155)]
    else:
        dy = screen_shift(frame)
        bounds = [(17, 11, 303, 169), (15, 10 + dy, 300, 168 + dy)]
    for box in bounds:
        if matches(*box):
            x, y, right, bottom = [
                round(v * s) for v, s in zip(box, [w / 320, h / 180] * 2)
            ]
            slide = image[y:bottom, x:right]
            left, top, end, base = content_rect(slide)
            return slide[top:base, left:end], [
                (x + left) / w,
                (y + top) / h,
                (end - left) / w,
                (base - top) / h,
            ]
    return None


def trim_picture(path):
    """Trim only a working copy. Return relative coordinates for capture metadata."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("Не удалось прочитать кадр")
    h, w = image.shape[:2]
    x, y, right, bottom = content_rect(image)
    if (x, y, right, bottom) != (0, 0, w, h):
        if not cv2.imwrite(
            str(path), image[y:bottom, x:right], [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            raise ValueError("Не удалось записать кадр")
    return x / w, y / h, (right - x) / w, (bottom - y) / h
