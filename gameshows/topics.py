"""Cross-check board labels with the six spoken and displayed round titles."""

from difflib import SequenceMatcher
from functools import cache
import re
import cv2
import numpy as np
from .draft import clean, spoken
from .speech import write
from .typography import cyrillic, _HOMOGLYPHS
from .vision import FPS, easy_reader, highres, read_lines


def key(text):
    return clean(cyrillic(text)).replace("ё", "е").replace(" ", "")


def board_key(label):
    # Short prepositions and particles can be entirely Latin lookalikes.
    if re.search("[а-яёА-ЯЁ]", label):
        label = re.sub(
            r"\b[a-zA-Z]{1,2}\b",
            lambda m: m[0].translate(_HOMOGLYPHS),
            label,
        )
        label = re.sub(r"\b0\b", "о", label)
    return key(label)


def match_title(label, words, slot):
    # The logo lies over the lower left corner of the sixth cell.
    candidates = [label]
    if slot == 5 and re.match(r"^.\s+\S", label):
        candidates.append(label[2:].strip())
    matches = []
    for title in candidates:
        target = board_key(title)
        if not target:
            continue
        for i, w in enumerate(words):
            for n in range(max(1, len(title.split()) - 1), len(title.split()) + 2):
                part = words[i : i + n]
                if len(part) != n:
                    continue
                value = key(spoken(part))
                if not value:
                    continue
                score = SequenceMatcher(None, target, value).ratio()
                matches.append((score, w["start"], spoken(part), title))
    return max(matches, key=lambda m: (m[0], -m[1]), default=(0, 0, "", label))


def intro_frame(frames, second):
    best = (0, None)
    for t in range(
        max(0, round((second - 0.65) * FPS)),
        min(len(frames), round((second + 1.3) * FPS)),
    ):
        roi = frames[t, 20:84, 12:130]
        mask = cv2.inRange(roi, (0, 130, 145), (150, 255, 255))
        _, _, w, h = cv2.boundingRect(mask)
        if 4 <= h <= 24 and w >= 10 and cv2.countNonZero(mask) > 20:
            score = (1 - abs(t / FPS - second - 0.25) / 2) * min(
                cv2.countNonZero(mask), 90
            )
            if score > best[0]:
                best = (score, t)
    return best[1]


def intro_text(image, reader):
    part = image[80:336, 48:520]
    mask = cv2.inRange(part, (0, 145, 165), (155, 255, 255))
    if not mask.any():
        return ""
    # The studio display is seen obliquely.
    angle = cv2.minAreaRect(cv2.findNonZero(mask))[2]
    if angle > 45:
        angle -= 90
    if abs(angle) < 15:
        mask = cv2.warpAffine(
            mask,
            cv2.getRotationMatrix2D((236, 128), angle, 1),
            (472, 256),
            flags=cv2.INTER_NEAREST,
        )
    return read_lines(reader, mask)


def reconcile(label, slot, score, said, candidate, screen):
    corrected = cyrillic(label).strip(" |#~")
    corrected = corrected[:1].upper() + corrected[1:]
    heard = said.strip('.,!?"«» ')
    if (
        re.fullmatch(r"[а-яёА-ЯЁ-]+", heard)
        and key(screen) == key(label) == key(heard)
        and re.search(r"[.…]{2,}$", label)
        and re.match(r"^[.,… ]*[.…]", screen)
    ):
        # The logo can hide the leading ellipsis on the board.
        return f"...{heard.lower()}..."
    if (
        score >= 0.65
        and re.fullmatch(r"[а-яёА-ЯЁ ]+", heard)
        and re.search(r"[а-яёА-ЯЁ][0-9€]", label)
        and len(key(heard)) >= 6
        and key(label)[-4:] == key(heard)[-4:]
    ):
        return heard[:1].upper() + heard[1:]
    if score < 0.72:
        return corrected
    if (
        key(screen) == key(said)
        and key(said)
        and slot == 5
        and key(candidate) == key(said)
        and candidate != label
    ):
        return candidate.capitalize()
    if (
        key(screen)
        and key(screen) == key(said) == key(label)
        and key(label).isalpha()
        and not re.search(r"[^а-яА-ЯёЁ ]", label)
    ):
        return heard[:1].upper() + heard[1:]
    if (
        key(screen)
        and key(label) != key(said)
        and (
            key(screen) == key(said)
            or (
                len(key(said)) >= 7
                and score > 0.86
                and SequenceMatcher(None, key(screen), key(said)).ratio() > 0.9
                and key(screen) != key(label)
            )
        )
    ):
        return heard[:1].upper() + heard[1:]

    return corrected


def compact_label(source, events, slot, reader):
    """Use a non-highlighted panel from the flashing selection animation."""
    from .vision import COMPACT_CENTERS

    y = COMPACT_CENTERS[slot]
    for event in events:
        if event["row"] != slot or event["kind"] != "normal":
            continue
        for t in range(event["first"], min(event["first"] + 6, event["last"] + 1)):
            part = highres(source, t)[(y - 9) * 4 : (y + 9) * 4, 129:431]
            if np.mean(part[:, :, 0] > 160) < 0.7:
                continue
            mask = cv2.inRange(part, (0, 0, 0), (150, 130, 135))
            if slot == 5:
                mask[33:, :82] = 0
            ink = np.count_nonzero(mask)
            if 80 < ink < mask.size // 3:
                label = read_lines(reader(), mask).capitalize()
                if len(key(label)) >= 2 and not re.search(
                    r"[^а-яёa-z0-9 .?!…-]", label.lower()
                ):
                    return label
    return ""


def introduction(words, start, labels):
    before = [w for w in words if start - 80 < w["start"] < start - 1]
    # A greeting or a later sponsor credit can also contain «темы».
    windows = [
        [x for x in before[i + 1 :] if x["start"] < w["start"] + 20]
        for i, w in enumerate(before)
        if clean(w["text"]) in {"тема", "темы"}
    ]
    if not windows:
        return before

    def coverage(window):
        scores = [match_title(label, window, i)[0] for i, label in enumerate(labels)]
        return sum(s for s in scores if s >= 0.72)

    score, window = max(
        ((coverage(w), w) for w in reversed(windows)), key=lambda x: x[0]
    )
    return window if score else before


def confirmed_selection(label, candidate, said, score, events, words):
    """Check an announcement against selections of this row at known prices."""
    heard = said.strip('.,!?"«» ')
    if not re.fullmatch(r"[а-яёА-ЯЁ]+(?:[ -][а-яёА-ЯЁ]+)*", heard):
        return None
    if score < 0.78 or len(key(heard)) < 4:
        return None
    if candidate != label and label[:1].isalpha():
        return None
    if re.search(r"[a-z]{2,}", board_key(label)):
        return None
    if len(candidate.strip(" >#|~").replace("-", " ").split()) != len(
        clean(heard).split()
    ):
        return None
    # Preserve punctuation, matrix fragments and genuine numbers on the board.
    if re.search(r'[«»".…?!]|[1-9]', candidate):
        return None
    if board_key(label) == key(heard) and not (
        re.match(r"^\s*[>#|~]", label) or ("-" in heard and "-" not in label)
    ):
        return None
    votes = 0
    for event in events:
        if event["kind"] != "normal" or not event.get("price"):
            continue
        start = event["first"] / FPS
        selection = clean(spoken([w for w in words if start - 6 < w["start"] < start]))
        if re.search(
            rf"\b{re.escape(clean(heard))} (?:за )?{event['price']}\b", selection
        ):
            votes += 1
    if votes >= 2 or (votes and score >= 0.8 and len(key(heard)) >= 10):
        return heard[:1].upper() + heard[1:]
    return None


def round_titles(source, work, plan, ocr, words):
    if not (work / "frames.bgr").exists() or plan.get("layout", "ntv26") != "ntv26":
        return ocr
    frames = np.memmap(work / "frames.bgr", mode="r", dtype="uint8").reshape(
        -1, 180, 320, 3
    )
    reader = cache(easy_reader)
    revised = dict(ocr)
    evidence = {}
    for rnd, board in enumerate(plan["rounds"], 1):
        first = next((e["first"] for e in plan["events"] if e["round"] == rnd), None)
        if first is None:
            continue
        start = first / FPS
        labels = ocr.get(str(board), [])
        before = introduction(words, start, labels)
        revised[str(board)] = list(labels)
        compact = [e for e in plan["events"] if e["round"] == rnd and e.get("compact")]
        records = []
        for slot, label in enumerate(labels):
            score, second, said, part = match_title(label, before, slot)
            selections = [
                e for e in plan["events"] if e["round"] == rnd and e.get("row") == slot
            ]
            confirmed = confirmed_selection(label, part, said, score, selections, words)
            if compact and score < 0.9 and not confirmed:
                alternate = compact_label(source, compact, slot, reader)
                if alternate:
                    match = match_title(alternate, before, slot)
                    if match[0] > score or not key(label):
                        label = alternate
                        score, second, said, part = match
            tick = intro_frame(frames, second) if score >= 0.72 else None
            screen = (
                intro_text(highres(source, tick), reader()) if tick is not None else ""
            )
            title = confirmed or reconcile(label, slot, score, said, part, screen)
            revised[str(board)][slot] = title
            records.append(
                dict(board=label, spoken=said, screen=screen, tick=tick, title=title)
            )
        evidence[str(rnd)] = records
    write(work / "round-titles.json", evidence)
    return revised
