"""Separate editorial drafts, evidence and comparison with human transcripts."""

import json
import unicodedata
import re
import subprocess
import shutil
from collections import Counter
from pathlib import Path
from difflib import SequenceMatcher

from .corpus import Entry, media_name
from .speech import write
from .orders import board_labels, boundary
from .vision import FPS, trim_picture
from .typography import format_row
from .video_review import render


def clean(s):
    return " ".join(
        re.findall(r"[а-яёa-z0-9]+", unicodedata.normalize("NFC", s.lower()))
    )


def topic_name(s):
    s = (
        s.strip(" |[]")
        .lower()
        .translate(str.maketrans("abcehkmoptxy;", "авсенкмортху,"))
    )
    # A flashing panel may leave just one dot on each side of a word fragment.
    matrix = re.fullmatch(r"[.…]+\s*([а-яё-]+)\s*[.…]+", s)
    if matrix:
        return f"...{matrix[1]}..."
    s = re.sub(r"^\.(?!\.)|(?<!\.)\.$", "", s).strip()
    if s.startswith("вопросы от"):
        return "Вопросы от…"
    return re.sub(r"\b0\b", "о", s).capitalize()


def spoken(words):
    return " ".join(w["text"] for w in words)


def similarity(a, b):
    return round(SequenceMatcher(None, clean(a), clean(b), autojunk=False).ratio(), 3)


def align(text, words):
    """Align normalized characters, projecting matched characters back to words."""
    target = clean(text).replace(" ", "")
    chars = []
    indices = []
    for j, w in enumerate(words):
        token = clean(w["text"]).replace(" ", "")
        chars.append(token)
        indices.extend([j] * len(token))
    blocks = SequenceMatcher(
        None, target, "".join(chars), autojunk=False
    ).get_matching_blocks()
    good = [b for b in blocks if b.size >= min(4, len(target)) and b.size]
    if not good:
        return 0, 0, 0
    first, last = good[0], good[-1]
    lo, hi = indices[first.b], indices[last.b + last.size - 1] + 1
    if first.a > 2:
        lo = max(0, lo - round(first.a / 6))
    if len(target) - last.a - last.size > 2:
        hi = min(len(words), hi + round((len(target) - last.a - last.size) / 6))
    return lo, hi, similarity(text, spoken(words[lo:hi]))


def speech_window(e, words, target, voice=None):
    start = e["first"] / FPS
    stop = e["stop"] / FPS
    if voice is False:
        return [], [], 0
    if voice and "last" in voice:
        # The acoustic cut may fall inside the ASR duration of the last word.
        reading = [w for w in words if voice["first"] <= w["start"] <= voice["last"]]
        dialogue = [w for w in words if voice["last"] < w["start"] < stop - 0.2]
        return reading, dialogue, similarity(target, spoken(reading)) if target else 0
    if voice is not None:
        a, b = checked_bounds(voice, e)
        reading, dialogue = [], []
        for word in words:
            # GigaAM can assign the whole following silence to one word.
            midpoint = min((word["start"] + word["end"]) / 2, word["start"] + 0.4)
            if word["end"] - word["start"] > 4 and not clean(word["text"]):
                continue
            if a <= midpoint < b:
                reading.append(word)
            elif b <= midpoint < stop - 0.2:
                dialogue.append(word)
        return reading, dialogue, similarity(target, spoken(reading)) if target else 0
    lead = 8 if e["kind"] == "final" else 1.5
    area = [
        w
        for w in words
        if start - lead <= (w["start"] + w["end"]) / 2 < stop - 0.2
        and not (
            w["end"] - w["start"] > 5
            and clean(w["text"]).isdigit()
            and w["start"] < start
        )
    ]
    if not area or area[-1]["end"] < e["last"] / FPS - 0.45:
        return [], [], 0
    lo, hi, score = align(target, area)
    # A missing final word can match unrelated letters much later in the
    # discussion. Prefer a strong prefix before a long pause in that case.
    if target and score < 0.7:
        for j in range(lo + 4, hi):
            if area[j]["start"] - area[j - 1]["end"] > 2:
                prefix = similarity(target, spoken(area[lo:j]))
                if prefix > max(0.8, score):
                    hi, score = j, prefix
                    break
    # At chunk boundaries Whisper can drop the opening words after a price.
    if (
        score >= 0.45
        and e["kind"] == "normal"
        and lo + 1 < hi
        and clean(area[lo]["text"]).isdigit()
        and not clean(target).startswith(clean(area[lo]["text"]))
    ):
        lo += 1
    if score < 0.45:
        # No caption or reliable text match. Preserve a tentative opening utterance.
        cut = e["last"] / FPS - 0.45
        lo = next((k for k, w in enumerate(area) if w["end"] > cut), 0)
        if e["kind"] == "normal" and not target:
            # Sponsored clues may start well after the board disappears.
            for k in range(lo + 1, len(area) - 1):
                if clean(spoken(area[k - 1 : k + 1])) == "вот вопрос" and any(
                    clean(w["text"]).startswith("спонсор") for w in area[:k]
                ):
                    lo = k + 1
                    break
        if e["kind"] == "cat":
            for k, w in enumerate(area[:-1]):
                if cut - 3 < w["start"] < cut + 14 and clean(w["text"]) == "экран":
                    lo = k + 1
                    break
            # A sequence of illustrations may be introduced before the clue.
            for j in range(lo + 2, min(lo + 14, len(area) - 1)):
                if clean(spoken(area[j - 2 : j + 1])) in {
                    "ещё и ещё",
                    "еще и еще",
                } and area[j]["text"].endswith("."):
                    lo = j + 1
                    break
        if e["kind"] == "auction":
            # The auction animation can continue over the first sentence.
            for k, w in enumerate(area[:-1]):
                token = clean(w["text"])
                if (
                    token == "банк"
                    and k
                    and clean(area[k - 1]["text"]) == "ва"
                    and (
                        clean(area[k + 1]["text"])
                        in {"из", "в", "на", "этот", "эта", "это"}
                        and w["start"] <= e["last"] / FPS
                    )
                ):
                    lo = k + 1
                    break
                if token == "вопрос" and k and clean(area[k - 1]["text"]) == "вот":
                    lo = k + 1
                    break
                if token == "играем" or (
                    token == "играет" and k and clean(area[k - 1]["text"]) == "банк"
                ):
                    lo = k + 1
                    # Both "с Анной за 800" and "за 800 с Анной" occur.
                    for _ in range(2):
                        if lo + 2 >= len(area):
                            break
                        prep = clean(area[lo]["text"])
                        value = area[lo + 1]["text"]
                        if (prep == "за" and clean(value).isdigit()) or (
                            prep == "с"
                            and (value[:1].isupper() or clean(value) == "вами")
                        ):
                            lo += 2
                        else:
                            break
                    break
                if token == "вас" and k and clean(area[k - 1]["text"]) == "для":
                    lo = k + 1
                    break
                if token == "номинал" and w["text"].endswith("."):
                    # A nominal bid may be followed by other players' bids.
                    lo = k + 1
                    if not any(
                        clean(next_word["text"]) == "играем"
                        and next_word["start"] < w["end"] + 15
                        for next_word in area[k + 1 :]
                    ):
                        break
        auction = e["kind"] == "auction"
        hi = lo + 1
        while hi < len(area):
            prev = area[hi - 1]
            if prev["end"] - area[lo]["start"] > (42 if auction else 21):
                break
            if hi - lo >= 4:
                gap = area[hi]["start"] - prev["end"]
                continuation = clean(area[hi]["text"]) in {
                    "а",
                    "но",
                    "и",
                    "для",
                    "кто",
                    "какой",
                    "какая",
                    "назовите",
                    "что",
                    "впервые",
                    "этой",
                    "хотя",
                    "по",
                }
                if (
                    auction
                    and clean(spoken(area[hi + 1 : hi + 3])) == "совершенно верно"
                    and area[hi]["text"].endswith((".", "!", "?"))
                ):
                    break
                if area[hi]["text"] == "—" and any(
                    clean(w["text"]) in {"верно", "браво", "правильно", "нет"}
                    for w in area[hi + 1 : hi + 6]
                ):
                    break
                if prev["end"] - prev["start"] > 2.5 and prev["text"].endswith(
                    (".", "!", "?")
                ):
                    break
                if (
                    auction
                    and prev["text"].endswith(".")
                    and area[hi]["text"].endswith("?")
                    and prev["end"] - prev["start"] > 1.5
                ):
                    break
                if e["kind"] == "cat":
                    # The host pauses for the illustration in mid-sentence.
                    if not prev["text"].endswith((".", "?", "!")) and gap <= 2.5:
                        continuation |= clean(area[hi]["text"]) in {
                            "этот",
                            "эту",
                            "это",
                            "эти",
                            "эта",
                            "делать",
                            "сделать",
                        }
                    if prev["text"].endswith((".", "?", "!")) and re.match(
                        r"^\S+ (?:посмотрим|совершенно верно|браво|верно)\b",
                        clean(spoken(area[hi : hi + 3])),
                    ):
                        break
                # Auction readings often have emphatic mid-clause pauses.
                if (
                    auction
                    and 1 < gap <= (2.2 if prev["start"] < e["last"] / FPS else 1.5)
                    and not prev["text"].endswith((".", "?", "!"))
                ):
                    nxt = area[hi]["text"]
                    response = any(
                        clean(w["text"]) in {"нет", "да", "верно", "браво", "правильно"}
                        for w in area[hi : hi + 3]
                    )
                    continuation |= (
                        (nxt[:1].islower() or prev["start"] < e["last"] / FPS)
                        and not response
                        and not nxt.endswith("?")
                    )
                if not continuation and (
                    gap > 1.0
                    or prev["text"].endswith(("?", "!"))
                    or (prev["text"].endswith(".") and gap > 0.55)
                ):
                    break
            hi += 1
    if not target:
        hi = reading_end(area, lo, hi)
    return area[lo:hi], area[hi:], score


def reading_end(area, lo, hi):
    """A response can follow the clue without a measurable pause."""
    for i in range(lo + 3, hi):
        if area[i - 1]["text"].endswith((".", "?", "!")) and clean(
            spoken(area[i : i + 2])
        ) in {
            "пусть будет",
            "может быть",
            "рискну предположить",
            "ваш ответ",
            "я думаю",
        }:
            return i
    return hi


def verdicts(words):
    """Conservative candidates only. Keep all dialogue for manual adjudication."""
    answers = []
    pending = []
    for w in words:
        token = clean(w["text"])
        if (
            token
            in {
                "верно",
                "браво",
                "правильно",
                "точно",
                "неверно",
                "нет",
                "абсолютно",
                "совершенно",
                "да",
            }
            and pending
        ):
            if token in {"абсолютно", "совершенно"}:
                continue
            phrase = spoken(pending).strip(" .,!?")
            if phrase and len(pending) <= 12:
                answers.append(
                    dict(answer=phrase, correct=token not in {"нет", "неверно"})
                )
                if answers[-1]["correct"]:
                    break
            pending = []
        elif token == "аплодисменты":
            break
        else:
            if pending and (
                w["start"] - pending[-1]["end"] > 1.1
                or pending[-1]["text"].endswith((".", "?", "!"))
            ):
                pending = []
            pending.append(w)
    return answers


def clip(source, path, start, end):
    if not 0 <= start < end <= start + 45:
        raise ValueError(f"Unsafe audio bounds {start}..{end}")
    tmp = path.with_suffix(".tmp.mp3")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(start),
            "-i",
            str(source),
            "-t",
            str(round(end - start, 3)),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "44100",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "128k",
            "-y",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(path)


def caption(e, ocr):
    if "caption" not in e:
        return ""
    text = ocr.get(str(sum(e["caption"]) // 2), "")
    # Yellow details of a photograph can look like lettering.
    return text if len(re.findall("[А-Яа-яЁё]", text)) >= 7 else ""


def candidate(e, words, plan, ocr, day, index, voice=None):
    text = caption(e, ocr)
    reading, dialogue, score = speech_window(e, words, text, voice)
    topic = ""
    if e["row"] is not None:
        tick = plan["rounds"][e["round"] - 1]
        original = ocr[str(tick)][e["row"]]
        topic = topic_name(original)
        if original[:1].isupper() and original.lower() == topic.lower():
            topic = original
        if not re.search("[а-яё]", topic, re.I) or re.search(r"[|=\[\]@]", topic):
            topic = ""
    prelude = spoken(
        [w for w in words if e["first"] / FPS - 5 < w["start"] < e["last"] / FPS + 7]
    )
    if e["kind"] == "final":
        prelude = spoken(
            [w for w in words if e["first"] / FPS - 35 < w["start"] < e["first"] / FPS]
        )
    if e["kind"] == "cat":
        end = min(e["stop"] / FPS, e["last"] / FPS + 16)
        prelude = spoken([w for w in words if e["first"] / FPS - 1 < w["start"] < end])
        prelude = re.split(r"внимание на экран", prelude, flags=re.I)[0]
        announced = re.search(
            r'\b(?:тема|сема)(?: та же)?[ ,:–—«"]+([а-яё0-9 -]{2,55}?)(?=[».?!,:"]|\s+(?:[–—-]|ставк|за \d|\d+ или))',
            prelude,
            re.I,
        )
        if announced:
            topic = announced[1].strip().capitalize()
            if prelude[announced.end() :].startswith("?"):
                topic += "?"
        else:
            # ASR sometimes drops "тема" after the recipient's name.
            address = re.search(r"\b([а-яё]+)\s+([а-яё-]+)\.\s+Ставка\b", prelude, re.I)
            if address and address[1][0].isupper():
                topic = address[2].capitalize()
    if e["kind"] == "final":
        matches = re.findall(
            r'(?i)\b(?:тема|сема)[ ,:–—«"]+([а-яё0-9 -]{2,45}?)(?:[».?!,"]| ставк| за | сто )',
            prelude,
        )
        selected = re.search(r"(?i)\bвыбрана ([а-яё -]+ тема)\b", prelude)
        if selected:
            topic = selected[1].capitalize()
        elif matches and not matches[-1].lower().startswith("ставки"):
            topic = matches[-1].strip().capitalize()
    if topic == "Вопросы от…":
        author = re.search(
            r'\bвопросы? от ([а-яёa-z0-9 «»"-]{2,65}?)(?= (?:за )?\d{3,4}\b|[.!?,])',
            prelude,
            re.I,
        )
        if author:
            topic = "Вопросы от " + author[1].strip()
    answers = verdicts(
        dialogue[1:] if dialogue and dialogue[0]["text"] == "—" else dialogue
    )
    row = dict(index=index, air_date=day, round=e["round"], question={}, answer={})
    if topic:
        row["topic"] = topic
    if "price" in e:
        row["price"] = e["price"]
    elif e["kind"] == "auction":
        selection = spoken(
            [w for w in words if e["first"] / FPS - 6 < w["start"] < e["first"] / FPS]
        )
        prices = [
            int(n)
            for n in re.findall(r"\b[1-9]\d{2,3}\b", selection)
            if int(n) in {100 * e["round"] * k for k in range(1, 6)}
        ]
        if len(prices) == 1:
            row["price"] = prices[0]
    if e["kind"] in ("auction", "cat"):
        row["tag"] = e["kind"]
    if text or reading:
        row["question"]["text"] = text or spoken(reading)
    if answers:
        row["players_answers"] = answers
        if answers[-1]["correct"]:
            row["answer"]["text"] = answers[-1]["answer"]
    format_row(row, automatic=True)
    return row, dict(
        index=index,
        start=e["first"] / FPS,
        stop=e["stop"] / FPS,
        ocr=text,
        prelude=prelude,
        asr=spoken(reading),
        dialogue=spoken(dialogue),
        agreement=score,
    )


def resolve_authors(events, rows, *, placeholders_only=False):
    names = {}
    for event, row in zip(events, rows, strict=True):
        topic = row.get("topic", "")
        if event.get("row") is None or not topic.startswith("Вопросы от"):
            continue
        key = (event["round"], event["row"])
        if topic.startswith("Вопросы от "):
            names.setdefault(key, topic)
    for event, row in zip(events, rows, strict=True):
        key = (event.get("round"), event.get("row"))
        if placeholders_only and row.get("topic") not in {
            "Вопросы от…",
            "Вопросы от...",
        }:
            continue
        if key in names and row.get("topic", "").startswith("Вопросы от"):
            row["topic"] = names[key]


def compare(row, ref):
    checks = {key: row.get(key) == ref.get(key) for key in ("round", "price", "tag")}
    checks["topic"] = clean(row.get("topic", "")) == clean(ref["topic"])
    for k in ("question", "answer"):
        checks[k] = similarity(row[k].get("text", ""), ref[k]["text"])
        checks[k + "_media"] = len(ref[k].get("content", [])) == len(
            row[k].get("content", [])
        )
    return checks


def music_segments(e, words):
    """Only extract unambiguous long music cues. Short jingles occur between plays."""
    lo = e["last"] / FPS
    hi = e["stop"] / FPS
    result = []
    for word in words:
        if word["text"] != "МУЗЫКА" or word["end"] - word["start"] < 3:
            continue
        if (
            not lo <= word["start"] < word["end"] <= hi
            or word["end"] - word["start"] > 45
        ):
            continue
        intro = spoken(
            [w for w in words if word["start"] - 10 < w["start"] < word["start"]]
        )
        if re.search("послуша|прослуша|прозвучит|фрагмент", intro, re.I):
            result.append(dict(start=word["start"], end=word["end"], role="question"))
    return result


def checked_bounds(segment, e):
    a, b = float(segment["start"]), float(segment["end"])
    if (
        not max(0, e["first"] / FPS - (8 if e["kind"] == "final" else 3))
        <= a
        < b
        <= min(e["stop"] / FPS, a + 45)
    ):
        raise ValueError(f"Check time interval {a}..{b}")
    return a, b


def produce(
    source,
    work,
    game,
    day,
    plan,
    ocr,
    words,
    pics,
    reference=None,
    forced=None,
    *,
    cues=None,
):
    """Only draft files are written. Keep unresolved fields absent, never invent answers."""
    out = work / "draft"
    out.mkdir(exist_ok=True)
    refs = json.loads((reference / "questions.json").read_bytes()) if reference else []
    events = plan["events"]
    matched = len(refs) == len(events) and all(
        r["round"] == e["round"] for e, r in zip(events, refs)
    )
    overrides = work / "timings.json"
    overrides = json.loads(overrides.read_bytes()) if overrides.exists() else {}
    if not set(overrides) <= {str(i) for i in range(1, len(events) + 1)}:
        raise ValueError("Unknown question in timings.json")
    rows = []
    from .reading_cues import detect, envelope

    trace = (
        envelope(source)
        if source is not None and cues is None and not matched
        else None
    )
    evidence = []
    metrics = Counter()
    similarities = []
    answer_similarities = []
    labels = board_labels(plan, ocr)
    full_words = words
    for i, e in enumerate(events, 1):
        cut = boundary(full_words, events, i, labels)
        words = (
            full_words if cut is None else [w for w in full_words if w["start"] < cut]
        )
        custom = overrides.get(str(i), {})
        voice = custom.get("voice")
        ref = refs[i - 1] if matched else None
        cue = None
        if e["kind"] == "normal" and voice is None and not ref:
            if trace is not None:
                text = caption(e, ocr)
                reading, _, _ = speech_window(e, words, text)
                cue = detect(e, words, spoken(reading), bool(text), trace)
            elif cues:
                cue = cues.get(str(i))
        row, item = candidate(e, words, plan, ocr, day, i, cue or voice)
        target = ref["question"]["text"] if ref else item["ocr"]
        read, tail, confidence = speech_window(e, words, target, cue or voice)
        flags = []
        if "price_inferred" in e:
            item["inferred_price"] = True
        if not row.get("topic"):
            flags.append("topic")
        if not row["answer"] or not ref:
            flags.append("answer")
        if not item["ocr"] or item["agreement"] < 0.75:
            flags.append("text")
        if e["kind"] not in ("cat", "final") and "price" not in e:
            flags.append("price")
        anchor = (forced or {}).get(str(i)) if ref else None
        if voice is False:
            name = f"{game}_{i}_voice.mp3"
            for folder in (out, work / "enriched"):
                previous = folder / name
                if previous.is_file():
                    rejected = work / "rejected" / folder.name
                    rejected.mkdir(parents=True, exist_ok=True)
                    previous.replace(rejected / name)
            flags.append("voice")
        elif read or anchor or voice:
            if read:
                lead = 8 if e["kind"] == "final" else 1
                start = max(
                    read[0]["start"] - 0.1,
                    read[0]["end"] - 1.35,
                    e["first"] / FPS - lead,
                )
                end = min(
                    read[-1]["end"] + 0.08, read[-1]["start"] + 1.5, e["stop"] / FPS
                )
                if tail:
                    end = min(end, tail[0]["start"] + 0.02)
            else:
                start, end = checked_bounds(anchor or custom["voice"], e)
            if anchor:
                item["forced"] = anchor
                metrics["aligned"] += 1
                if abs(end - anchor["end"]) > 0.6 or abs(start - anchor["start"]) > 1.5:
                    flags.append("voice")
                if anchor["confidence"] >= 0.45:
                    if confidence < 0.8 or abs(end - anchor["end"]) <= 0.85:
                        end = min(anchor["end"] + 0.06, e["stop"] / FPS)
                    if confidence < 0.65 and e["kind"] != "final":
                        start = anchor["start"]
            if e["kind"] == "normal" and start < e["last"] / FPS + 5:
                reveal = e["last"] / FPS
                # Keep the recorded opening, but exclude the price selection.
                start = min(max(start, reveal - 1.0), reveal - 0.15)
            if e["kind"] == "final":
                start = min(start, e["first"] / FPS)
            if e["kind"] == "auction":
                # The icon sometimes stays on screen while the reader starts.
                markers = [
                    w
                    for w in words
                    if e["first"] / FPS < w["start"] < start + 3
                    and clean(w["text"]) in {"играем", "вопрос", "номинал"}
                ]
                if markers and start < markers[-1]["end"] < end:
                    start = markers[-1]["end"]
            if cue and start + 1 <= cue["end"] <= e["stop"] / FPS:
                end = cue["end"]
                item["reading_cue"] = cue
            if custom.get("voice"):
                start, end = checked_bounds(custom["voice"], e)
            elif cut is not None:
                end = min(end, cut)
            item["voice"] = dict(
                start=round(start, 2),
                end=round(end, 2),
                alignment=confidence,
                basis=(
                    "manual"
                    if custom.get("voice")
                    else "reference" if ref else "caption" if target else "speech"
                ),
                reading=spoken(read),
                following=spoken(tail[:5]),
            )
            if custom.get("voice") or (
                1 <= end - start <= 35
                and (
                    confidence >= 0.55
                    or not target
                    or (anchor and anchor["confidence"] >= 0.45)
                )
            ):
                name = f"{game}_{i}_voice.mp3"
                clip(source, out / name, start, end)
                row["question"]["voice"] = name
                metrics["voice_clips"] += 1
            if (
                not read
                or confidence < 0.8
                or not row["question"].get("voice")
                or read[0]["end"] - read[0]["start"] > 1.6
                or read[-1]["end"] - read[-1]["start"] > 1.6
                or (read[0]["text"].strip(".,").isdigit() and e["kind"] == "normal")
            ):
                flags.append("voice")
        else:
            flags.append("voice")
        ticks = pics.get(str(i), [])
        item["pictures"] = []
        choices = e["kind"] == "cat" and len(ticks) == 5
        for ordinal, tick in enumerate(ticks, 1):
            # An image accompanying a caption usually appears during the explanation.
            reading = item.get("voice")
            during_reading = (
                not e.get("caption")
                and reading
                and reading["start"] <= tick / FPS <= reading["end"]
            )
            later = (
                bool(item["ocr"] and tick > e["caption"][1])
                or (tick > e["last"] + FPS * 11 and not during_reading)
            )
            role = (
                "answer"
                if ordinal > 1
                or (later and not (e["kind"] == "cat" and len(ticks) > 1))
                else "question"
            )
            if choices:
                role = "question"
            name = media_name(game, i, ordinal, "picture.jpg")
            shutil.copy2(work / "stills" / f"{tick}.jpg", out / name)
            # Option numbers extend into the coloured side margins.
            if not choices:
                trim_picture(out / name)
            row[role].setdefault("content", []).append(name)
            item["pictures"].append(dict(time=tick / FPS, role=role, name=name))
        music = custom.get("music", music_segments(e, words))
        for j, segment in enumerate(music, len(ticks) + 1):
            role = segment["role"]
            if role not in ("question", "answer"):
                raise ValueError("Expected question or answer for music")
            a, b = checked_bounds(segment, e)
            name = media_name(game, i, j, "music.mp3")
            clip(source, out / name, a, b)
            row[role].setdefault("content", []).append(name)
            metrics["music"] += 1
        if ticks or music:
            flags.append("media")
        if ref:
            if row["question"].get("voice"):
                actual = clean(
                    spoken(
                        [
                            w
                            for w in words
                            if start <= (w["start"] + w["end"]) / 2 <= end
                        ]
                    )
                )
                answers = [ref["answer"]["text"]] + [
                    p["answer"] for p in ref.get("players_answers", [])
                ]
                if any(
                    clean(ans)
                    and f" {clean(ans)} " in f" {actual} "
                    and clean(ans) not in clean(target)
                    for ans in answers
                ):
                    flags.append("possible_answer_in_voice")
            checks = compare(row, ref)
            item["comparison"] = checks
            item["reference"] = {k: ref.get(k) for k in ("topic", "price", "tag")}
            item["reference"].update(
                {k: ref[k]["text"] for k in ("question", "answer")}
            )
            item["reference"]["pictures"] = [
                name
                for k in ("question", "answer")
                for name in ref[k].get("content", [])
                if Path(name).suffix.lower() in {".png", ".jpg", ".jpeg"}
            ]
            similarities.append(checks["question"])
            answer_similarities.append(checks["answer"])
            if row.get("players_answers") == ref.get("players_answers"):
                metrics["players_answers_exact"] += 1
            if checks["answer"] == 1:
                metrics["answer_exact"] += 1
            if checks["question"] >= 0.9:
                metrics["question_ge_90"] += 1
            for k, val in checks.items():
                if val is True:
                    metrics[k] += 1
                elif val is False or val < 0.9:
                    flags.append(k)
        item["review"] = sorted(set(flags))
        if (
            row.get("topic")
            and row["question"].get("text")
            and row["answer"].get("text")
        ):
            Entry.model_validate(row)
            metrics["complete_candidates"] += 1
        rows.append(row)
        evidence.append(item)
    summary = dict(
        events=len(events),
        reference=len(refs),
        comparison_enabled=matched,
        mean_question_similarity=(
            round(sum(similarities) / len(similarities), 3) if similarities else None
        ),
        mean_answer_similarity=(
            round(sum(answer_similarities) / len(answer_similarities), 3)
            if answer_similarities
            else None
        ),
        counts=dict(metrics),
        review=dict(Counter(x for item in evidence for x in item["review"])),
    )
    resolve_authors(events, rows)
    write(out / "questions.json", rows)
    write(
        work / "transcript.json",
        [
            dict(
                index=x["index"],
                start=x["start"],
                end=x["stop"],
                text=spoken(
                    [w for w in full_words if x["start"] <= w["start"] < x["stop"]]
                ),
            )
            for x in evidence
        ],
    )
    if matched:
        # Keep the curated text and illustrations in a separate enrichment candidate.
        enriched = work / "enriched"
        enriched.mkdir(exist_ok=True)
        for ref, row in zip(refs, rows):
            if "voice" in row["question"]:
                name = row["question"]["voice"]
                ref["question"]["voice"] = name
                shutil.copy2(out / name, enriched / name)
            for part in ("question", "answer"):
                for name in ref[part].get("content", []):
                    if Path(name).name != name:
                        raise ValueError("Unsafe reference path")
                    shutil.copy2(reference / name, enriched / name)
            Entry.model_validate(ref)
        write(enriched / "questions.json", refs)
    write(work / "review.json", evidence)
    write(work / "metrics.json", summary)
    render(work, game, day, rows, evidence)
    return summary
