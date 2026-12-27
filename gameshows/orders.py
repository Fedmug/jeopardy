"""Find the next player's selection without changing the original ASR or video cuts."""

from difflib import SequenceMatcher
import json
import re

from .vision import FPS

_NUMBERS = dict(
    zip(
        "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот тысяча".split(),
        range(100, 1100, 100),
    )
)
_NUMBERS.update(тысячу=1000, одна=1, один=1, два=2, две=2, три=3, четыре=4, пять=5)
_TOKEN = re.compile(r"[а-яёa-z0-9]+", re.I)


def norm(word):
    word = word.lower().replace("ё", "е")
    return str(_NUMBERS.get(word, word))


def title_tokens(title):
    return [
        norm(w)
        for w in _TOKEN.findall(
            title.lower().translate(str.maketrans("abcehkmoptxy", "авсенкмортху"))
        )
    ]


def order_start(text, titles, rnd, price=None, *, timed=False):
    """Character offset of a known title and a legal stake near the end."""
    if rnd not in (1, 2, 3):
        return None
    matches = list(_TOKEN.finditer(text))
    tokens = [norm(m[0]) for m in matches]
    names = [title_tokens(t) for t in titles if t]
    best = None
    for end in range(len(tokens), max(0, len(tokens) - (5 if timed else 2)), -1):
        tail = tokens[end:]
        if tail and tail != ["пожалуйста"] and not timed:
            continue
        if tail and tail[0] in {
            "лет",
            "году",
            "года",
            "годы",
            "рублей",
            "метров",
            "километров",
        }:
            continue
        if not tokens[end - 1].isdigit() or len(tokens[end - 1]) > 4:
            continue
        pos = end - 1
        stake = int(tokens[pos])
        if pos and tokens[pos - 1] in ("1", "1000") and len(tokens[pos]) == 3:
            stake += 1000
            pos -= 1
        if (
            stake not in range(100 * rnd, 501 * rnd, 100 * rnd)
            or price
            and stake != price
        ):
            continue
        if pos and tokens[pos - 1] in ("за", "по", "на"):
            pos -= 1
        for name in names:
            key = "".join(name)
            if not key:
                continue
            for length in range(max(1, len(name) - 1), min(pos, len(name) + 1) + 1):
                start = pos - length
                part = "".join(tokens[start:pos])
                if part == key:
                    score = 1
                elif timed and len(key) >= 6 and abs(len(part) - len(key)) <= 3:
                    score = SequenceMatcher(None, key, part).ratio()
                    if score < 0.82:
                        continue
                else:
                    continue
                if tail and tail != ["пожалуйста"] and score < 1:
                    continue
                rank = (score, len(key), end, start)
                if best is None or rank > best:
                    best = rank
    if best is None:
        return None
    start = best[-1]
    while start and tokens[start - 1] in {
        "давайте",
        "можно",
        "пожалуйста",
        "возьму",
        "выбираю",
        "тема",
        "тему",
    }:
        start -= 1
    return matches[start].start()


def strip_order(text, titles, rnd, price):
    cut = order_start(text, titles, rnd, price)
    if cut is None:
        return text
    prefix = text[:cut].rstrip(" «„—–-,;:")
    if prefix.endswith('"') and prefix.count('"') % 2:
        prefix = prefix[:-1].rstrip()
    return prefix


def round_labels(work):
    path = work / "round-titles.json"
    if not path.exists():
        return {}
    return {
        int(k): [r.get("title") or r.get("board", "") for r in records]
        for k, records in json.loads(path.read_bytes()).items()
    }


def board_labels(plan, ocr):
    return {rnd: ocr.get(str(t), []) for rnd, t in enumerate(plan.get("rounds", []), 1)}


def boundary(words, events, index, labels):
    """Index is one-based. A cat's replacement topic is not its board title."""
    if not 0 < index < len(events):
        return
    event, nxt = events[index - 1 : index + 1]
    rnd = event.get("round")
    if rnd != nxt.get("round") or not labels.get(rnd) or rnd == "final":
        return
    titles = labels[rnd]
    slot = nxt.get("row")
    if slot is not None and 0 <= slot < len(titles) and titles[slot]:
        titles = [titles[slot]]
    stop = event["stop"] / FPS
    area = [
        w
        for w in words
        if max(stop - 12, event["first"] / FPS) <= w["start"] < stop + 1.4
    ]
    if not area:
        return
    text = " ".join(w["text"] for w in area)
    price = nxt.get("price") if nxt.get("kind") == "normal" else None
    cut = order_start(text, titles, rnd, price, timed=True)
    if cut is None:
        return
    for w in area:
        if cut < len(w["text"]):
            if w["start"] < stop:
                return w["start"]
            return
        cut -= len(w["text"]) + 1


def before_order(words, events, index, labels):
    cut = boundary(words, events, index, labels)
    if cut is None:
        return words
    return [w for w in words if w["start"] < cut]


def clean_rows(rows, labels=None):
    """Offer exact suffix removals in a preview. Do not erase a whole valid answer."""
    for row, nxt in zip(rows, rows[1:]):
        rnd = row.get("round")
        if rnd != nxt.get("round") or rnd not in (1, 2, 3):
            continue
        special = nxt.get("tag") in ("cat", "auction")
        titles = list((labels or {}).get(rnd, [])) if special else []
        if nxt.get("tag") != "cat":
            titles.append(nxt.get("topic", ""))
        price = None if special else nxt.get("price")
        for obj, key in [
            (row["question"], "text"),
            (row["answer"], "text"),
            (row, "comment"),
            *((a, "answer") for a in row.get("players_answers", [])),
        ]:
            if obj.get(key):
                stripped = strip_order(obj[key], titles, rnd, price)
                if stripped or key == "comment":
                    obj[key] = stripped
    return rows
