"""Audit frozen exports and suggest name corrections from automatic evidence only."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import re
import sqlite3
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from rapidfuzz.distance import Levenshtein

from .dataset import WORK
from .dialogue import Strict, infer
from .speech import write
from .video import load

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
FIELDS = ("question", "answer", "topic")
PROMPT = """Проверь одну гипотезу исправления ошибки распознавания речи.
Вариант before получен на слух, after основан на написании из ранних выпусков.
Учитывай тему, вопрос, ответ и диалог. Повторение ошибки в диалоге возможно.
Верни accept=true только если after лучше подходит по смыслу и падежу, иначе false."""


class Verdict(Strict):
    accept: bool


def text(row, field):
    return row.get("topic", "") if field == "topic" else row[field].get("text", "")


def words(value):
    return TOKEN.findall(value)


def normal(tokens):
    return [t.casefold().replace("ё", "е") for t in tokens]


def differences(source, reference):
    a, b = words(source), words(reference)
    first, second = normal(a), normal(b)
    changes = []
    for tag, i, j, k, m in Levenshtein.opcodes(first, second):
        if tag != "equal":
            changes.append(
                dict(
                    before=" ".join(a[i:j]),
                    after=" ".join(b[k:m]),
                    possible_name=any(t.istitle() for t in b[max(k, 1) : m]),
                )
            )
    return dict(
        distance=Levenshtein.distance(first, second),
        reference_words=len(b),
        changes=changes,
    )


def context(row, evidence):
    return dict(
        question=text(row, "question"),
        answer=text(row, "answer"),
        topic=text(row, "topic"),
        dialogue=evidence.get("dialogue", ""),
    )


def sound(token):
    return re.sub(
        r"([бвгджзклмнпрстфхцчшщ])\1",
        r"\1",
        token.lower().translate(str.maketrans("оёц", "аес")),
    )


class Archive:
    """Conservative candidates: known two-part names and attested city names."""

    def __init__(self, path, day, game):
        self.names = defaultdict(Counter)
        self.cities = defaultdict(set)
        self.frequency = Counter()
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            # Terms lack game IDs. Only use terms from days strictly before this
            # broadcast, excluding any older date attributed to this game too.
            old = db.execute(
                "SELECT min(day) FROM clues WHERE game=?", (int(game),)
            ).fetchone()[0]
            cutoff = min(day, old or day)
            for spelling, count in db.execute(
                "SELECT spelling, sum(frequency) FROM terms WHERE day < ? GROUP BY spelling",
                (cutoff,),
            ):
                for token in normal(words(spelling)):
                    self.frequency[token] += count
                if re.fullmatch(r"[А-ЯЁ][а-яё-]+ [А-ЯЁ][а-яё-]{3,}", spelling):
                    first, last = spelling.split()
                    self.names[first, sound(last)][last] = count
            clues = db.execute(
                "SELECT text, game, answer FROM clues WHERE clues MATCH ? AND day < ?",
                ("город OR города OR городе", cutoff),
            )
            for clue, number, answer in clues:
                for form, name in re.findall(r"\b(город[ае]?) ([а-яё]{3,})\b", clue):
                    # The FTS text lost punctuation (e.g. «части города, они…»).
                    if name not in {"они", "она", "оно"}:
                        self.cities[form, name].add(
                            (number, tuple(normal(words(answer))))
                        )

    def city(self, prefix, value, answer):
        options = defaultdict(set)
        for (form, name), records in self.cities.items():
            variant = name
            if form != prefix:
                if prefix != "города" or not name.endswith(
                    tuple("бвгджзклмнпрстфхцчшщ")
                ):
                    continue
                variant += "а"
            if sound(value) != sound(variant):
                continue
            for number, terms in records:
                # A real pronoun must not become a city solely on sound similarity.
                if value.islower() and not any(
                    len(t) >= 4 and t in answer for t in terms
                ):
                    continue
                options[variant.capitalize()].add(number)
        if len(options) == 1:
            after, games = next(iter(options.items()))
            return after, "город: № " + ", ".join(map(str, sorted(games)))

    def name(self, first, value):
        counts = self.names.get((first, sound(value)))
        if not counts or value in counts:
            return None
        ranked = counts.most_common(2)
        if len(ranked) == 2 and ranked[0][1] < 3 * ranked[1][1]:
            return None
        last, count = ranked[0]
        return last, f"{first} {last}: {count}"

    def candidates(self, data):
        for field in ("question", "answer"):
            source = data[field]
            tokens = list(TOKEN.finditer(source))
            for first, last in zip(tokens, tokens[1:]):
                if not source[first.end() : last.start()].isspace():
                    continue
                prefix, value = first[0], last[0]
                if prefix.lower() in ("город", "города", "городе"):
                    match = self.city(
                        prefix.lower(), value, normal(words(data["answer"]))
                    )
                else:
                    match = self.name(prefix, value)
                if not match:
                    continue
                after, evidence = match
                if (
                    value.lower() == after.lower()
                    or Levenshtein.distance(value.lower(), after.lower()) > 2
                ):
                    continue
                yield dict(
                    field=field,
                    before=value,
                    after=after,
                    start=last.start(),
                    stop=last.end(),
                    evidence=evidence,
                )


def preview(data, edits, field):
    result = data[field]
    for edit in sorted(edits, key=lambda x: x["start"], reverse=True):
        if edit["field"] == field:
            result = result[: edit["start"]] + edit["after"] + result[edit["stop"] :]
    return result


def whisper_support(transcript, edit):
    tokens = set(normal(words(transcript)))
    before, after = normal([edit["before"], edit["after"]])
    if (before in tokens) == (after in tokens):
        return None
    return after in tokens


def batch(source, intervals, engine):
    binary, model = engine
    with TemporaryDirectory() as tmp:
        clips = []
        for i, (start, stop) in enumerate(intervals):
            if not 0 <= start < stop <= start + 600:
                raise ValueError("Проверьте границы вопроса для Whisper")
            clip = Path(tmp) / f"{i}.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-threads",
                    "2",
                    "-v",
                    "error",
                    "-ss",
                    str(start),
                    "-i",
                    str(source),
                    "-t",
                    str(stop - start),
                    "-vn",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(clip),
                ],
                check=True,
                timeout=90,
            )
            clips.append(clip)
        subprocess.run(
            [
                str(binary),
                "-m",
                str(model),
                "-l",
                "ru",
                "-t",
                "6",
                "-oj",
                "-np",
                *map(str, clips),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=90 + len(clips) * 90,
        )
        return [load(clip.with_suffix(".wav.json"))["transcription"] for clip in clips]


def verify_audio(root, cases, evidence, directory):
    from .editor import source_for

    selected = [c for c in cases if c.get("suggestions")]
    if not selected:
        return
    source = source_for(root.name)
    binary = directory / "whisper.cpp/build/bin/whisper-cli"
    model = directory / "ggml-large-v3-q5_0.bin"
    windows = [evidence[c["automatic"] - 1] for c in selected]
    intervals = [(e["start"], e["stop"]) for e in windows]
    for case, parts in zip(
        selected, batch(source, intervals, (binary, model)), strict=True
    ):
        transcript = " ".join(p["text"].strip() for p in parts)
        case["whisper"] = transcript
        for edit in case["suggestions"]:
            edit["whisper_agrees"] = whisper_support(transcript, edit)


def review(
    root, out, revision=None, indices=(), suggest=False, lexicon=None, whisper_dir=None
):
    auto = root / "automatic"
    rows = {r["index"]: r for r in load(auto / "questions.json")}
    evidence = load(auto / "evidence.json")
    if (
        not rows
        or len(evidence) != len(rows)
        or list(rows) != list(range(1, len(rows) + 1))
    ):
        raise ValueError("Несогласованные номера исходных вопросов")
    selected = set(indices) or set(rows)
    if not selected <= rows.keys():
        raise ValueError(f"Нет исходных вопросов: {selected - rows.keys()}")
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    archive = None
    if suggest or lexicon or whisper_dir:
        archive = Archive(
            lexicon or WORK / "video/lexicon.sqlite", rows[1]["air_date"], root.name
        )
    for i in sorted(selected):
        data = context(rows[i], evidence[i - 1])
        case = dict(automatic=i, source=data)
        if archive:
            candidates = list(archive.candidates(data))
            if suggest:
                for edit in candidates:
                    request = dict(
                        **data,
                        field=edit["field"],
                        before=edit["before"],
                        after=edit["after"],
                    )
                    edit["model_agrees"] = infer(out, PROMPT, request, Verdict).accept
            case["suggestions"] = candidates
        cases.append(case)

    if whisper_dir:
        verify_audio(root, cases, evidence, whisper_dir)

    # Deliberately open the reference only after all predictions are frozen.
    totals = Counter()
    report = dict(game=root.name, revision=revision, totals=totals, cases=cases)
    if revision is None:
        return report
    export = root / "exports" / str(revision)
    refs = {r["index"]: r for r in load(export / "edited/questions.json")}
    pairs = {
        p["automatic"]: p["edited"]
        for p in load(export / "pairs.json")
        if p["automatic"] and p["edited"]
    }
    totals["unpaired_edited"] = len(refs.keys() - set(pairs.values()))
    inserted = {
        tuple(normal(words(text(refs[n], "question")))): n
        for n in refs.keys() - set(pairs.values())
    }
    for case in cases:
        i = case["automatic"]
        if i not in pairs:
            totals["unpaired_automatic"] += 1
            continue
        totals["paired"] += 1
        case["edited"] = pairs[i]
        case["diff"] = {}
        original = tuple(normal(words(case["source"]["question"])))
        linked = normal(words(text(refs[pairs[i]], "question")))
        if (
            len(original) >= 5
            and original in inserted
            and Levenshtein.normalized_distance(original, linked) > 0.7
        ):
            case["possible_pair"] = inserted[original]
            totals["ambiguous"] += 1
        for field in FIELDS:
            target = text(refs[pairs[i]], field)
            stats = differences(case["source"][field], target)
            case["diff"][field] = stats
            totals[field + "_changed"] += int(stats["distance"] > 0)
            totals[field + "_distance"] += stats["distance"]
            totals[field + "_words"] += stats["reference_words"]
            if archive and field != "topic" and "possible_pair" not in case:
                result = preview(case["source"], case["suggestions"], field)
                delta = differences(result, target)["distance"] - stats["distance"]
                stats["delta"] = delta
                if delta:
                    totals["improved" if delta < 0 else "worsened"] += 1
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=int)
    parser.add_argument("--revision", type=int, help="Frozen export for scoring only")
    parser.add_argument(
        "--index", type=int, nargs="+", help="Automatic question numbers"
    )
    parser.add_argument(
        "--suggest", action="store_true", help="Check archive candidates with Qwen"
    )
    parser.add_argument(
        "--archive", action="store_true", help="Preview archive candidates without Qwen"
    )
    parser.add_argument(
        "--whisper-dir",
        type=Path,
        help="Directory with whisper.cpp and large-v3 Q5 weights",
    )
    args = parser.parse_args()
    root = WORK / "annotations" / str(args.game)
    out = WORK / "proofread" / str(args.game)
    lexicon = WORK / "video/lexicon.sqlite" if args.archive else None
    report = review(
        root, out, args.revision, args.index, args.suggest, lexicon, args.whisper_dir
    )
    name = "suggestions" if args.suggest else "archive" if args.archive else "audit"
    if args.whisper_dir:
        name = "whisper-qwen" if args.suggest else "whisper"
    suffix = "-sample" if args.index else ""
    path = out / f"{name}-{args.revision or 'unscored'}{suffix}.json"
    write(path, report)
    print(path, dict(report["totals"]))
    for case in report["cases"]:
        if case.get("suggestions"):
            print(case["automatic"], case["suggestions"])


if __name__ == "__main__":
    main()
