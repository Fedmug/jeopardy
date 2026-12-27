"""Compare heuristic, direct, and solve-then-extract modes against frozen exports."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import resource
from time import monotonic

from .benchmark import answer_status
from .dialogue import WORK, analyse, clean, inputs, load, write


def score(reference, result):
    expected = reference.get("players_answers", [])
    actual = result["players_answers"]
    matcher = SequenceMatcher(
        None,
        *[[clean(a["answer"]) for a in group] for group in (expected, actual)],
        autojunk=False,
    )
    matched = correct = 0
    for i, j, size in matcher.get_matching_blocks():
        matched += size
        correct += sum(
            expected[i + k]["correct"] == actual[j + k]["correct"] for k in range(size)
        )
    comment = reference.get("comment", "")
    return Counter(
        questions=1,
        accepted=int(
            answer_status(reference, result["answer"]) in ("Точно", "По смыслу")
        ),
        answered=int(bool(result["answer"])),
        expected=len(expected),
        predicted=len(actual),
        matched=matched,
        correct=correct,
        comments=int(bool(result["comment"])),
        annotated=int(bool(comment)),
        comment_overlap=int(bool(comment and result["comment"])),
        exact_comments=int(
            bool(comment) and clean(comment) == clean(result["comment"])
        ),
        unsupported=sum(
            d.startswith("Нет подтверждения") for d in result.get("doubts", [])
        ),
    )


def run(game, indices=None, modes="ABC"):
    work = WORK / "video" / str(game)
    root = WORK / "annotations" / str(game)
    export = root / "exports" / {2248: "471", 2265: "586"}[game]
    cases, words = inputs(work)
    baseline = load(root / "automatic/questions.json")
    refs = load(export / "edited/questions.json")
    pairs = {
        r["automatic"]: r["edited"]
        for r in load(export / "pairs.json")
        if r["automatic"]
    }
    if load(work / "schedule.json") != load(root / "automatic/schedule.json"):
        raise ValueError("Schedule changed since annotation")
    report = {}
    for mode in modes:
        totals = Counter()
        rows = []
        begin = monotonic()
        for i in indices or sorted(pairs):
            if i not in pairs:
                raise ValueError(f"No reference pair for {i}")
            if mode == "A":
                row = baseline[i - 1]
                result = dict(
                    answer=row["answer"].get("text", ""),
                    players_answers=row.get("players_answers", []),
                    comment=row.get("comment", ""),
                )
            else:
                result = analyse(work, cases[i - 1], words, mode)
            counts = score(refs[pairs[i] - 1], result)
            totals.update(counts)
            rows.append(dict(index=i, result=result, metrics=counts))
            print(
                game,
                mode,
                i,
                result["answer"],
                round(monotonic() - begin, 1),
                flush=True,
            )
        report[mode] = dict(
            metrics=totals,
            seconds=round(monotonic() - begin, 2),
            peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            rows=rows,
        )
        write(
            work / ("dialogue-sample.json" if indices else "dialogue-benchmark.json"),
            report,
        )
        print(totals, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=int, choices=[2248, 2265])
    parser.add_argument("--index", type=int, nargs="+")
    parser.add_argument("--modes", choices=["A", "AB", "ABC"], default="ABC")
    args = parser.parse_args()
    run(args.game, args.index, args.modes)
