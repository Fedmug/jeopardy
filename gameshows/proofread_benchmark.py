"""Compare pinned Qwen servers on frozen archive candidates and reversed controls."""

import argparse
from collections import Counter
from pathlib import Path
import re
from typing import Literal
from time import monotonic

from . import llama_server
from .dialogue import Strict, qwen_prompt
from .proofread import PROMPT, Verdict, WORK, differences, load, preview, text, write

MODELS = {"8b": llama_server.ALIAS, "14b": llama_server.ALIAS_14B}


CHOICE = """Восстанови пропущенное слово [ИМЯ] в расшифровке викторины.
Выбери из двух вариантов правильное русское написание с учётом смысла, фактов и падежа.
Верни букву A или B в поле choice."""


class Choice(Strict):
    choice: Literal["A", "B"]


def trial(server, source, edit, reverse, *, masked=False):
    field = edit["field"]
    before, after = edit["before"], edit["after"]
    if source[field][edit["start"] : edit["stop"]] != before:
        raise ValueError("Фрагмент не совпадает с исходным текстом")
    data = dict(source)
    if reverse:
        data[field] = preview(source, [edit], field)
        before, after = after, before
    if masked:
        pattern = re.compile(r"\b" + re.escape(edit["before"]) + r"\b", re.I)
        data = {k: pattern.sub("[ИМЯ]", v) for k, v in source.items()}
        data.update(A=before, B=after)
        raw = server.complete(qwen_prompt(CHOICE, data), Choice.model_json_schema())
        return Choice.model_validate_json(raw).choice == "B"
    data.update(field=field, before=before, after=after)
    raw = server.complete(qwen_prompt(PROMPT, data), Verdict.model_json_schema())
    return Verdict.model_validate_json(raw).accept


def benchmark(server, reports, *, masked=False):
    totals = Counter()
    rows = []
    for report in reports:
        game, revision = report["game"], report["revision"]
        export = WORK / "annotations" / str(int(game)) / "exports" / str(int(revision))
        refs = {r["index"]: r for r in load(export / "edited/questions.json")}
        for case in report["cases"]:
            if "edited" not in case or "possible_pair" in case:
                continue
            source = case["source"]
            for edit in case["suggestions"]:
                field = edit["field"]
                started = monotonic()
                forward = trial(server, source, edit, False, masked=masked)
                reverse = trial(server, source, edit, True, masked=masked)
                target = text(refs[case["edited"]], field)
                original = differences(source[field], target)["distance"]
                changed = differences(preview(source, [edit], field), target)[
                    "distance"
                ]
                if changed == original:
                    totals["unscored"] += 1
                    continue
                correct, false_alarm = (
                    (forward, reverse) if changed < original else (reverse, forward)
                )
                totals.update(
                    pairs=1,
                    correct=int(correct),
                    false_alarm=int(false_alarm),
                    consistent=int(correct and not false_alarm),
                )
                rows.append(
                    dict(
                        game=game,
                        revision=revision,
                        index=case["automatic"],
                        edit=edit,
                        forward=forward,
                        reverse=reverse,
                        expected_forward=changed < original,
                        seconds=round(monotonic() - started, 2),
                    )
                )
    return dict(totals=totals, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--masked", action="store_true")
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    port = llama_server.port()
    if not port:
        parser.error("Укажите SI_LLAMA_PORT")
    alias = MODELS[args.model]
    server = llama_server.Server(port, expected=alias)
    result = benchmark(server, map(load, args.reports), masked=args.masked)
    folder = WORK / "proofread"
    folder.mkdir(parents=True, exist_ok=True)
    suffix = "-masked" if args.masked else ""
    write(
        folder / f"benchmark-{alias}{suffix}.json",
        dict(model=alias, masked=args.masked, **result),
    )
    print(alias, result["totals"])
    for row in result["rows"]:
        print(
            row["game"],
            row["index"],
            row["edit"]["after"],
            row["forward"],
            row["reverse"],
            row["seconds"],
        )


if __name__ == "__main__":
    main()
