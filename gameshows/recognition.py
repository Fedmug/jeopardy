"""Audit original recognition against checked edits. Keys are stable video origins."""

import re
from difflib import SequenceMatcher

from .draft import clean
from .dataset import WORK
from .video import load
from .speech import write


def warnings(row, evidence):
    reasons = []
    if row.get("round") == "final":
        reasons.append("Финал")
    elif row.get("tag") in ("auction", "cat"):
        reasons.append("Аукцион" if row["tag"] == "auction" else "Кот в мешке")
    if any(
        e.get("speaker_uncertain")
        for e in (evidence.get("suggestion") or {}).get("evidence", [])
    ):
        reasons.append("Проверьте, кто произнёс комментарий")
    flags = evidence.get("flags", [])
    question = row["question"]
    text = question.get("text", "").strip()
    if evidence.get("ocr") == "" and not question.get("content"):
        reasons.append("Нет титра и вложений. Проверьте, были ли фото или музыка")
    if not text and not (question.get("content") or question.get("voice")):
        reasons.append("Нет текста и вложений вопроса")
    elif re.search(
        r"^(?:номинал\b|ставка\b|ва[- ]банк\b|кому отда|что скажете)", text, re.I
    ):
        reasons.append("Вместо вопроса могли попасть торги или выбор игрока")
    elif "text" in flags:
        reasons.append("Нет уверенного совпадения речи с экраном")
    if "voice" in flags or "possible_answer_in_voice" in flags:
        reasons.append("Проверьте границы чтения")
    if not row["answer"].get("text", "").strip():
        reasons.append("Не распознан правильный ответ")
    return reasons


def audit(root):
    initial = load(root / "initial.json")
    evidence = load(root / "automatic/evidence.json")
    rows = []
    for index, item in enumerate(load(root / "state.json")["items"], 1):
        origin = item["origin"]
        if not origin:
            continue
        before = initial[origin - 1]["row"]
        after = item["row"]
        record = dict(
            index=index,
            origin=origin,
            checked=item["checked"],
            warnings=warnings(before, evidence[origin - 1]),
        )
        if item["checked"]:
            for part in ("question", "answer"):
                a = before[part].get("text", "")
                b = after[part].get("text", "")
                if clean(a) != clean(b):
                    score = SequenceMatcher(
                        None, clean(a), clean(b), autojunk=False
                    ).ratio()
                    record[part] = dict(
                        similarity=round(score, 3), original=a, edited=b
                    )
        rows.append(record)
    return rows


def main():
    report = {}
    for path in sorted((WORK / "annotations").glob("*/automatic/evidence.json")):
        root = path.parents[1]
        rows = audit(root)
        report[root.name] = rows
        major = [
            r["index"] for r in rows if r.get("question", {}).get("similarity", 1) < 0.6
        ]
        print(
            root.name,
            "проверено",
            sum(r["checked"] for r in rows),
            "заметно изменён текст",
            major,
        )
    write(WORK / "recognition.json", report)


if __name__ == "__main__":
    main()
