"""Restore the January 2022 manual transcript using reviewed broadcast cues."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
import cv2
from .dataset import DATA, WORK, inventory, inspect_rows
from .archive import recording_date
from .speech import write, identify
from .vision import highres, FPS
from .draft import align, clip, spoken


def upper_first(s):
    return (
        re.sub("[a-zа-яёA-ZА-ЯЁ]", lambda m: m[0].upper(), s, count=1)
        if not s[:1].isdigit()
        else s
    )


def convert(old, day):
    rows = []
    for i, x in enumerate(old, 1):
        if x["year"] != int(day[:4]) or x.get("content") not in (None, "image"):
            raise ValueError(f"Unexpected legacy record {i}")
        row = dict(index=i, air_date=day, topic=x["topic"], round=x["round"])
        for k in ["price", "tag"]:
            if x.get(k) is not None:
                row[k] = x[k]
        row.update(
            question=dict(text=x["question"]),
            answer=dict(text=upper_first(x["answer"])),
        )
        if x.get("players_answers"):
            row["players_answers"] = [
                dict(answer=upper_first(s), correct=v)
                for s, v in x["players_answers"].items()
            ]
        rows.append(row)
    return rows


def prepare(source, apply=False):
    work = WORK / "video/1928"
    target = DATA / "1928"
    day = recording_date(source)
    with source.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "4c7df11e3935b3ec4e643a1041b4e4404ad8372e8fceb81e7fe5572b3a743d68"
            or day != "2022-01-22"
        ):
            raise ValueError("Timing profile requires the original 1928 recording")
    work.mkdir(exist_ok=True, parents=True)
    original = work / "original.json"
    if not original.exists():
        shutil.copy2(target / "questions.json", original)
    old = json.loads(original.read_bytes())
    rows = convert(old, day)
    cues = json.loads(Path(__file__).with_name("1928.json").read_bytes())
    profile = []
    for i, (row, e) in enumerate(zip(rows, cues, strict=True)):
        if old[i].get("content") and "question" not in e:
            raise ValueError(i + 1)
        stop = cues[i + 1]["first"] if i + 1 < len(cues) else 2461
        event = dict(
            first=round(e["first"] * FPS),
            last=round(e["last"] * FPS),
            stop=round(stop * FPS),
            kind=row.get("tag", "final" if row["round"] == "final" else "normal"),
            round=row["round"],
            row=None,
        )
        if "caption" in e:
            event["caption"] = [round(x * FPS) for x in e["caption"]]
        profile.append(event)
    write(work / "schedule.json", dict(layout="ntv22", events=profile))
    write(work / "job.json", dict(**identify(source), game=1928, day=day, fps=FPS))
    cache = work / "v4_rnnt"
    if not (cache / "words.json").exists():
        from .giga import transcribe_giga

        transcribe_giga(source, work)
    if (
        not identify(source).items()
        <= json.loads((cache / "source.json").read_bytes()).items()
    ):
        raise ValueError("Stale speech")
    words = json.loads((cache / "words.json").read_bytes())
    out = work / "enriched"
    out.mkdir(exist_ok=True)
    report = []
    for i, (row, e, event) in enumerate(zip(rows, cues, profile, strict=True), 1):
        area = [
            w
            for w in words
            if e["first"] - 0.5 <= w["start"] < event["stop"] / FPS - 0.3
        ]
        l, h, score = align(row["question"]["text"], area)
        if not h or score < 0.8:
            raise ValueError(f"Check question {i}")
        start = e.get("start", area[l]["start"] - 0.12)
        end = e.get(
            "end",
            min(
                area[h - 1]["start"] + 1.25,
                area[h - 1]["end"] + 0.05,
                area[h]["start"] if h < len(area) else event["stop"] / FPS,
            ),
        )
        if not e["first"] - 0.7 <= start < end < event["stop"] / FPS:
            raise ValueError(i)
        name = f"1928_{i}_voice.mp3"
        clip(source, out / name, start, end)
        row["question"]["voice"] = name
        item = dict(
            index=i,
            start=start,
            end=end,
            score=score,
            asr=spoken(area[l:h]),
            following=spoken(area[h : h + 5]),
            pictures={},
        )
        for role in ["question", "answer"]:
            if role not in e:
                continue
            if not e["first"] <= e[role] < event["stop"] / FPS:
                raise ValueError(i)
            name = f"1928_{i}{'_2' if item['pictures'] else ''}.jpg"
            frame = highres(source, round(e[role] * FPS))
            crop = frame[90:621, 172:1111]
            if not cv2.imwrite(str(out / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise IOError(name)
            row[role]["content"] = [name]
            item["pictures"][role] = e[role]
        report.append(item)
    issues = inspect_rows("1928", rows, inventory(out))
    if any(v["status"] == "error" for v in issues):
        raise ValueError(issues)
    write(work / "media.json", report)
    write(out / "questions.json", rows)
    print(len(rows), len(inventory(out)), issues)
    if apply:
        if (
            target / "questions.json"
        ).read_bytes() != original.read_bytes() or inventory(target):
            raise ValueError("Dataset changed since backup")
        for name in inventory(out):
            shutil.copy2(out / name, target / name)
        write(target / "questions.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.apply)
