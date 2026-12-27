"""Run the NTV 16:9 pipeline without updating the curated dataset."""

import argparse
from datetime import date
import json
from pathlib import Path
import sys

from .archive import inventory, probe, queue
from .dataset import WORK, DATA
from .draft import produce
from .speech import transcribe, write, identify, force_readings
from .vision import FPS, frames, schedule, ocr, pictures, extract_pictures


def load(path):
    return json.loads(path.read_bytes())


def process(source, work, game, day=None, model="small", threads=2, visual_only=False):
    metadata = probe(source)
    day = day or metadata["date"]
    if not day:
        raise ValueError("Unknown broadcast date. Supply --date.")
    date.fromisoformat(day)
    if metadata["date"] and day != metadata["date"]:
        raise ValueError("Recording date conflicts with file name")
    reference = DATA / str(game)
    if (reference / "questions.json").exists():
        if load(reference / "questions.json")[0]["air_date"] != day:
            raise ValueError("Game number does not match dataset date")
    else:
        reference = None
    if work.resolve().is_relative_to(DATA.resolve()):
        raise ValueError("Choose an output directory outside dataset_ru")
    work.mkdir(parents=True, exist_ok=True)
    key = dict(**identify(source), game=game, day=day, fps=FPS)
    job = work / "job.json"
    if job.exists() and load(job) != key:
        raise ValueError(f"Different episode in {work}")
    for marker in ["frames.json", "source.json"]:
        if (work / marker).exists() and not identify(source).items() <= load(
            work / marker
        ).items():
            raise ValueError(f"Different recording in {work}")
    write(job, key)
    schedule_file = work / "schedule.json"
    pics_file = work / "pics.json"
    if schedule_file.exists() and load(schedule_file).get("layout", "ntv26") != "ntv26":
        raise ValueError(
            "Different studio layout. Use gameshows.manual for 1928 and gameshows.benchmark for comparisons."
        )
    video = None
    if not schedule_file.exists() or not pics_file.exists():
        video = frames(source, work)
        plan = schedule(video)
        pics = {str(i): pictures(video, e) for i, e in enumerate(plan["events"], 1)}
        write(schedule_file, plan)
        write(pics_file, pics)
    else:
        plan = load(schedule_file)
        pics = load(pics_file)
        # A new pass can recover the reveal omitted by the old 40 s limit.
        if (work / "frames.bgr").exists():
            video = frames(source, work)
            for i, event in enumerate(plan["events"], 1):
                if event["kind"] == "cat" or not pics.get(str(i)):
                    pics[str(i)] = pictures(video, event)
            write(pics_file, pics)
    readings = ocr(source, work, plan)
    extract_pictures(
        source,
        work,
        [t for group in pics.values() for t in group],
        previews=video if plan.get("single_selection") else None,
        compact=plan["events"][0].get("compact", False),
    )
    if visual_only:
        return dict(events=len(plan["events"]), stills=sum(map(len, pics.values())))
    words = transcribe(source, work, model, threads)
    from .topics import round_titles

    readings = round_titles(source, work, plan, readings, words)
    forced = (
        force_readings(
            source, work, plan, load(reference / "questions.json"), model, threads
        )
        if reference
        else {}
    )
    from .classify import classify_video

    summary = produce(
        source, work, game, day, plan, readings, words, pics, reference, forced
    )
    classify_video(work)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK / "video")
    commands = parser.add_subparsers(dest="action", required=True)
    catalog = commands.add_parser("index")
    catalog.add_argument("roots", type=Path, nargs="+")
    single = commands.add_parser("run")
    single.add_argument("source", type=Path)
    single.add_argument("--game", type=int, required=True)
    single.add_argument("--date")
    batch = commands.add_parser("batch")
    batch.add_argument("manifest", type=Path, help="JSON list of {game,source,date}")
    for cmd in (single, batch):
        cmd.add_argument("--threads", type=int, default=2)
        cmd.add_argument("--model", default="small")
        cmd.add_argument("--visual-only", action="store_true")
    args = parser.parse_args(argv)
    if args.work.resolve().is_relative_to(DATA.resolve()):
        parser.error("Use a work directory outside dataset_ru")
    args.work.mkdir(parents=True, exist_ok=True)
    if args.action == "index":
        if any(not root.is_dir() for root in args.roots):
            parser.error("Recording directory not found")
        inventory(args.roots, args.work / "archive.json")
        queue(args.work / "archive.json", args.work / "season_2026.json")
        return 0
    if args.threads < 1:
        parser.error("Positive thread count required")
    jobs = load(args.manifest) if args.action == "batch" else [vars(args)]
    failed = False
    for job in jobs:
        try:
            game = int(job["game"])
            if game < 1:
                raise ValueError("Invalid episode number")
            stats = process(
                Path(job["source"]),
                args.work / str(game),
                game,
                job.get("date"),
                args.model,
                args.threads,
                args.visual_only,
            )
            print(game, stats, flush=True)
        except Exception as exc:
            if args.action == "run":
                raise
            print(job, exc, file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
