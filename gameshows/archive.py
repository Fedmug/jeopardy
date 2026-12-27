"""Inventory local recordings, retaining all variants of a broadcast."""

from datetime import date
from pathlib import Path
import json
import re
import subprocess

from .speech import identify, write


def recording_date(path):
    name = path.stem
    match = re.search(r"(?<!\d)(20\d\d)[._-](\d\d)[._-](\d\d)(?!\d)", name)
    if match:
        year, month, day = map(int, match.groups())
    else:
        match = re.match(r"(?:\d+(?:\.\d+)*_+)?(\d\d)_(\d\d)_(\d{4}|\d\d)(?!\d)", name)
        if not match:
            return None
        day, month, year = map(int, match.groups())
        if year < 100:
            year += 2000
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def probe(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,codec_name:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    meta = json.loads(result.stdout)
    video = next(s for s in meta["streams"] if s["codec_type"] == "video")
    audio = next(s for s in meta["streams"] if s["codec_type"] == "audio")
    return dict(
        **identify(path),
        date=recording_date(path),
        duration=float(meta["format"]["duration"]),
        width=video["width"],
        height=video["height"],
        audio=audio["codec_name"],
    )


def inventory(roots, output):
    variants = {}
    failed = []
    for path in sorted(
        {
            p.resolve()
            for root in roots
            for p in root.rglob("*")
            if p.suffix.lower() in {".mkv", ".mp4", ".avi", ".webm", ".mov", ".ts"}
            and p.is_file()
        }
    ):
        try:
            info = probe(path)
            if info["date"]:
                variants.setdefault(info["date"], []).append(info)
            else:
                failed.append(dict(source=str(path), error="No date"))
        except (
            StopIteration,
            KeyError,
            ValueError,
            subprocess.CalledProcessError,
        ) as exc:
            failed.append(
                dict(source=str(path), error=str(exc) or "Missing audio/video stream")
            )
    for group in variants.values():
        group.sort(key=lambda r: (-round(r["duration"]), r["size"]))
    write(output, dict(recordings=variants, unresolved=failed))
    print(
        len(variants),
        "dates,",
        sum(map(len, variants.values())),
        "recordings,",
        len(failed),
        "unresolved",
    )


def queue(archive, output):
    """Use explicit calendar IDs; never infer a missing index from neighbors."""
    dates = json.loads(Path(__file__).with_name("season_2026.json").read_bytes())
    recordings = json.loads(archive.read_bytes())["recordings"]
    tasks = []
    for game, day in dates.items():
        if day in recordings:
            choice = recordings[day][0]
            # Prefer a processed variant on reruns, including a shorter TV edit.
            marker = output.parent / game / "source.json"
            if marker.exists():
                selected = json.loads(marker.read_bytes())
                choice = next(
                    (v for v in recordings[day] if selected["source"] == v["source"]),
                    choice,
                )
            tasks.append(dict(game=int(game), date=day, source=choice["source"]))
    write(output, tasks)
