"""Independent Whisper pass over broadcast windows; no writes to annotation assets."""

import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3

from rapidfuzz.distance import Levenshtein

from .dataset import WORK
from .proofread import Archive, batch, context, normal, words
from .speech import identify, write
from .video import load
from .vision import FPS

log = logging.getLogger(__name__)


def tools():
    configured = os.environ.get("SI_WHISPER_DIR")
    if configured == "off":
        return None
    base = Path(configured).expanduser() if configured else WORK.resolve().parent
    cli = base / "whisper.cpp/build/bin/whisper-cli"
    model = base / "ggml-large-v3-q5_0.bin"
    if cli.is_file() and os.access(cli, os.X_OK) and model.is_file():
        return cli, model


def windows(schedule):
    return [(e["first"] / FPS, e["stop"] / FPS) for e in schedule["events"]]


def cache(work, source, intervals, engine):
    key = [1, identify(source), intervals, *map(identify, engine)]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return work / "dual" / digest


def transcribe(work, source, intervals, engine, progress):
    folder = cache(work, source, intervals, engine)
    folder.mkdir(parents=True, exist_ok=True)
    with (work.parent / "whisper.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        missing = [
            i for i in range(len(intervals)) if not (folder / f"{i}.json").exists()
        ]
        for offset in range(0, len(missing), 8):
            progress(len(intervals) - len(missing) + offset, len(intervals))
            indices = missing[offset : offset + 8]
            results = batch(source, [intervals[i] for i in indices], engine)
            if cache(work, source, intervals, engine) != folder:
                raise ValueError("Видеозапись или модель изменилась во время сверки")
            for i, parts in zip(indices, results, strict=True):
                write(folder / f"{i}.json", parts)
        write(folder / "done.json", dict(total=len(intervals)))


def plausible(original, after, archive):
    old, new = normal([original, after])
    if old.isdecimal() and new.isdecimal():
        return max(len(old), len(new)) >= 2
    if not old.isalpha() or not new.isalpha() or min(len(old), len(new)) < 3:
        return False
    if Levenshtein.normalized_distance(old, new) > 0.35:
        return False
    if archive:
        # A different common inflection is rarely an improvement. Allow a
        # strong archive preference for a previously unseen spelling instead.
        if archive.frequency[old]:
            return False
        if archive.frequency[new] >= 2:
            return True
    if after[0].isupper() and (original[0].isupper() or archive is None):
        return len(old) == len(new)
    return (
        min(len(old), len(new)) >= 6
        and old[-2:] == new[-2:]
        and Levenshtein.distance(old, new) == 1
    )


def compare(row, record, parts, timed, archive=None):
    start, stop = record["start"], record["stop"]
    data = context(row, record)
    known = (
        {(e["field"], e["before"], e["after"]) for e in archive.candidates(data)}
        if archive
        else set()
    )
    # A transferred annotation can have the original reading but no word cache.
    giga = [
        (token, word)
        for word in timed
        if start <= word["start"] < stop
        for token in words(word["text"])
    ]
    if not giga:
        giga = [
            (token, None)
            for token in words(record.get("reading", "") + " " + data["dialogue"])
        ]
    whisper = [(token, part) for part in parts for token in words(part["text"])]
    a, b = [normal([token for token, _ in values]) for values in (giga, whisper)]
    fields = {field: words(data[field]) for field in ("question", "answer")}
    edits = {}
    for op, i, j, k, m in Levenshtein.opcodes(a, b):
        if op != "replace" or j - i != m - k:
            continue
        for left, right in zip(range(i, j), range(k, m)):
            _, stamp = giga[left]
            after, part = whisper[right]
            old, new = a[left], b[right]
            if old == new or old in b:
                continue
            seconds = part["offsets"]
            lo = start + seconds["from"] / 1000
            hi = start + seconds["to"] / 1000
            if stamp:
                if stamp["end"] < lo - 2 or stamp["start"] > hi + 2:
                    continue
                lo, hi = stamp["start"], stamp["end"]
            lo, hi = max(start, lo - 1.4), min(stop, hi + 1.4)
            if hi <= lo:
                continue
            for field, tokens in fields.items():
                matches = [s for s in tokens if normal([s])[0] == old]
                if len(matches) != 1:
                    continue
                original = matches[0]
                backed = (field, original, after) in known
                if not backed and not plausible(original, after, archive):
                    continue
                if (
                    original[0].isupper()
                    and after.islower()
                    and (field == "answer" or tokens[0] == original)
                ):
                    after = after.capitalize()
                # Never guess which of two contradicting readings to prefer.
                edits.setdefault((field, original), {})[after] = dict(
                    field=field,
                    before=original,
                    after=after,
                    start=round(lo, 3),
                    stop=round(hi, 3),
                    archive=backed,
                )
    return dict(
        transcript=" ".join(p["text"].strip() for p in parts),
        edits=[
            next(iter(group.values())) for group in edits.values() if len(group) == 1
        ],
    )


def results(work, root, source, intervals, engine):
    folder = cache(work, source, intervals, engine)
    if not (folder / "done.json").is_file():
        return None
    auto = root / "automatic"
    rows = load(auto / "questions.json")
    records = load(auto / "evidence.json")
    timed = []
    speech = work / "v4_rnnt"
    if (
        (speech / "source.json").is_file()
        and (speech / "words.json").is_file()
        and identify(source).items() <= load(speech / "source.json").items()
    ):
        timed = load(speech / "words.json")
    archive = None
    index = work.parent / "lexicon.sqlite"
    if index.is_file() and rows:
        try:
            archive = Archive(index, rows[0]["air_date"], root.name)
        except sqlite3.Error:
            log.exception("Сверка без словаря")
    results = {}
    for i, (row, record, interval) in enumerate(
        zip(rows, records, intervals, strict=True)
    ):
        if interval != (record["start"], record["stop"]) or row["index"] != i + 1:
            raise ValueError("Сверка не соответствует исходной разметке")
        results[str(i + 1)] = compare(
            row, record, load(folder / f"{i}.json"), timed, archive
        )
    return results
