"""Acoustic support for the end of a normal reading. Never split on a click alone."""

import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from .speech import identify, write
from .vision import FPS

RATE = 16000
HZ = 100
HINT = re.compile(
    r"^(?:подскажу|подсказка|уточню|даю подсказку|обратите внимание|по-моему,? видно|ну,? тут совсем вс[её] просто|ваш ответ|время пошло|фальстарт|может быть|пусть будет|я думаю)\b",
    re.I,
)
VERDICT = re.compile(
    r"^(?:да|нет|браво|правильно|совершенно верно|вы правы|верно)\b", re.I
)


def levels(samples):
    """10 ms speech energy and 2 ms high-frequency energy, in dB."""
    frames = samples[: len(samples) // 160 * 160].reshape(-1, 160).astype(np.float32)

    def db(x):
        return 10 * np.log10(1 + np.mean(x * x, axis=1))

    return np.column_stack(
        (db(frames), db(np.diff(frames.reshape(-1, 32), axis=1)).reshape(-1, 5))
    )


def envelope(source):
    # Decode the audio once. Keep only the energy traces, not a second recording.
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "s16le",
        "-",
    ]
    chunks = []
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        while block := proc.stdout.read(RATE * 2 * 10):
            chunks.append(levels(np.frombuffer(block, dtype="<i2")))
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return np.concatenate(chunks) if chunks else np.empty((0, 6))


def impulse(db):
    # Isolated short broadband attack above both neighbouring noise floors.
    if len(db) < 35:
        return None
    rows = np.lib.stride_tricks.sliding_window_view(db, 35)
    floor = np.maximum(rows[:, :12].max(1), rows[:, -12:].max(1))
    peaks = rows[:, 17]
    candidates = np.flatnonzero(
        (peaks > floor + 16) & (peaks > 38) & (peaks == rows.max(1))
    )
    return (int(candidates[0]) + 17) / 500 if len(candidates) else None


def pause(trace, word, next_start, stop):
    start = word["start"]
    # ASR sometimes assigns an entire pause to the last syllable.
    a = max(0, round((start - 2) * HZ))
    b = min(len(trace), round(min(next_start, stop, start + 3.8) * HZ))
    if b - a < 35:
        return
    energy = trace[a:b, 0]
    speech = np.percentile(energy[: max(1, round(start * HZ) - a + 20)], 85)
    if speech < 47:
        return
    quiet = energy < np.clip(speech - 19, 36, 54)
    # Ignore up to 30 ms of isolated sound inside a quiet interval.
    loud = np.flatnonzero(~quiet)
    if not len(loud):
        return
    for left, right in zip(loud, np.r_[loud[1:], len(quiet)]):
        if right - left < 5:
            continue
        begin = (a + int(left) + 1) / HZ
        if not start + 0.09 <= begin <= start + 1.6:
            continue
        end = right
        while end < len(quiet):
            if quiet[end]:
                end += 1
                continue
            if np.count_nonzero(~quiet[end : end + 5]) >= 4:
                break
            end += 1
        duration = (end - left - 1) / HZ
        if duration < 0.23 or quiet[left + 1 : end].mean() < 0.85:
            continue
        click = impulse(trace[a + left + 1 : a + end, 1:].ravel())
        if duration < 0.55 and click is None:
            continue
        # Leave a small pad for quiet consonants. A suspected button may be
        # early, so it never replaces the end of the last spoken word.
        return dict(
            end=round(begin + 0.09, 2),
            pause=round(float(duration), 2),
            click=round(begin + click, 3) if click is not None else None,
        )


def speaker_boundary(area, lo, hi, screen, trace, stop):
    # Require a sustained host reading before a pause, not just an unfamiliar
    # voice: guests, music and overlapping speech are common in these recordings.
    for k in range(lo + 3, min(len(area), hi + 14)):
        left, right = area[k - 1], area[k]
        if right["start"] - left["start"] < 0.7:
            continue
        recent = [w.get("host_score", 0) for w in area[max(lo, k - 4) : k]]
        other = right.get("host_score", 1)
        clear_switch = recent[-1] >= 0.41 and other < 0.1 and max(recent) >= 0.5
        if recent[-1] < 0.36 or (np.median(recent) < 0.44 and not clear_switch):
            continue
        if k > hi:
            extra = area[hi:k]
            if (
                left["start"] - area[hi - 1]["start"] > 7
                or min(w.get("host_score", 0) for w in extra) < 0.39
            ):
                continue
            if area[hi - 1]["text"].endswith((".", "!", "?")) or left["text"].endswith(
                "?"
            ):
                continue
            if any(
                VERDICT.match(phrase) or HINT.match(phrase)
                for phrase in (
                    " ".join(w["text"] for w in extra[j : j + 5])
                    for j in range(len(extra))
                )
            ):
                break
        tail = area[k : k + 4]
        sustained = (
            other < 0.39
            and len(tail) >= 3
            and np.median([w.get("host_score", 1) for w in tail]) < 0.275
        )
        verdict = (
            other < 0.35
            and len(tail) > 1
            and VERDICT.match(" ".join(w["text"] for w in tail[1:]))
            and tail[1].get("host_score", 0) > 0.35
        )
        if not (other <= 0.21 or sustained or verdict):
            continue
        if (
            screen
            and k < hi
            and not (
                other < 0.20 and len(tail) > 1 and tail[1].get("host_score", 1) < 0.24
            )
        ):
            continue
        cue = pause(trace, left, right["start"], stop)
        if not cue and right["start"] - left["start"] >= 1.6 and other < 0.28:
            # The recognizer may miss the last syllables before a quick reply.
            end = min(left["start"] + 1.1, right["start"] - 0.25)
            cue = dict(end=round(end, 2), pause=0.0, click=None)
        if not cue or cue["end"] < area[lo]["start"] + 1:
            continue
        return dict(
            **cue,
            first=area[lo]["start"],
            last=left["start"],
            shortened=k < hi,
            extended=k > hi,
            speaker=True,
        )


def detect(event, words, reading, screen, trace):
    if event["kind"] != "normal" or not reading:
        return
    start, stop = event["first"] / FPS, event["stop"] / FPS
    area = [w for w in words if start - 1.5 <= w["start"] < stop]
    tokens = reading.split()
    if len(tokens) < 3:
        return
    lo = next(
        (
            j
            for j in range(len(area))
            if [w["text"] for w in area[j : j + len(tokens)]] == tokens
        ),
        None,
    )
    if lo is None:
        return
    hi = lo + len(tokens)
    if any("host_score" in w for w in area):
        transition = speaker_boundary(area, lo, hi, screen, trace, stop)
        if transition and transition["end"] >= start + 1:
            return transition
    # A caption protects all matched words, including multi-sentence clues.
    for k in range(hi if screen else lo + 3, hi + 1):
        w = area[k - 1]
        following = area[k : k + 8]
        next_start = following[0]["start"] if following else stop
        if next_start - w["start"] < 0.32:
            continue
        cue = pause(trace, w, next_start, stop)
        if not cue or cue["end"] < max(start + 1, area[lo]["start"] + 1):
            continue
        if k < hi:
            text = " ".join(x["text"] for x in following)
            if re.match(
                r"^(?:назовите|скажите|укажите|кто|какой|какая|что|где|когда|как)\b",
                text,
                re.I,
            ) or VERDICT.match(text):
                continue
            hint = HINT.match(text)
            answer = any(
                VERDICT.match(" ".join(x["text"] for x in following[j:]))
                for j in range(1, min(5, len(following)))
            )
            sentence = w["text"].rstrip('»"').endswith((".", "!", "?"))
            if not (
                hint
                or (answer and (sentence or following[0]["text"].endswith("?")))
                or (
                    sentence
                    and cue["pause"] >= 1.6
                    and not re.match(
                        r"^(?:а|и|но|назовите|скажите|какой|кто|что)\b", text, re.I
                    )
                )
            ):
                continue
        return dict(**cue, first=area[lo]["start"], last=w["start"], shortened=k < hi)


def scan(plan, cases, words, trace):
    return {
        str(case["index"]): cue
        for event, case in zip(plan["events"], cases, strict=True)
        if (
            cue := detect(
                event,
                words,
                case["models"]["combined"]["reading"],
                case["screen"],
                trace,
            )
        )
    }


def store(work, plan, cues):
    write(work / "reading-cues.json", dict(schedule=plan, cues=cues))


def cached(work, plan):
    path = work / "reading-cues.json"
    if path.exists():
        data = json.loads(path.read_bytes())
        if data["schedule"] == plan:
            manual = work / "timings.json"
            overrides = json.loads(manual.read_bytes()) if manual.exists() else {}
            return {
                i: c
                for i, c in data["cues"].items()
                if "voice" not in overrides.get(i, {})
            }
    return {}


if __name__ == "__main__":
    from .dataset import WORK
    from .video import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=int, nargs="+")
    for game in parser.parse_args().games:
        work = WORK / "video" / str(game)
        job = load(work / "job.json")
        source = Path(job["source"])
        if not identify(source).items() <= job.items():
            raise ValueError("Recording changed")
        plan = load(work / "schedule.json")
        from .speaker_track import attach

        words = load(work / "v4_rnnt/words.json")
        attach(work, plan, words, build=True)
        cues = scan(
            plan,
            load(work / "predictions.json"),
            words,
            envelope(source),
        )
        store(work, plan, cues)
        print(
            game,
            len(cues),
            sum(c["click"] is not None for c in cues.values()),
            flush=True,
        )
