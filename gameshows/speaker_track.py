"""Episode-local voice verification. Persist scores, never speaker embeddings."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

RATE = 16000
MODEL_SHA = "0be5daa2973ccf935ff75016ac908e78a2b8bba6b0d92a4d51474a6f4e767704"


def extract(source, words, events, folder):
    model = folder / "cam.onnx"
    with model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("Проверьте контрольную сумму CAM++")
    sys.path.insert(0, str(folder / "lib"))
    import sherpa_onnx as so

    net = so.SpeakerEmbeddingExtractor(
        so.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=1)
    )
    pcm = np.frombuffer(
        subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(source),
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "s16le",
                "-",
            ]
        ),
        dtype="<i2",
    )

    def embed(start, stop):
        samples = (
            pcm[max(0, round(start * RATE)) : round(stop * RATE)].astype("f") / 32768
        )
        if len(samples) < RATE * 0.5:
            return None
        stream = net.create_stream()
        stream.accept_waveform(RATE, samples)
        stream.input_finished()
        if not net.is_ready(stream):
            return None
        vector = np.asarray(net.compute(stream))
        return vector / max(1e-8, np.linalg.norm(vector))

    # Use the early middle of normal readings, clear of the selection and first reply.
    anchors = []
    for first, stop in events:
        if stop - first < 8:
            continue
        v = embed(first + 1.6, first + 4.6)
        if v is not None:
            anchors.append(v)
    if len(anchors) < 15:
        raise ValueError("Недостаточно примеров чтения")
    matrix = np.array(anchors)
    affinity = np.median(matrix @ matrix.T, axis=1)
    if np.median(affinity) < 0.25:
        raise ValueError("Нет устойчивого голоса ведущего")
    host = matrix[affinity >= np.median(affinity)].mean(0)
    host /= np.linalg.norm(host)
    scores = []
    for word in words:
        t = word["start"]
        center = t + min(0.32, (word["end"] - t) / 2)
        v = embed(center - 0.55, center + 0.55)
        scores.append(round(float(v @ host), 3) if v is not None else None)
    return scores


def attach(work, plan, words, *, build=False):
    """Attach scores in memory only. Never mutate the shared GigaAM transcript."""
    from .speech import identify, write
    from .video import load
    from .vision import FPS

    for word in words:
        word.pop("host_score", None)
    folder = work.parent.parent / "speaker"
    cache = work / "speaker-track.json"
    if not cache.is_file() and not (build and (folder / "cam.onnx").is_file()):
        return False
    try:
        job = load(work / "job.json")
        source = Path(job["source"])
        identity = identify(source)
        if not identity.items() <= job.items():
            return False
        events = [
            (e["last"] / FPS, e["stop"] / FPS)
            for e in plan["events"]
            if e["kind"] == "normal"
        ]
        times = [(w["start"], w["end"]) for w in words]
        key = hashlib.sha256(
            json.dumps([1, MODEL_SHA, identity, events, times], sort_keys=True).encode()
        ).hexdigest()
        try:
            saved = load(cache) if cache.is_file() else {}
        except ValueError:
            saved = {}
        cached = isinstance(saved, dict) and saved.get("key") == key
        if cached:
            scores = saved["scores"]
        elif build and (folder / "cam.onnx").is_file():
            print("Анализ голоса ведущего", flush=True)
            request = dict(
                source=str(source), folder=str(folder), events=events, words=words
            )
            raw = subprocess.check_output(
                [sys.executable, __file__],
                input=json.dumps(request).encode(),
                timeout=600,
            )
            scores = json.loads(raw)
            if identify(source) != identity:
                return False
        else:
            return False
        if len(scores) != len(words) or not all(
            s is None or isinstance(s, (int, float)) and -1 <= s <= 1 for s in scores
        ):
            return False
        if not any(s is not None for s in scores):
            return False
        if not cached:
            write(cache, dict(key=key, scores=scores))
        for w, s in zip(words, scores):
            if s is not None:
                w["host_score"] = s
        return True
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Анализ голоса недоступен: {exc}", flush=True)
        return False


def speaker(scores):
    if scores:
        score = float(np.median(scores))
        if score >= 0.41:
            return "ведущий"
        if score <= 0.23:
            return "другой голос"
    return "неясно"


def turns(words, start, stop):
    """Label only clear matches. Other voices include guests, not just players."""
    area = [w for w in words if start <= w["start"] < stop]
    if not any("host_score" in w for w in area):
        return []
    groups = []
    for w in area:
        role = speaker([w["host_score"]]) if "host_score" in w else "неясно"
        if (
            not groups
            or groups[-1]["speaker"] != role
            or w["start"] - groups[-1]["stop"] > 0.75
        ):
            groups.append(dict(speaker=role, start=w["start"], text=w["text"]))
        else:
            groups[-1]["text"] += " " + w["text"]
        groups[-1]["stop"] = min(stop, w["end"])
    return groups


def annotate(result, words, final=False):
    for quote in result["evidence"]:
        scores = [
            w["host_score"]
            for w in words
            if quote["start"] <= w["start"] < quote["stop"] and "host_score" in w
        ]
        label = speaker(scores)
        if label == "неясно":
            continue
        host = label == "ведущий"
        quote["speaker"] = label
        role = quote["role"]
        if not final and (
            (host and role == "попытка")
            or (not host and role in ("пояснение", "оценка", "ответ ведущего"))
        ):
            quote["speaker_uncertain"] = True
            warning = f"Проверьте, кто говорит ({role}): {quote['quote']}"
            if warning not in result["doubts"]:
                result["doubts"].append(warning)


if __name__ == "__main__":
    request = json.load(sys.stdin)
    scores = extract(
        request["source"], request["words"], request["events"], Path(request["folder"])
    )
    print(json.dumps(scores, allow_nan=False))
