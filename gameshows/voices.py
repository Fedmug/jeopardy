"""Episode-local acoustic check using readings and next board selections as examples."""

from functools import lru_cache
import subprocess

import numpy as np
import cv2

RATE = 16000
HOP = 0.02


def cepstra(samples):
    """One vector per 20 ms, with a 25 ms window and 32 mel filters."""
    frames = np.lib.stride_tricks.sliding_window_view(samples, 400)[::320]
    power = abs(np.fft.rfft(frames * np.hanning(400), 512)) ** 2
    hz = np.linspace(0, RATE // 2, power.shape[1])
    points = np.geomspace(780, 7900, 34) - 700
    ramps = (hz[None, :] - points[:-1, None]) / np.diff(points)[:, None]
    bank = np.maximum(0, np.minimum(ramps[:-1], 1 - ramps[1:]))
    return cv2.dct(np.log1p(power @ bank.T), flags=cv2.DCT_ROWS)[:, :16].astype("f")


@lru_cache(maxsize=1)
def features(source, mtime):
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
    audio = np.frombuffer(subprocess.check_output(command), dtype="<i2")
    return np.vstack(
        [
            cepstra(audio[i : i + RATE * 10 + 80])
            for i in range(0, len(audio) - 399, RATE * 10)
        ]
    )


def vector(frames, start, stop):
    piece = frames[round(start / HOP) : round(stop / HOP)]
    if len(piece) < 40:
        return None
    loud = piece[piece[:, 0] >= np.percentile(piece[:, 0], 25), 1:]
    return np.r_[loud.mean(axis=0), loud.std(axis=0)]


def examples(frames, cases):
    host, players = [], []
    for case in cases:
        window = case["window"]
        reading = window["reading"]
        if (
            window["aligned"]
            and case["kind"] == "normal"
            and reading["stop"] - reading["start"] >= 3
        ):
            # Avoid the introduction and a possible first attempt at the end.
            mid = (reading["start"] + reading["stop"]) / 2
            v = vector(frames, mid - 0.7, mid + 0.7)
            if v is not None:
                host.append(v)
        order = window.get("selection")
        if order:
            v = vector(frames, order["start"], min(order["stop"], order["start"] + 1.4))
            if v is not None:
                players.append(v)
    return np.array(host), np.array(players)


def direction(host, players):
    # Shrink the within-class covariance towards its diagonal for short games.
    centered = np.vstack([host - host.mean(0), players - players.mean(0)])
    cov = np.cov(centered.T)
    reg = cov + np.diag(np.diag(cov) + 1e-5)
    return np.linalg.solve(reg, players.mean(0) - host.mean(0))


def calibrate(host, players):
    if min(len(host), len(players)) < 15:
        return None
    # Calibrate on held-out turns, not on the phrases being fitted.
    scores = [[], []]
    for fold in range(5):
        a, b = [np.arange(len(x)) % 5 == fold for x in (host, players)]
        axis = direction(host[~a], players[~b])
        for group, x in zip(scores, (host[a], players[b])):
            group.extend(
                (x - host[~a].mean(0))
                @ axis
                / max(1e-6, (players[~b].mean(0) - host[~a].mean(0)) @ axis)
            )
    threshold = max(0.75, np.percentile(scores[0], 97))
    if np.mean(np.array(scores[1]) > threshold) < 0.3:
        return None
    axis = direction(host, players)
    return axis, (host.mean(0) + threshold * (players.mean(0) - host.mean(0))) @ axis


def profile(work, cases):
    from .video import load
    from pathlib import Path

    source = Path(load(work / "job.json")["source"])
    if not source.is_file():
        return None
    try:
        frames = features(source, source.stat().st_mtime_ns)
        model = calibrate(*examples(frames, cases))
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        np.linalg.LinAlgError,
    ) as exc:
        print(f"Проверка голосов недоступна: {exc}", flush=True)
        return None
    return (frames, model) if model is not None else None


def check_comment(frames, model, result):
    if model is None or not result.get("comment"):
        return
    evidence = next((e for e in result["evidence"] if e["role"] == "пояснение"), None)
    if not evidence:
        return
    v = vector(frames, evidence["start"], evidence["stop"])
    axis, threshold = model
    if v is not None and v @ axis > threshold:
        # Votes and speeches can overlap. A mismatch alone cannot disprove a quote.
        result["doubts"].append(
            "Голос в пояснении похож на голос игрока. Проверьте запись."
        )
        evidence["speaker_uncertain"] = True
