"""Collect a diagnostic contact sheet per recording, without changing any jobs."""

from pathlib import Path
import subprocess
import cv2
import numpy as np
from .archive import probe
from .speech import write


def sample(path):
    info = probe(path)
    # Decode keyframes only, keeping their actual presentation times.
    cmd = [
        "ffmpeg",
        "-loglevel",
        "info",
        "-threads",
        "1",
        "-skip_frame",
        "nokey",
        "-ss",
        "180",
        "-t",
        "480",
        "-i",
        str(path),
        "-an",
        "-filter_threads",
        "1",
        "-vf",
        "scale=192:108,showinfo",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    import re

    times = [
        round(180 + float(t), 2)
        for t in re.findall(rb"pts_time:\s*([\d.e+-]+)", result.stderr)
    ]
    frames = np.frombuffer(result.stdout, np.uint8).reshape(-1, 108, 192, 3)
    scores = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 45, 120) > 0
        # Repeated horizontal separators, then sparse lettering on a uniform field.
        lines = edges.mean(1)
        flat = (cv2.dilate(gray, None) - cv2.erode(gray, None) < 15).mean()
        scores.append(
            [sum(sorted(lines)[-8:]), flat * min(0.08, edges.mean()), edges.mean()]
        )
    picks = []
    for axis in (0, 1, 2):
        for i in np.argsort(np.array(scores)[:, axis])[::-1]:
            if all(
                abs(times[i] - times[j]) > 10
                and cv2.absdiff(frames[i], frames[j]).mean() > 12
                for j in picks
            ):
                picks.append(int(i))
                if len(picks) == (axis + 1) * 3:
                    break
    info["seconds"] = [times[i] for i in picks]
    return info, np.hstack([frames[i] for i in picks])


def main():
    out = Path(".work/layouts")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for year in range(2001, 2026):
        for n, p in enumerate(
            sorted(
                p
                for p in Path("ArchiveNTV", str(year)).rglob("*")
                if p.suffix.lower() in {".mp4", ".mkv", ".avi", ".ts", ".mov", ".webm"}
            )
        ):
            name = f"{year}-{n+1}.jpg"
            try:
                info, sheet = sample(p)
                cv2.imwrite(str(out / name), sheet)
                rows.append(dict(sheet=name, **info))
            except (
                ValueError,
                IndexError,
                subprocess.CalledProcessError,
                StopIteration,
            ) as exc:
                rows.append(dict(source=str(p), error=str(exc)))
            write(out / "index.json", rows)
            print(name, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main()
