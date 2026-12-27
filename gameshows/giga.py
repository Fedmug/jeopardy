"""Independent local Russian ASR. Keep Whisper's word cache intact."""

import json
import subprocess
import tempfile
from pathlib import Path
from .speech import identify, write


def transcribe_giga(
    source, work, threads=2, device="cpu", model="v4_rnnt", root=".work/gigaam"
):
    cache = work / model
    cache.mkdir(parents=True, exist_ok=True)
    identity = dict(**identify(source), model=model, stride=26)
    meta = cache / "source.json"
    if meta.exists() and json.loads(meta.read_bytes()) != identity:
        raise ValueError("Different GigaAM recording")
    write(meta, identity)
    output = cache / "words.json"
    if output.exists():
        return json.loads(output.read_bytes())
    import torch
    import gigaam

    torch.set_num_threads(threads)
    network = gigaam.load_model(model, device=device, download_root=str(root))
    seconds = float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(source),
            ]
        )
    )
    words = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "chunk.wav"
        for t in range(0, int(seconds) + 1, 26):
            if t >= seconds:
                break
            part = cache / f"{t:04}.json"
            if not part.exists():
                start = max(0, t - 2)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-ss",
                        str(start),
                        "-i",
                        str(source),
                        "-t",
                        "29.98",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        str(path),
                    ],
                    check=True,
                )
                result = network.transcribe(str(path), word_timestamps=True)["e2e"]
                group = [
                    dict(
                        text=w.text.strip(),
                        start=round(start + float(w.start), 3),
                        end=round(start + float(w.end), 3),
                    )
                    for w in result.words or []
                    if t <= start + (w.start + w.end) / 2 < t + 26 and w.text.strip()
                ]
                write(part, group)
                print(work.name, t, len(group), flush=True)
            words.extend(json.loads(part.read_bytes()))
    write(output, words)
    return words
