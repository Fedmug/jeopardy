"""Offline, resumable Whisper transcription of one recording."""

import json

from .corpus import encode


def identify(source):
    stat = source.stat()
    return dict(source=str(source.resolve()), size=stat.st_size, mtime=stat.st_mtime_ns)


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(obj))
    tmp.replace(path)


class AlignmentDecoder:
    """Reuse encoded audio for Whisper's word alignment pass."""

    def __init__(self, model):
        self.decoder = model.decoder
        self.device = model.device
        self.dims = model.dims
        self.alignment_heads = model.alignment_heads

    def __call__(self, features, tokens):
        return self.decoder(tokens, features)


def transcribe(source, work, model="small", threads=2, batch=4):
    import numba
    import torch
    import whisper
    from whisper.timing import find_alignment, merge_punctuations
    from whisper.tokenizer import get_tokenizer

    work.mkdir(parents=True, exist_ok=True)
    meta = dict(**identify(source), model=model)
    manifest = work / "source.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != meta:
        raise ValueError(f"Different recording or model in {work}")
    write(manifest, meta)
    output = work / "words.json"
    if output.exists():
        return json.loads(output.read_bytes())
    # Whisper DTW uses Numba parallel loops. Their OpenMP thread count
    # otherwise replaces Torch's CPU budget after the first aligned word.
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    torch.set_num_threads(threads)
    audio = whisper.load_audio(str(source))
    net = whisper.load_model(model)
    tokenizer = get_tokenizer(
        True, language="ru", task="transcribe", num_languages=net.num_languages
    )
    options = whisper.DecodingOptions(language="ru", fp16=False, temperature=0)
    offsets = list(range(0, len(audio) // 16000 + 1, 28))

    def path(t):
        return work / f"asr-{t:04}.json"

    todo = [t for t in offsets if not path(t).exists()]
    for start in range(0, len(todo), batch):
        torch.set_num_threads(threads)
        times = todo[start : start + batch]
        chunks = [audio[max(0, t - 1) * 16000 : (t + 29) * 16000] for t in times]
        mel = torch.stack(
            [
                whisper.log_mel_spectrogram(whisper.pad_or_trim(x), net.dims.n_mels)
                for x in chunks
            ]
        )
        with torch.no_grad():
            features = net.encoder(mel.to(net.device))
            results = net.decode(features, options)
        for t, chunk, encoded, result in zip(times, chunks, features, results):
            tokens = [tok for tok in result.tokens if tok < tokenizer.eot]
            part = []
            if tokens and len(chunk) > 1600 and result.no_speech_prob < 0.85:
                aligned = find_alignment(
                    AlignmentDecoder(net), tokenizer, tokens, encoded, len(chunk) // 160
                )
                merge_punctuations(aligned, '«("', ".,!?»):;")
                for w in aligned:
                    lo = max(0, t - 1)
                    if w.word.strip() and t <= (w.start + w.end) / 2 + lo < t + 28:
                        part.append(
                            dict(
                                text=w.word.strip(),
                                start=round(float(w.start) + lo, 2),
                                end=round(float(w.end) + lo, 2),
                                confidence=round(float(w.probability), 3),
                            )
                        )
            write(path(t), part)
            print(source.name, t, len(part), flush=True)
    words = [w for t in offsets for w in json.loads(path(t).read_bytes())]
    write(output, words)
    return words


def force_readings(source, work, plan, rows, model="small", threads=2):
    """Time known question texts without treating the reference as recognized speech."""
    import hashlib
    import numba
    import torch
    import whisper
    from whisper.timing import find_alignment
    from whisper.tokenizer import get_tokenizer
    from .vision import FPS

    if len(plan["events"]) != len(rows) or not all(
        e["round"] == r["round"] for e, r in zip(plan["events"], rows)
    ):
        return {}
    path = work / "alignment.json"
    key = hashlib.sha256(encode([identify(source), model, plan, rows])).hexdigest()
    meta = json.loads(path.read_bytes()) if path.exists() else {}
    if meta.get("key") != key:
        meta = dict(key=key, readings={})
    readings = meta["readings"]
    if len(readings) == len(rows):
        return readings
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    torch.set_num_threads(threads)
    net = whisper.load_model(model)
    audio = whisper.load_audio(str(source))
    tokenizer = get_tokenizer(
        True, language="ru", task="transcribe", num_languages=net.num_languages
    )
    for e, r in zip(plan["events"], rows):
        idx = str(r["index"])
        if idx in readings:
            continue
        lo = max(e["first"] / FPS - 1.2, e["last"] / FPS - 2)
        if e["kind"] == "auction":
            lo = max(e["first"] / FPS - 1, e["last"] / FPS - 10)
        elif e["kind"] == "final":
            lo = e["first"] / FPS - 8
        hi = min(e["stop"] / FPS, lo + 29.9)
        chunk = audio[round(lo * 16000) : round(hi * 16000)]
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(chunk), net.dims.n_mels)
        text = r["question"]["text"].strip()
        tokens = tokenizer.encode(" " + text.rstrip(".?!") + ".")
        if len(tokens) > net.dims.n_text_ctx - 6:
            continue
        aligned = find_alignment(
            net, tokenizer, tokens, mel.to(net.device), len(chunk) // 160
        )
        speech = [x for x in aligned if any(c.isalnum() for c in x.word)]
        if not speech:
            continue
        first, last = speech[0], speech[-1]
        readings[idx] = dict(
            start=round(float(lo + max(first.start, first.end - 1.5)), 2),
            end=round(float(lo + min(last.end, last.start + 1.5)), 2),
            confidence=round(
                float(sum(x.probability for x in speech) / len(speech)), 3
            ),
        )
        write(path, meta)
    return readings
