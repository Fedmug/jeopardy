"""Independent OCR on multiple broadcast frames. Requires local Paddle weights."""

import json
from pathlib import Path
import numpy as np
import cv2
from .vision import OCR_VERSION, highres, read_lines
from .speech import write, identify
from .draft import similarity, clean


class SlavicOCR:
    def __init__(self, folder):
        from paddle import inference
        import yaml

        cfg = inference.Config(
            str(folder / "inference.json"), str(folder / "inference.pdiparams")
        )
        cfg.disable_gpu()
        cfg.disable_mkldnn()
        cfg.disable_glog_info()
        cfg.set_cpu_math_library_num_threads(1)
        self.predictor = inference.create_predictor(cfg)
        chars = yaml.safe_load((folder / "inference.yml").read_text())["PostProcess"][
            "character_dict"
        ]
        self.alphabet = [""] + chars + [" "]
        self.scores = []

    def recognize(self, crop, **_):
        p = self.predictor
        w = round(crop.shape[1] * 48 / crop.shape[0])
        data = np.zeros((1, 3, 48, max(w, 320)), dtype=np.float32)
        data[:, :, :, :w] = cv2.resize(crop, (w, 48)) / 127.5 - 1
        tensor = p.get_input_handle(p.get_input_names()[0])
        tensor.reshape(data.shape)
        tensor.copy_from_cpu(data)
        p.run()
        probs = p.get_output_handle(p.get_output_names()[0]).copy_to_cpu()[0]
        ids = probs.argmax(1)
        keep = (ids != 0) & (ids != np.r_[-1, ids[:-1]])
        self.scores.extend(probs.max(1)[keep].tolist())
        return ["".join(self.alphabet[x] for x in ids[keep])]


def consensus(variants, speech=""):
    valid = [v for v in variants if len(clean(v["text"])) >= 7]
    if not valid:
        return ""

    def score(v):
        t = v["text"]
        return (
            sum(similarity(t, x["text"]) for x in valid) / len(valid)
            + 0.15 * v["score"]
            + 0.5 * similarity(t, speech)
        )

    return max(valid, key=score)["text"]


def sample(source, work, plan, layout, folder=None):
    folder = (
        folder or Path.home() / ".paddlex/official_models/eslav_PP-OCRv5_mobile_rec"
    )
    path = work / "paddle.json"
    key = dict(
        **identify(source),
        layout=layout,
        model=str(folder.resolve()),
        version=OCR_VERSION,
    )
    cache = json.loads(path.read_bytes()) if path.exists() else dict(key=key, frames={})
    if (
        cache["key"].get("version") == 1
        and dict(cache["key"], version=OCR_VERSION) == key
    ):
        cache = dict(key=key, frames={})
    if cache["key"] != key:
        raise ValueError("Different OCR source or layout")
    results = cache["frames"]
    reader = None
    for e in plan["events"]:
        if "caption" not in e:
            continue
        a, b = e["caption"]
        for tick in dict.fromkeys(round(a + (b - a) * f) for f in (0.25, 0.5, 0.75)):
            if str(tick) in results:
                continue
            if reader is None:
                reader = SlavicOCR(folder)
            img = highres(source, tick)
            if layout == "ntv22":
                roi = img[100:610, 187:1095].astype("int16")
                blue, g, r = cv2.split(roi)
                mask = ((r > 146) & (g > 139) & (r - blue > 28)).astype("uint8") * 255
            elif layout == "ntv26":
                mask = cv2.inRange(img[50:670, 76:1204], (0, 135, 145), (150, 255, 255))
            else:
                raise ValueError("Unknown studio layout")
            reader.scores = []
            text = read_lines(reader, mask)
            results[str(tick)] = dict(
                text=text,
                score=round(float(np.mean(reader.scores)), 4) if reader.scores else 0,
            )
            write(path, cache)
    return results
