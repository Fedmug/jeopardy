"""Optional second opinion for individually selected review items.

Run from the project root with python -m AI.extract_svoya_igra.
No uploading of complete recordings. Responses never replace local drafts.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from pydantic import BaseModel, ConfigDict

from gameshows.speech import identify, write


class Attempt(BaseModel):
    answer: str
    correct: bool


class Suggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str | None
    price: int | None
    question: str | None
    answer: str | None
    players_answers: list[Attempt]


PROMPT = """Проверь один фрагмент «Своей игры». Восстанови тему, номинал, текст
заданного вопроса и принятый правильный ответ. Укажи все реплики игроков с
признаком правильности. Не додумывай отсутствующие сведения. Если данных
нет, укажи null, для списка ответов игроков используй пустой список."""


def excerpt(source, start, stop):
    if not 0 <= start < stop or stop - start > 60:
        raise ValueError("Select a question shorter than 60 seconds")
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(start),
            "-i",
            str(source),
            "-t",
            str(stop - start),
            "-vf",
            "scale=768:-2,fps=3",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "80k",
            "-movflags",
            "frag_keyframe+empty_moov",
            "-f",
            "mp4",
            "-",
        ]
    )
    if not data or len(data) > 14_000_000:
        raise ValueError("Invalid or oversized excerpt")
    return data


def review(work, indices, model, limit):
    from google import genai
    from google.genai import types

    job = json.loads((work / "job.json").read_bytes())
    source = Path(job["source"])
    if not identify(source).items() <= job.items():
        raise ValueError("Recording has changed")
    items = {x["index"]: x for x in json.loads((work / "review.json").read_bytes())}
    cache = work / "cloud"
    cache.mkdir(exist_ok=True)
    client = None
    if not 0 < len(indices) <= limit:
        raise ValueError("Too many requests for --limit")
    for i in indices:
        item = items[i]
        if not item["review"]:
            raise ValueError(f"{i} is not marked for review")
        start, stop = max(0, item["start"] - 3), item["stop"]
        key = hashlib.sha256(
            json.dumps([job, i, model, start, stop, PROMPT], sort_keys=True).encode()
        ).hexdigest()[:16]
        out = cache / f"{i}-{key}.json"
        if not out.exists():
            if client is None:
                client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            data = excerpt(source, start, stop)
            result = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=data, mime_type="video/mp4"),
                    PROMPT,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=Suggestion,
                    temperature=0,
                ),
            )
            suggestion = Suggestion.model_validate_json(result.text)
            write(
                out,
                dict(
                    model=model,
                    start=start,
                    stop=stop,
                    suggestion=suggestion.model_dump(),
                ),
            )
        print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--index", type=int, action="append", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    review(args.work, args.index, args.model, args.limit)
