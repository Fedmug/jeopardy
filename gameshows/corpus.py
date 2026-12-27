"""Shared on-disk format for wiki imports and migrated episodes."""

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic.json_schema import SkipJsonSchema
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

Text = Annotated[str, Field(pattern=r"\S")]
Media = Annotated[list[Text], Field(min_length=1)]


def absent():
    return None


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    @field_validator("*", mode="before")
    @classmethod
    def reject_null(cls, value):
        if value is None:
            raise ValueError("Omit null fields")
        return value


class Answer(Record):
    text: Text
    content: Media = Field(default_factory=list)


class Question(Answer):
    # A purely visual or audio clue has no transcript.
    text: Text | Literal[""]
    voice: Text | SkipJsonSchema[None] = Field(default_factory=absent)
    content_needs_review: Literal[True] | SkipJsonSchema[None] = Field(
        default_factory=absent
    )


class PlayerAnswer(Record):
    # An empty string in a wiki transcript can represent a recorded non-answer.
    answer: str
    correct: bool


# Keep the broadcast topic unchanged. Subtopics can be more specific than the suggestions.
TOPICS = json.loads(Path(__file__).with_name("topics.json").read_bytes())
Domain = Literal[*tuple(TOPICS)]


class Subject(Record):
    topic: Domain
    subtopic: Text | SkipJsonSchema[None] = Field(default_factory=absent)


class Classification(Record):
    is_reliable: bool = True
    topics: list[Subject] = Field(default_factory=list, min_length=1)


class Entry(Classification):
    index: int = Field(gt=0)
    air_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    topic: Text
    price: int | SkipJsonSchema[None] = Field(default_factory=absent)
    round: Literal[1, 2, 3, "final"]
    tag: Literal["cat", "auction", "svoya_igra"] | SkipJsonSchema[None] = Field(
        default_factory=absent
    )
    question: Question
    answer: Answer
    comment: Text | SkipJsonSchema[None] = Field(default_factory=absent)
    players_answers: list[PlayerAnswer] = Field(default_factory=list, min_length=1)

    @field_validator("round", mode="before")
    @classmethod
    def strict_round(cls, value):
        if type(value) is not int and value != "final":
            raise ValueError("Expected a round number or final")
        return value

    @field_validator("air_date")
    @classmethod
    def valid_date(cls, value):
        date.fromisoformat(value)
        return value


Episode = TypeAdapter(Annotated[list[Entry], Field(min_length=1)])


def encode(rows):
    return (json.dumps(rows, ensure_ascii=False, indent=4) + "\n").encode()


def media_stem(game, index, ordinal):
    suffix = "" if ordinal == 1 else f"_{ordinal}"
    return f"{game}_{index}{suffix}"


def media_name(game, index, ordinal, filename):
    ext = Path(filename).suffix.lower()
    if not ext or Path(filename).name != filename:
        raise ValueError(f"Invalid filename: {filename!r}")
    return f"{media_stem(game, index, ordinal)}{'.jpg' if ext == '.jpeg' else ext}"


def normalize(rows, game):
    """Convert freshly loaded rows in place. Return source -> destination names."""
    names = {}
    for i, row in enumerate(rows, 1):
        if row.get("index", i) != i:
            raise ValueError(f"Unexpected index at {i}")
        q = row["question"]
        if (
            str(game) == "2264"
            and i == 38
            and isinstance(q, dict)
            and "answer" in q
            and "answer" not in row
            and "players_answers" not in row
        ):
            row["answer"] = q.pop("answer")
            row["players_answers"] = q.pop("players_answers")
        for key in ("question", "answer"):
            if isinstance(row[key], str):
                row[key] = {"text": row[key]}
        q = row["question"]
        legacy = row.pop("content", None)
        if legacy:
            if q.get("content"):
                raise ValueError(f"Conflicting media at {i}")
            q.update(content=legacy, content_needs_review=True)
        ordinal = 0
        for part in (q, row["answer"]):
            files = part.get("content") or []
            if not files:
                part.pop("content", None)
            for j, src in enumerate(files):
                ordinal += 1
                if Path(src).name != src:
                    raise ValueError(f"Invalid filename: {src!r}")
                if src in names:
                    raise ValueError(f"Repeated source: {src}")
                # Keep already assigned numbers even if roles are edited later.
                if src.startswith(f"{game}_{i}.") or src.startswith(f"{game}_{i}_"):
                    dst = src
                else:
                    dst = media_name(game, i, ordinal, src)
                names[src] = dst
                files[j] = dst
        if not row.get("players_answers"):
            row.pop("players_answers", None)
        for obj in (q, row["answer"], row):
            for key in list(obj):
                if obj[key] is None:
                    del obj[key]
        rows[i - 1] = {"index": i, **row}
    if len(set(names.values())) != len(names):
        raise ValueError("Duplicate media destinations")
    Episode.validate_python(rows)
    return names
