"""Offline regression tests. The private dataset is optional in a clean checkout."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from .corpus import Episode, encode, normalize
from .dataset import DATA, JSON, inspect_rows, inventory, main, migrate, rollback


def entry(**fields):
    return (
        dict(
            index=1,
            air_date="2026-03-14",
            topic="Часы",
            round=1,
            price=100,
            question={"text": "Вопрос"},
            answer={"text": "Ответ"},
        )
        | fields
    )


def snapshot(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_schema_in_sync():
    assert Episode.json_schema() == json.loads(
        Path(__file__).with_name("questions.schema.json").read_bytes()
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"question": {"text": "  "}},
        {"answer": {"text": ""}},
        {"index": 0},
        {"tag": None},
        {"price": None},
        {"round": True},
        {"air_date": "2026-02-30"},
        {"players_answers": []},
        {"players_answers": [{"answer": "Да", "correct": 0}]},
        {"question": {"text": "?", "content": []}},
    ],
)
def test_invalid_rows(fields):
    with pytest.raises(ValidationError):
        Episode.validate_python([entry(**fields)])


def test_migration_and_rollback(tmp_path):
    folder = tmp_path / "2264"
    folder.mkdir()
    backup = tmp_path / "backup" / folder.name
    rows = [
        entry(
            question="Вопрос",
            answer="Ответ",
            tag=None,
            content=["a.JPEG", "b.mp3", "c.PNG", "d.JPG"],
            players_answers=[{"answer": "Нет", "correct": False}],
        ),
        entry(index=2, round="final", price=None, players_answers=[], content=[]),
    ]
    for i, row in enumerate(rows):
        row.pop("index")
        for name in row["content"]:
            (folder / name).write_bytes(name.encode())
    (folder / JSON).write_text(json.dumps(rows))
    original = snapshot(folder)
    assert migrate(folder, backup, False)[0]
    assert snapshot(folder) == original and not backup.exists()
    assert migrate(folder, backup, True)[0]
    first, second = json.loads((folder / JSON).read_bytes())
    assert first["question"] == dict(
        text="Вопрос",
        content_needs_review=True,
        content=["2264_1.jpg", "2264_1_2.mp3", "2264_1_3.png", "2264_1_4.jpg"],
    )
    assert first["players_answers"][0]["correct"] is False and "tag" not in first
    assert (
        second["index"] == 2
        and "price" not in second
        and "players_answers" not in second
    )
    assert (folder / "2264_1.jpg").read_bytes() == b"a.JPEG"
    current = snapshot(folder)
    assert not migrate(folder, backup, True)[0]
    assert current == snapshot(folder)
    rollback(folder, backup)
    assert original == snapshot(folder)


def test_media_roles_and_voice():
    rows = [
        entry(
            question=dict(text="?", content=["a.jpg"], voice="7_1_voice.mp3"),
            answer=dict(text="!", content=["b.png"]),
        )
    ]
    assert normalize(rows, "7") == {"a.jpg": "7_1.jpg", "b.png": "7_1_2.png"}
    q, a = rows[0]["question"], rows[0]["answer"]
    assert "content_needs_review" not in q
    q["content"], a["content"] = a["content"], q["content"]
    files = {"7_1.jpg", "7_1_2.png", "7_1_voice.mp3"}
    assert not inspect_rows("7", rows, files)
    q["voice"] = "7_2_voice.mp3"
    a["content"] = q["content"]
    codes = {x["issue"] for x in inspect_rows("7", rows, files)}
    assert {
        "missing_media",
        "unreferenced",
        "voice_name",
        "repeated_media",
        "media_name",
    } <= codes


def test_round_scoping_and_review():
    rows = [entry(index=i, price=100 * i) for i in range(1, 6)]
    rows.extend(
        [
            entry(index=6, round=2),
            entry(index=7, tag="cat"),
            entry(index=8, round="final"),
        ]
    )
    codes = lambda: {x["issue"] for x in inspect_rows("8", rows, set())}
    assert codes() == {"repeated_text"}
    rows.append(entry(index=9))
    assert codes() == {"repeated_text", "too_many", "duplicate_price"}


def test_collision_is_local(tmp_path):
    root = tmp_path / "data"
    for game in ("1", "2"):
        folder = root / game
        folder.mkdir(parents=True)
        (folder / JSON).write_bytes(encode([entry(content=["a.png"])]))
        (folder / "a.png").write_bytes(b"src")
    (root / "1" / "1_1.png").write_bytes(b"dst")
    before = snapshot(root / "1")
    options = ["--root", str(root), "--work", str(tmp_path / "work")]
    assert main(["migrate", "--apply", *options]) == 1
    assert snapshot(root / "1") == before and (root / "2" / "2_1.png").exists()
    assert main(["validate", "--game", "2", *options]) == 0
    assert main(["rollback", "--game", "2", *options]) == 0
    assert (root / "2" / "a.png").exists()


def test_interruption_between_renames(tmp_path):
    folder = tmp_path / "1"
    backup = tmp_path / "backup" / "1"
    folder.mkdir()
    (folder / JSON).write_bytes(encode([entry(tag=None)]))
    before = snapshot(folder)
    migrate(folder, backup, True)
    folder.rename(backup / "stage")
    rollback(folder, backup)
    assert snapshot(folder) == before


# Freeze only the pre-existing review cases. Fresh violations always fail.
known = set(Path(__file__).with_name("known_issues.jsonl").read_text().splitlines())


@pytest.mark.parametrize(
    "path", sorted(DATA.glob("*/questions.json")), ids=lambda p: p.parent.name
)
def test_episode(path):
    rows = json.loads(path.read_bytes())
    issues = inspect_rows(path.parent.name, rows, inventory(path.parent))
    failures = [
        i
        for i in issues
        if i["status"] == "error" or i["issue"] in {"too_many", "duplicate_price"}
    ]
    unexpected = [i for i in failures if json.dumps(i, ensure_ascii=False) not in known]
    assert not unexpected
    if failures:
        pytest.xfail(f"Existing dataset issues: {failures}")


def test_legacy_topic_and_reliability():
    row = Episode.validate_python([entry()])[0]
    assert row.is_reliable and row.topics == [] and row.topic == "Часы"
    for update in [
        dict(is_reliable=1),
        dict(is_reliable=None),
        dict(topics=[]),
        dict(topics=[{"topic": "Круглая тема"}]),
        dict(topics=[{"topic": "Спорт", "subtopic": " "}]),
    ]:
        with pytest.raises(ValidationError):
            Episode.validate_python([entry(**update)])


def test_blank_clues_are_not_repeated_text():
    rows = [
        entry(question={"text": "", "content": ["42_1.jpg"]}),
        entry(index=2, price=200, question={"text": "", "voice": "42_2_voice.mp3"}),
    ]
    assert not inspect_rows("42", rows, {"42_1.jpg", "42_2_voice.mp3"})
    assert inspect_rows("42", [entry(question={"text": ""})], set())[0]["status"] == "review"
