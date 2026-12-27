from copy import deepcopy

import pytest

from . import classify as c
from .corpus import encode


def test_suggestions_preserve_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "DATA", tmp_path / "dataset")
    monkeypatch.setattr(c, "WORK", tmp_path / "work")
    path = c.DATA / "10/questions.json"
    state = c.WORK / "annotations/10/state.json"
    for p in (path, state):
        p.parent.mkdir(parents=True)
    rows = [
        dict(
            index=i,
            topic="Круглая тема",
            air_date="2026-01-18",
            round="final",
            question=dict(text="Что лежит в музее?"),
            answer=dict(text="Горошина"),
        )
        for i in (1, 2)
    ]
    path.write_bytes(encode(rows))
    draft = deepcopy(rows)
    draft[0].update(
        topics=[dict(topic="История", subtopic="Датские короли")], is_reliable=False
    )
    state.write_bytes(
        encode(dict(revision=7, items=[dict(row=r, checked=False) for r in draft]))
    )
    calls = []

    def generate(work, row):
        calls.append(row["index"])
        return [dict(topic="Литература", subtopic="Сказки")]

    proposals = c.prepare("10", generate)
    assert calls == [2]
    backup = tmp_path / "backup"
    broken = deepcopy(proposals)
    broken[1]["editor"]["answer"] = "Правка"
    with pytest.raises(ValueError):
        c.apply("10", broken, backup)
    assert c.load(path) == rows
    c.apply("10", proposals, backup)
    data = c.load(path)
    assert data[0]["topics"] == draft[0]["topics"]
    assert "is_reliable" not in data[0]
    assert data[1]["topics"] == proposals[1]["topics"]
    assert c.load(backup / "10/questions.json") == rows
    assert c.load(state)["items"][0] == dict(row=draft[0], checked=False)
    c.apply("10", proposals, backup)
    assert c.load(state)["revision"] == 8


def test_classifier_restricts_codes(monkeypatch):
    monkeypatch.setattr(
        c,
        "infer",
        lambda *args: c.Labels(focus="Горошина", labels=["Литература / Сказки"] * 2),
    )
    result = c.predict(
        None,
        dict(
            index=1,
            air_date="2026-01-18",
            round="final",
            topic="Круглая тема",
            question={},
            answer={},
        ),
    )
    assert result == [dict(topic="Литература", subtopic="Сказки")]
    with pytest.raises(ValueError):
        c.Labels(focus="?", labels=["неизвестно"])


def test_pack_and_apply(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(c, "WORK", tmp_path / "work")
    monkeypatch.setattr(c, "DATA", tmp_path / "data")
    path = c.DATA / "42/questions.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(
        encode(
            [
                dict(
                    index=1,
                    air_date="2026-01-18",
                    round="final",
                    topic="Круглая тема",
                    question={"text": "Что попало в музей?"},
                    answer={"text": "Горошина"},
                )
            ]
        )
    )

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["classify", *args, "42"])
        c.main()

    run("--pack")
    pack = c.WORK / "subjects/42-pack"
    assert "Горошина" in (pack / "01.txt").read_text()
    with pytest.raises(ValueError):
        run()
    (pack / "01.json").write_bytes(
        encode([dict(index=1, focus="Сказка", labels=["Литература / Сказки"])])
    )
    run()
    assert "topics" not in c.load(path)[0]
    run("--apply")
    assert c.load(path)[0]["topics"] == [dict(topic="Литература", subtopic="Сказки")]


def test_video_topics_after_dialogue(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "model_path", lambda: tmp_path / "model")
    (tmp_path / "model").touch()
    rows = [
        dict(
            index=i,
            topic="...ай...",
            air_date="2025-01-18",
            round=1,
            question=dict(text=""),
            answer=dict(text="Исходный вариант"),
        )
        for i in (1, 2, 3)
    ]
    rows[1]["topics"] = [dict(topic="Язык")]
    (tmp_path / "draft").mkdir()
    for path in ("draft/questions.json", "combined.json"):
        c.write(tmp_path / path, rows)
    c.write(tmp_path / "schedule.json", {"events": []})
    c.write(
        tmp_path / "suggestions.json",
        dict(
            schedule={"events": []},
            results={"1": dict(answer="Майя", comment="Какао", players_answers=[])},
        ),
    )
    seen = []

    def predict(work, row):
        seen.append(row)
        if row["index"] == 3:
            raise ValueError("Некорректный ответ модели")
        return [dict(topic="Быт и культура", subtopic="Народы")]

    monkeypatch.setattr(c, "predict_video", predict)
    c.classify_video(tmp_path, with_dialogue=True)
    assert [row["index"] for row in seen] == [1, 3]
    assert seen[0]["answer"]["text"] == "Майя" and seen[0]["comment"] == "Какао"
    for path in ("draft/questions.json", "combined.json"):
        first, second, third = c.load(tmp_path / path)
        assert first["topics"] == [dict(topic="Быт и культура", subtopic="Народы")]
        assert first["answer"] == rows[0]["answer"]
        assert second == rows[1] and third == rows[2]


def test_video_subtopic_maps_to_its_domain(monkeypatch):
    def choose(work, prompt, data, schema):
        assert "Объявленная тема" not in data
        return schema(focus="БАМ", primary="Железные дороги", secondary="нет")

    monkeypatch.setattr(c, "infer", choose)
    result = c.predict_video(
        None,
        dict(
            index=3,
            air_date="2025-01-18",
            round=1,
            topic="...ай...",
            question=dict(text="Где БАМ ответвляется от Транссиба?"),
            answer={},
        ),
    )
    assert result == [dict(topic="Техника", subtopic="Железные дороги")]
