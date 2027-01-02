import json

import pytest

from . import dialogue, reading_cues, speaker_track
from .speech import identify


def speech(text, scores):
    return [
        dict(text=t, start=i, end=i + 0.7, host_score=s)
        for i, (t, s) in enumerate(zip(text.split(), scores, strict=True))
    ]


def boundary(monkeypatch, words, count, screen=False):
    monkeypatch.setattr(
        reading_cues,
        "pause",
        lambda trace, w, t, stop: dict(end=w["end"], pause=0.6, click=None),
    )
    return reading_cues.speaker_boundary(words, 0, count, screen, None, 20)


def test_shortening_protects_caption_and_guest(monkeypatch):
    words = speech("Это царица амазонок Ипполита Верно", [0.5, 0.5, 0.55, 0.06, 0.56])
    cue = boundary(monkeypatch, words, 4)
    assert cue["shortened"] and cue["speaker"] and cue["last"] == 2
    assert not boundary(monkeypatch, words, 4, screen=True)
    words[-1]["host_score"] = 0.12
    assert boundary(monkeypatch, words, 4, screen=True)["shortened"]
    for w in words:
        w["host_score"] = 0.1
    assert not boundary(monkeypatch, words, 4)


def test_extend_reading(monkeypatch):
    words = speech("а в российский — 13 мая Гай Ричи", [0.6] * 6 + [0.1, 0.1])
    cue = boundary(monkeypatch, words, 3)
    assert cue["extended"] and not cue["shortened"] and cue["last"] == 5
    window = dialogue.segment(words, 0, 8, "а в российский", (0, cue["end"]))
    assert window["reading"]["text"].endswith("13 мая")
    assert window["dialogue"]["text"] == "Гай Ричи"


@pytest.mark.parametrize(
    "text,score",
    [
        ("Это было лекарство. Голос? Да", 0.37),
        ("Это было лекарство Совершенно верно Города", 0.55),
    ],
)
def test_no_extension_into_reply_or_verdict(monkeypatch, text, score):
    words = speech(text, [0.6] * 3 + [score] * (len(text.split()) - 4) + [0.18])
    cue = boundary(monkeypatch, words, 3)
    assert not cue or not cue["extended"]


def test_turns_and_repeated_answer(monkeypatch, tmp_path):
    words = speech("Назовите город Ани Ани Верно", [0.6, 0.6, 0.1, 0.6, 0.5])
    window = dialogue.segment(words, 0, 5, "Назовите город", (0, 1.9))
    case = dict(
        day="2026-01-01",
        topic="Города",
        question="Назовите город",
        kind="normal",
        window=window,
    )

    def infer(work, prompt, data, schema, refresh):
        assert data["speech"] == "Назовите город Ани Ани Верно"
        assert (
            data["dialogue_after_question"] == "другой голос: Ани\nведущий: Ани Верно"
        )
        return schema(
            answer="Ани", attempts=[dict(text="Ани", correct=True)], comment=""
        )

    monkeypatch.setattr(dialogue, "infer", infer)
    result = dialogue.analyse(tmp_path, case, words)
    evidence = {e["role"]: e for e in result["evidence"]}
    assert evidence["попытка"]["speaker"] == "другой голос"
    assert evidence["ответ"]["speaker"] == "ведущий"
    assert evidence["ответ"]["start"] == 3


def test_mismatch_is_only_a_warning():
    words = speech("Ани Верно Древний город", [0.6, 0.1, 0.1, 0.2])

    def result():
        return dict(
            doubts=[],
            evidence=[
                dict(role=r, start=i, stop=i + 1, quote=words[i]["text"])
                for i, r in enumerate(["попытка", "оценка", "пояснение"])
            ],
        )

    normal = result()
    speaker_track.annotate(normal, words)
    speaker_track.annotate(normal, words)
    assert len(normal["doubts"]) == len(normal["evidence"]) == 3
    final = result()
    speaker_track.annotate(final, words, final=True)
    assert not final["doubts"]
    assert not speaker_track.turns([dict(text="Ани", start=0, end=1)], 0, 1)


def test_cache_requires_same_recording_schedule_and_word_times(tmp_path, monkeypatch):
    work = tmp_path / "video" / "1"
    work.mkdir(parents=True)
    source = tmp_path / "source"
    source.write_bytes(b"video")
    (work / "job.json").write_text(json.dumps(identify(source)))
    words = [dict(text="Ани", start=1, end=2)]
    plan = dict(events=[dict(kind="normal", last=0, stop=60)])
    assert not speaker_track.attach(work, plan, words, build=True)
    (tmp_path / "speaker").mkdir()
    (tmp_path / "speaker" / "cam.onnx").touch()
    monkeypatch.setattr(
        speaker_track.subprocess, "check_output", lambda *a, **kw: b"[0.55]"
    )
    assert speaker_track.attach(work, plan, words, build=True)
    assert speaker_track.attach(work, plan, words) and words[0]["host_score"] == 0.55
    words[0]["start"] = 0
    assert not speaker_track.attach(work, plan, words) and "host_score" not in words[0]
    words[0]["start"] = 1
    assert not speaker_track.attach(work, dict(events=[]), words)
    source.write_bytes(b"new video")
    assert not speaker_track.attach(work, plan, words, build=True)
