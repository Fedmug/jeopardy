import pytest

from . import dual


def part(text):
    return dict(text=text, offsets={"from": 1000, "to": 6800})


def test_comparison_keeps_word_time_and_fallback_segment():
    row = dict(
        question=dict(text="В городе они в 1998 году"), answer=dict(text="Анна Балейн")
    )
    event = dict(
        start=10, stop=20, reading="В городе они в 1998 году", dialogue="Анна Балейн"
    )
    speech = [
        dict(text=token, start=11 + i / 2, end=11.4 + i / 2)
        for i, token in enumerate("В городе они в 1998 году Анна Балейн".split())
    ]
    sections = [part("В городе Ани в 1999 году. Анна Болейн.")]
    result = dual.compare(row, event, sections, speech)
    assert [(e["field"], e["after"]) for e in result["edits"]] == [
        ("question", "Ани"),
        ("question", "1999"),
        ("answer", "Болейн"),
    ]
    assert result["edits"][0]["start"] == 10.6 and result["edits"][0]["stop"] == 13.8
    fallback = dual.compare(row, event, sections, [])
    assert fallback["edits"][0]["start"] == 10 and fallback["edits"][0]["stop"] == 18.2
    assert not dual.compare(
        row, event, [part("В городе они в 1998 году Анна Балейн, Болейн")], speech
    )["edits"]


def test_resume_and_invalidation(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.touch()
    engine = (tmp_path / "cli", tmp_path / "weights")
    for path in engine:
        path.touch()
    work = tmp_path / "42"
    spans = [(n, n + 1) for n in range(9)]
    calls = []

    def recognize(source, intervals, tools):
        calls.append(intervals)
        if len(calls) == 2:
            raise OSError("gpu")
        return [[part("текст")] for _ in intervals]

    monkeypatch.setattr(dual, "batch", recognize)
    folder = dual.cache(work, src, spans, engine)
    with pytest.raises(OSError):
        dual.transcribe(work, src, spans, engine, lambda *_: None)
    assert not (folder / "done.json").exists()
    dual.transcribe(work, src, spans, engine, lambda *_: None)
    assert (folder / "done.json").exists() and calls == [
        spans[:8],
        spans[8:],
        spans[8:],
    ]
    assert folder != dual.cache(work, src, spans[:-1], engine)
    src.write_bytes(b"new")
    assert folder != dual.cache(work, src, spans, engine)
