import numpy as np
import pytest
from .reading_cues import detect, levels, store, cached
from .draft import produce
from .video import load

EVENT = dict(kind="normal", first=0, last=2, stop=35, round=1, row=0, price=100)
PLAN = dict(rounds=[0], events=[EVENT])


def sample(following="Подскажу", gap=1, click=None):
    # The transcript assigns the entire gap to the last word.
    words = [
        dict(text=text, start=t, end=t + 0.35)
        for text, t in [
            ("В", 0.1),
            ("этом", 0.5),
            ("городе.", 1.1),
            (following, 1.6 + gap),
            ("ответ.", 2.2 + gap),
        ]
    ]
    words[2]["end"] = 1.6 + gap
    pcm = np.zeros(7 * 16000, dtype=np.int16)
    pcm[:25600] = 3000
    pcm[round((1.6 + gap) * 16000) :] = 3000
    if click is not None:
        i = round(click * 16000)
        pcm[i : i + 12] = 12000
    return words, levels(pcm)


def find(words, trace, event=EVENT, screen=False, n=5):
    return detect(event, words, " ".join(w["text"] for w in words[:n]), screen, trace)


def test_pause_hint_and_caption():
    words, trace = sample()
    cue = find(words, trace)
    assert cue["end"] == 1.69 and cue["shortened"] and cue["click"] is None
    assert not find(words, trace, screen=True)
    assert not find(*sample("Назовите", 2))


def test_quiet_click_requires_gap():
    assert not find(*sample(gap=0.35))
    assert not find(*sample(gap=0.35, click=1.35))
    cue = find(*sample(gap=0.35, click=1.78))
    assert cue["end"] == 1.69 and cue["click"] == pytest.approx(1.78, abs=0.005)


@pytest.mark.parametrize("kind", ["auction", "cat", "final"])
def test_special_questions_ignored(kind):
    assert not find(*sample(), event={**EVENT, "kind": kind})


def test_draft_cut_and_manual_priority(tmp_path, monkeypatch):
    words, trace = sample()
    cues = {"1": find(words, trace)}
    store(tmp_path, PLAN, cues)
    assert cached(tmp_path, PLAN) == cues and not cached(tmp_path, {"events": []})
    clips = []

    def clip(source, path, start, end):
        path.write_bytes(b"fixture")
        clips.append(end)

    monkeypatch.setattr("gameshows.draft.clip", clip)
    args = (None, tmp_path, 123, "2026-01-01", PLAN, {"0": ["Тема"]}, words, {})
    produce(*args, cues=cues)
    item = load(tmp_path / "review.json")[0]
    assert item["dialogue"].startswith("Подскажу")
    assert clips == [1.69]
    (tmp_path / "timings.json").write_text('{"1":{"voice":{"start":0,"end":3.9}}}')
    produce(*args, cues=cues)
    assert clips[-1] == 3.9


def test_hint_belongs_to_dialogue():
    from .dialogue import segment

    words, trace = sample()
    cue = find(words, trace)
    window = segment(words, 0, 7, "В этом городе. Подскажу ответ.", (0, cue["end"]))
    assert window["reading"]["text"] == "В этом городе."
    assert window["dialogue"]["start"] == cue["end"]
    assert window["dialogue"]["text"] == "Подскажу ответ."
