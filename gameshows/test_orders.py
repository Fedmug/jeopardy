from copy import deepcopy

import numpy as np
import pytest

from . import dialogue, voices
from .orders import boundary, clean_rows, strip_order


@pytest.mark.parametrize(
    "text,title,rnd,price",
    [
        ("Пояснение. «Что на шее?» пятьсот.", "Что на шее?", 1, 500),
        ("Пояснение. Давайте два монарха за 400", "2 монарха", 1, 400),
        ("Пояснение. Ай за 200.", "...ай...", 1, 200),
        ("Пояснение. Вей ветерок тысяча двести", "Вей, ветерок", 3, 1200),
        ("Пояснение. Луна за 1 500, пожалуйста!", "Луна", 3, 1500),
    ],
)
def test_selection_suffix(text, title, rnd, price):
    assert strip_order(text, [title], rnd, price) == "Пояснение."


@pytest.mark.parametrize(
    "text",
    [
        "Луна за 200 лет",
        "Луна за 300",
        "Луна за 1900",
        "Другая тема за 200",
        "Луна за 200 рублей",
    ],
)
def test_not_a_selection(text):
    assert strip_order(text, ["Луна"], 1, 200) == text


def test_cut_applies_to_both_model_and_grounding(monkeypatch, tmp_path):
    words = [
        dict(text=t, start=i, end=i + 0.7)
        for i, t in enumerate(
            "Назовите город. Омск. Верно! Город на Иртыше. Реки за 200".split()
        )
    ]
    events = [
        dict(first=0, stop=43, round=1),
        dict(row=0, kind="normal", price=200, round=1),
    ]
    labels = {1: ["Реки"]}
    cut = boundary(words, events, 1, labels)
    assert cut == 7
    w = dialogue.segment(words, 0, 8.6, "Назовите город", cut=cut)
    assert w["selection"]["text"] == "Реки за"
    assert w["dialogue"]["text"] == "Омск. Верно! Город на Иртыше."

    def predict(work, prompt, data, schema, refresh):
        assert (
            "Реки" not in data["speech"]
            and "Реки" not in data["dialogue_after_question"]
        )
        return schema(answer="Реки", attempts=[], comment="Город на Иртыше.")

    monkeypatch.setattr(dialogue, "infer", predict)
    result = dialogue.analyse(
        tmp_path,
        dict(
            kind="normal",
            topic="Города",
            day="2026-01-24",
            question="Назовите город",
            window=w,
        ),
        words,
    )
    assert result["answer"] != "Реки"
    assert result["comment"] == "Город на Иртыше"
    events[1]["round"] = 2
    assert boundary(words, events, 1, labels) is None


def test_edit_preview_does_not_cross_rounds():
    row = dict(
        round=1,
        question=dict(text="Текст. Луна 200"),
        answer=dict(text="Марс. Луна 200"),
        comment="Луна 200",
        players_answers=[dict(answer="Марс. Луна 200", correct=True)],
    )
    next_row = dict(round=2, topic="Луна", price=200)
    assert clean_rows([deepcopy(row), next_row])[0] == row
    next_row["round"] = 1
    r = clean_rows([row, next_row])[0]
    assert r["question"]["text"] == "Текст." and r["answer"]["text"] == "Марс."
    assert r["players_answers"][0]["answer"] == "Марс." and r["comment"] == ""


def test_voice_is_only_a_warning():
    assert voices.calibrate([], []) is None
    result = dict(
        comment="Сохранить пояснение",
        doubts=[],
        evidence=[dict(role="пояснение", start=0, stop=1)],
    )
    frames = np.ones((50, 16))
    voices.check_comment(frames, (np.ones(30), 2), result)
    assert result["comment"] == "Сохранить пояснение"
    assert result["doubts"] and result["evidence"][0]["speaker_uncertain"]
