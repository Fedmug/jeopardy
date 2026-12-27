from . import dialogue as d
from .dialogue_benchmark import score


def words(text):
    return [dict(text=t, start=i, end=i + 0.8) for i, t in enumerate(text.split())]


def test_auction_answer_in_reading():
    speech = words(
        "Ва-банк. Это островное государство. Пусть будет Гаити. Вот правильный ответ: в тагальском языке нет буквы Ф. Это Филиппины. 1500."
    )
    window = d.segment(speech, 0, len(speech), d.spoken(speech[:-1]))
    assert window["dialogue"]["text"].startswith("Пусть будет")
    assert window["reading"]["text"].endswith("государство.")
    result = d.ground(
        d.Result(
            answer="Филиппины",
            attempts=[dict(text="Гаити", correct=False)],
            comment="В тагальском языке нет буквы Ф",
        ),
        speech,
        window,
    )
    assert result["players_answers"] == [dict(answer="Гаити", correct=False)]
    assert result["comment"].startswith("В тагальском")
    assert result["answer"] == "Филиппины"
    assert result["evidence"][0]["start"] == 6


def test_empty_and_unaligned_segments():
    for speech in ([], words("Он ответил. Верно!")):
        window = d.segment(speech, 0, 9, "")
        assert not window["aligned"]
        assert window["dialogue"]["text"] == d.spoken(speech)
        assert window["full"] == window["dialogue"]["text"]


def test_solver_is_not_evidence(tmp_path, monkeypatch):
    speech = words("Город на Неве. Москва? Пауза. Далее Париж")
    case = dict(
        question="Город на Неве",
        topic="Города",
        day="2026-01-01",
        kind="normal",
        window=d.segment(speech, 0, 5, "Город на Неве"),
    )

    def fake(work, prompt, data, schema, refresh):
        if schema == d.Guesses:
            assert "speech" not in data
            return schema(candidates=["Петербург"])
        assert data["hypotheses"] == ["Петербург"]
        return schema(
            answer="Петербург",
            attempts=[dict(text="Москва", correct=None)],
            comment="Париж",
        )

    monkeypatch.setattr(d, "infer", fake)
    result = d.analyse(tmp_path, case, speech, "C")
    assert (
        not result["players_answers"] and not result["answer"] and not result["comment"]
    )
    assert result["doubts"]


def test_final_repeat_and_verdict_order():
    speech = words("Фамилия? Боткин. Правильно! Боткин. Верно!")
    attempt = dict(text="Боткин", correct=True)
    result = d.ground(
        d.Result(answer="Боткин", attempts=[attempt, attempt], comment=""),
        speech,
        d.segment(speech, 0, 5, "Фамилия?"),
        final=True,
    )
    assert [e["start"] for e in result["evidence"] if e["role"] == "попытка"] == [1, 3]
    counts = score(
        dict(answer=dict(text="Боткин"), players_answers=result["players_answers"]),
        result,
    )
    assert counts["correct"] == 2 and counts["matched"] == 2


def test_contradiction():
    speech = words("Гаити? Нет.")
    result = d.ground(
        d.Result(
            answer="Гаити", attempts=[dict(text="Гаити", correct=False)], comment=""
        ),
        speech,
        d.segment(speech, 0, 2, ""),
    )
    assert not result["answer"] and result["doubts"]


def test_explicit_verdict_and_next_topic():
    speech = words(
        "Назовите автора. Может быть Сергей Есенин? Верно Иван его звали Исаак за 200"
    )
    result = d.ground(
        d.Result(
            answer="Иван Тютчев",
            attempts=[
                dict(text="Сергей Есенин", correct=False),
                dict(text="Иван его звали Исаак", correct=True),
            ],
            comment="Не произнесённый факт",
        ),
        speech,
        d.segment(speech, 0, 15, "Назовите автора"),
    )
    assert result["answer"] == "Сергей Есенин"
    assert result["players_answers"] == [dict(answer="Сергей Есенин", correct=True)]
    assert not result["comment"]


def test_host_explanation_after_rejected_attempt():
    speech = words(
        "МФТИ, Физтех? Нет, Физтех получил вторым, а третий — Университет Дружбы Народов. Моя Москва 400."
    )
    result = d.ground(
        d.Result(
            answer="Университет Дружбы Народов",
            attempts=[
                dict(text="МФТИ", correct=False),
                dict(text="Физтех", correct=False),
                dict(text="Университет Дружбы Народов", correct=True),
            ],
            comment="Моя Москва 400.",
        ),
        speech,
        d.segment(speech, 0, 25, ""),
    )
    assert result["players_answers"] == [dict(answer="МФТИ, Физтех", correct=False)]
    assert result["answer"] == "Университет Дружбы Народов"
    assert not result["comment"]


def test_no_player_and_answer_given_by_host():
    speech = words("Нет ответа — это Исаак Зингер, и речь идёт о швейной машинке.")
    result = d.ground(
        d.Result(
            answer="швейной машинке",
            attempts=[dict(text="Нет ответа", correct=False)],
            comment="",
        ),
        speech,
        d.segment(speech, 0, 14, ""),
    )
    assert result["answer"] == "Исаак Зингер"
    assert not result["players_answers"]
    assert result["evidence"][-1]["role"] == "ответ ведущего"


def test_full_window_when_reading_contains_verdict():
    speech = words("Назовите город. Казань! Браво. Спорт за 500.")
    window = d.segment(speech, 0, 10, "Назовите город. Казань! Браво.")
    assert window["reading"]["text"] == "Назовите город."
    assert "Казань" in window["dialogue"]["text"]


def test_announcements_do_not_include_host_verdict():
    attempts = d.final_attempts(
        "Сначала ответ Сергея Петровича Ливси? Нет, это неверный ответ. Ответ Ивана Гулливер мимо. Анна, ваш ответ доктор Боткин. Браво!"
    )
    assert [(a.text, a.correct) for a in attempts] == [
        ("Ливси", False),
        ("Гулливер", False),
        ("доктор Боткин", True),
    ]


def test_reveal_does_not_confirm_attempt():
    speech = words("Трость. Давайте посмотрим. Он держит куклу.")
    result = d.ground(
        d.Result(answer="Трость", attempts=[], comment=""),
        speech,
        d.segment(speech, 0, 10, ""),
    )
    assert not result["answer"] and result["doubts"]


def test_corrected_by_host():
    speech = words("Пусть из губок перемудрили из рыб. При помощи пресса.")
    result = d.ground(
        d.Result(answer="Из губок", attempts=[], comment=""),
        speech,
        d.segment(speech, 0, 12, ""),
    )
    assert result["answer"] == "Из рыб"
    assert result["players_answers"] == [dict(answer="Из губок", correct=False)]


def test_correct_attempt_before_next_choice():
    speech = words("Соль. Точно, вставай на лыжи за 200.")
    result = d.ground(
        d.Result(answer="", attempts=[dict(text="Соль", correct=True)], comment=""),
        speech,
        d.segment(speech, 0, 10, ""),
    )
    assert result["answer"] == "Соль"
    assert result["players_answers"] == [dict(answer="Соль", correct=True)]
    assert not d.unique_winner([dict(answer="—", correct=True)])
    assert not d.unique_winner(
        [dict(answer="А", correct=True), dict(answer="Б", correct=True)]
    )


def test_sole_winner_when_model_omitted_answer():
    speech = words("Кефаль. Шаланды, полные кефали, да, дальше за 600.")
    result = d.ground(
        d.Result(answer="", attempts=[dict(text="Кефаль", correct=True)], comment=""),
        speech,
        d.segment(speech, 0, 12, ""),
    )
    assert result["answer"] == "Кефаль"
