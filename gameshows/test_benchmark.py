import pytest
from .manual import convert
from .captions import consensus
from .benchmark import metrics, predict
from .lexicon import Lexicon, build
from .corpus import Episode, encode
from AI.text_review import evaluate, run


def test_legacy_player_order():
    old = [
        dict(
            year=2022,
            question="Кто?",
            topic="Тест",
            round=1,
            price=300,
            answer="«киевская Русь»",
            content="image",
            players_answers={"нет": False, "Киевская Русь": True},
        )
    ]
    rows = convert(old, "2022-01-22")
    Episode.validate_python(rows)
    assert rows[0]["answer"] == {"text": "«Киевская Русь»"}
    assert [v["answer"] for v in rows[0]["players_answers"]] == ["Нет", "Киевская Русь"]
    assert old[0]["answer"] == "«киевская Русь»"


def test_consensus():
    samples = [
        dict(text=x, score=0.95)
        for x in ["Юрий Гагарнн", "Юрий Гагарин", "Юрий Гагарин"]
    ]
    assert consensus(samples, "Юрий Гагарин") == "Юрий Гагарин"
    assert consensus([]) == ""


@pytest.mark.parametrize("legacy", [True, False])
def test_dictionary_dates(tmp_path, legacy):
    for i, year in [(1, 2020), (1928, 2022), (2264, 2026), (3000, 2027)]:
        folder = tmp_path / str(i)
        folder.mkdir()
        (folder / "questions.json").write_bytes(
            encode(
                [
                    dict(
                        question=(
                            "Первый космонавт Земли"
                            if legacy
                            else dict(text="Первый космонавт Земли")
                        ),
                        answer="Гагарин" if legacy else dict(text="Гагарин"),
                        topic="Космос",
                        air_date=f"{year}-01-01",
                    ),
                    dict(
                        question=dict(content=["image.jpg"]),
                        answer={},
                        topic="Год на картине",
                        air_date=f"{year}-01-01",
                    ),
                ]
            )
        )
    path = tmp_path / "index.sqlite"
    build(tmp_path, path)
    db = Lexicon(path, "2026-12-01")
    assert [(r["game"], r["answer"]) for r in db.similar("Первый космонавт")] == [
        (1, "Гагарин")
    ]
    assert db.similar("Первый космонавт Земли") == []
    db.db.close()


def example():
    data = "Название столицы Франции такое. Лион? Нет. Париж. Верно!"
    words = [dict(text=s, start=i, end=i + 0.6) for i, s in enumerate(data.split())]
    e = dict(first=0, last=1, stop=50, caption=[1, 5], row=None, round=1, kind="normal")
    case = predict(
        dict(events=[e]),
        "2022-01-22",
        {},
        {
            str(k): dict(text="Название столицы Франции такое", score=0.98)
            for k in [2, 3, 4]
        },
        dict(giga=words),
    )[0]
    case.update(hints=["Париж"], similar=[])
    return case


def test_separate_prompts_and_evidence(tmp_path):
    case = example()
    (tmp_path / "predictions.json").write_bytes(encode([case]))
    run(tmp_path, [1])
    assert (tmp_path / "text-review/1-local.json").exists()

    def call(prompt, data, schema):
        if "dialogues" not in data:
            assert "Париж" not in str(data)
            return schema(candidates=["Париж"])
        return schema(
            question=None,
            answer="Париж",
            quote="Париж. Верно!",
            players_answers=[
                dict(answer="Лион", correct=False, quote="Лион? Нет."),
                dict(answer="Париж", correct=True, quote="Париж. Верно!"),
            ],
            doubts=[],
        )

    result = evaluate(case, call)
    assert result["review_required"]
    assert not result["suggestion"]["players_answers"][0]["correct"]
    for v in case["models"].values():
        v["dialogue"] = "Лион? Нет."
    with pytest.raises(ValueError, match="evidence"):
        evaluate(case, call)


def test_metrics_uses_all_rows():
    case = example()
    ref = dict(
        index=1,
        air_date="2022-01-22",
        round=1,
        answer={"text": "Париж"},
        question={"text": "Название столицы Франции такое"},
    )
    case["models"]["combined"]["row"]["answer"] = {}
    scores = metrics([case], [ref])["combined"]
    assert scores["answers_exact"] == scores["answers_present"] == 0
    assert scores["questions_exact"] == 1
    with pytest.raises(ValueError):
        metrics([case], [])


def test_second_recognizer_keeps_accepted_answer():
    e = dict(first=0, last=1, stop=50, caption=[1, 5], row=None, round=1, kind="normal")

    def speech(tail):
        return [
            dict(text=s, start=i, end=i + 0.6)
            for i, s in enumerate(("Название столицы Франции такое. " + tail).split())
        ]

    def result(tail):
        return predict(
            dict(events=[e]),
            "2022-01-22",
            {},
            {
                str(k): dict(text="Название столицы Франции такое", score=0.98)
                for k in [2, 3, 4]
            },
            dict(giga=speech(tail), whisper=speech("Париж. Верно!")),
        )[0]["models"]["combined"]["row"]

    assert result("")["answer"] == {"text": "Париж"}
    assert result("Лион? Нет.")["answer"] == {}


def test_semantic_variants_do_not_use_fuzzy_name_matching():
    from .benchmark import answer_status

    for target, actual in [
        ("Ракета", "В виде космической ракеты"),
        ("Александр I", "Александр Первы"),
    ]:
        assert answer_status({"answer": {"text": target}}, actual) == "По смыслу"
    ref = {"answer": {"text": "Дедал и Икар"}}
    assert answer_status(ref, "Боже Дедал и Кар") == "Расхождение"
    assert answer_status(ref, "Дедал и Икар") == "Точно"
    assert answer_status(ref, "") == "Нет ответа"


def test_wrong_attempts_and_time():
    from .benchmark import wrong_attempts, event_label, timecode

    case = example()
    block = wrong_attempts(case, {})
    assert "Лион" in block and "Париж" not in block and "<details" in block
    assert timecode(61.25) == "01:01.2"
    line = event_label(
        "2264", dict(index=5, round=1, tag="cat"), dict(first=305, stop=332), None
    )
    assert "500" in line and "01:01.0–01:06.4" in line
