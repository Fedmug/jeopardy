from . import proofread as pr
from .lexicon import build


def row(question, answer, day="2020-01-01", index=1):
    return dict(
        index=index,
        question=dict(text=question),
        answer=dict(text=answer),
        topic="Тема",
        air_date=day,
    )


def archive(tmp_path):
    data = tmp_path / "dataset"
    for game, rows in {
        1: [
            row("Собор города Ани", "Армения"),
            row("Город Карс", "Турция"),
            row("Королева", "Анна Болейн"),
        ],
        2: [row("Город Карц", "Армения", "2024-01-01")],
        3: [row("Башня", "Анна Балейн", "2025-01-01")],
    }.items():
        folder = data / str(game)
        folder.mkdir(parents=True)
        pr.write(folder / "questions.json", rows)
    path = tmp_path / "terms.sqlite"
    build(data, path)
    return path


def test_archive_cutoff_context_and_spans(tmp_path):
    db = pr.Archive(archive(tmp_path), "2024-01-01", 2)
    data = pr.context(
        row("На территории города они и в музее города Карца", "Древняя Армения"), {}
    )
    edits = list(db.candidates(data))
    assert (
        pr.preview(data, edits, "question")
        == "На территории города Ани и в музее города Карса"
    )
    assert not list(
        db.candidates(
            dict(data, question="Из города они уехали", answer="Другой ответ")
        )
    )
    assert not list(db.candidates(dict(data, question="Из города, они уехали")))
    assert not list(db.candidates(dict(data, question="Анна болейн")))
    assert pr.differences("Ёж, мышь!", "еж мышь")["distance"] == 0


def test_whisper_support_requires_exact_unambiguous_word():
    edit = dict(before="они", after="Ани")
    assert pr.whisper_support("около города Ани.", edit) is True
    assert pr.whisper_support("Они были в Италии", edit) is False
    assert pr.whisper_support("В Ани они приехали", edit) is None
    assert pr.whisper_support("Анисимов", edit) is None


def test_masked_comparison_hides_repeated_name_and_swaps_options():
    from .proofread_benchmark import trial

    class Server:
        def complete(self, prompt, schema):
            assert prompt.count("Балейн") == 1
            assert prompt.count("Болейн") == 1
            return '{"choice":"B"}' if '"B": "Болейн"' in prompt else '{"choice":"A"}'

    edit = dict(field="answer", before="Балейн", after="Болейн", start=5, stop=11)
    source = dict(answer="Анна Балейн", dialogue="Балейн, верно")
    assert trial(Server(), source, edit, False, masked=True)
    assert not trial(Server(), source, edit, True, masked=True)
    assert source["answer"] == "Анна Балейн"


def test_review_keeps_disagreement_and_flags_inserted_question(tmp_path, monkeypatch):
    path = archive(tmp_path)
    root = tmp_path / "2"
    auto = root / "automatic"
    auto.mkdir(parents=True)
    question = "Она написала письмо из лондонского Тауэра"
    pr.write(auto / "questions.json", [row(question, "Анна Балейн", "2024-01-01")])
    pr.write(auto / "evidence.json", [dict(dialogue="Да", hints=["Секрет"])])
    export = root / "exports/7"
    (export / "edited").mkdir(parents=True)
    pr.write(
        export / "edited/questions.json",
        [
            row("Совсем другой текст про железную дорогу", "Секрет"),
            row(question, "Анна Болейн", index=2),
        ],
    )
    pr.write(
        export / "pairs.json",
        [dict(automatic=1, edited=1), dict(automatic=None, edited=2)],
    )

    def verdict(out, prompt, data, schema):
        assert "Секрет" not in str(data)
        assert data["after"] == "Болейн"
        return schema(accept=False)

    monkeypatch.setattr(pr, "infer", verdict)
    report = pr.review(root, tmp_path / "out", 7, suggest=True, lexicon=path)
    case = report["cases"][0]
    assert case["suggestions"][0]["model_agrees"] is False
    assert case["possible_pair"] == 2 and case["edited"] == 1
    assert "delta" not in case["diff"]["answer"]
    assert report["totals"]["unpaired_edited"] == 1
    assert pr.load(auto / "questions.json")[0]["answer"]["text"] == "Анна Балейн"
