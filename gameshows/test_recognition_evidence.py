import pytest

from .captions import consensus, repair_transliteration
from .topics import FPS, confirmed_selection, introduction, match_title


def words(start, text):
    return [dict(start=start + i * 0.4, text=w) for i, w in enumerate(text.split())]


def test_round_marker_by_board_coverage():
    speech = (
        words(5, "замечательные темы для вас")
        + words(31, "Тема: реки горы озёра")
        + words(40, "Вопросы темы горы представлены")
    )
    intro = introduction(speech, 52, ["Реки", "Горы", "Озёра"])
    assert intro[0]["text"] == "реки"


@pytest.mark.parametrize(
    "label,said",
    [
        (" >  пояса", "Пояса"),
        ("2   мы(и", "Мыши"),
        ("Прошу к столуъ", "Прошу к столу"),
        ("K барьеруi", "К барьеру"),
        ("He только 0 поэгах", "Не только о поэтах"),
        ("Купля продажа", "Купля-продажа"),
        ("Моряъ", "Моря"),
    ],
)
def test_selection_confirms_intro(label, said):
    slot = 5 if label.startswith((" ", "2")) else 1
    score, _, heard, part = match_title(
        label, words(1, "темы " + said.lower() + ", и реки"), slot
    )
    events = [
        dict(kind="normal", first=t * FPS, price=p) for t, p in [(20, 300), (40, 600)]
    ]
    speech = words(17, said + " за 300.") + words(37, said + " — 600.")
    assert confirmed_selection(label, part, heard, score, events, speech) == said
    assert (
        confirmed_selection(
            label, part, heard, score, events, words(17, said + " за 900.")
        )
        is None
    )


@pytest.mark.parametrize(
    "label,said",
    [
        ("Я робот", "робот"),
        ("...реки...", "реки"),
        ("Кино 2", "кино"),
        ("Jazz и блюз", "Джаз и блюз"),
    ],
)
def test_do_not_rewrite_distinctive_board_text(label, said):
    events = [dict(kind="normal", first=t * FPS, price=300) for t in [20, 40]]
    speech = words(17, said + " 300") + words(37, said + " 300")
    assert confirmed_selection(label, label, said, 1, events, speech) is None
    if label == "Я робот":
        assert confirmed_selection(label, "робот", said, 1, events, speech) is None


def test_independent_ocr_and_speech_repair_only_romanized_span():
    best = "Лук и стрелы, a bog Pan podaril тринадцать псов"
    other = "Лук и стрелы; a бог Пан подарил тринадцать псов"
    speech = "Лук и стрелы, а Бог Пан подарил 13 псов."
    variants = [dict(text=best, score=0.95)] * 3 + [dict(text=other, score=0.9)]
    assert (
        consensus(variants, speech, reference=other)
        == "Лук и стрелы, а бог Пан подарил тринадцать псов"
    )
    assert repair_transliteration(best, other, "Пан купил") == best
    assert repair_transliteration(best, "Ещё " + other, speech) == best
    assert (
        repair_transliteration(
            "Написал дiсsертацию", "написал диссертацию", "написал диссертацию."
        )
        == "Написал диссертацию"
    )


@pytest.mark.parametrize(
    "text,other",
    [
        ("В San Marino", "В Сан Марино"),
        ("Black and Blue", "Блэк энд Блю"),
        ("Rolling Stones", "Роллинг Стоунз"),
        ("Pan", "Пан"),
        ("XIV век", "четырнадцатый век"),
        ("NASA TV", "НАСА ТВ"),
    ],
)
def test_intentional_latin(text, other):
    assert repair_transliteration(text, other, other) == text
