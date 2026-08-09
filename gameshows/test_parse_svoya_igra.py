"""
Tests for parse_svoya_igra.py.

Two kinds of tests:

* Parsing unit tests that feed small synthetic HTML snippets through
  `parse_svoya_igra` and check the resulting entries -- in particular the
  "Вопросы от…" special-topic handling (announcer sentence -> real topic
  name, and the duplicate-figure bogus-entry bug).
* Data-quality tests that load every already-generated
  `dataset_ru/*/questions.json` file and check basic structural invariants:
  no duplicate (topic, price) pairs, and no more than 5 questions per topic
  (the final round is excluded since it has a single, price-less question).
"""

import glob
import json
import os
from collections import Counter

import pytest

from parse_svoya_igra import parse_svoya_igra

DATASET_RU_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "dataset_ru")


def _parse(html_body, air_date="2000-01-01", index="_test", tmp_path=None):
    html = f"""
    <html><body>
    <h2>Ход игры</h2>
    {html_body}
    <h2>Итог игры</h2>
    </body></html>
    """
    cwd = os.getcwd()
    try:
        if tmp_path is not None:
            os.chdir(tmp_path)
        return parse_svoya_igra(html, air_date, index, download_content=False)
    finally:
        os.chdir(cwd)


# --------------------------------------------------------------------------
# "Вопросы от…" parsing
# --------------------------------------------------------------------------


def test_announcer_sentence_in_same_block_is_stripped(tmp_path):
    html_body = """
    <h3>Второй раунд</h3>
    <h4>Вопросы от… (600)</h4>
    <figure typeof="mw:File/Thumb">
      <a href="/wiki/%D0%A4%D0%B0%D0%B9%D0%BB:RU-SI-2017-09-02-18.jpg" class="mw-file-description">
        <img src="/w/images/thumb/2/26/RU-SI-2017-09-02-18.jpg/200px-RU-SI-2017-09-02-18.jpg"/>
      </a>
      <figcaption>Сегодня в теме «Вопросы от…» психолог-гипнотерапевт</figcaption>
    </figure>
    <p><i><b>Вопросы задаёт психолог-гипнотерапевт Олеся Фоминых.</b></i><br/>
    В книгу «Мой голос останется с вами» вошли рассказы американского психотерапевта
    Милтона Эриксона. Но изначально Эриксон создал рассказы с этой целью.
    </p>
    <p>Отвечает Геннадий.<br/>
    Правильный ответ: <i>Аутотренинг, чтобы помогать пациентам</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["topic"] == "Вопросы от психолога-гипнотерапевта"
    assert entry["price"] == 600
    assert "Вопросы задаёт" not in entry["question"]
    assert entry["question"].startswith("В книгу «Мой голос останется с вами»")
    assert entry["answer"] == "Аутотренинг, чтобы помогать пациентам"


def test_announcer_before_duplicate_figure_is_not_a_bogus_entry(tmp_path):
    html_body = """
    <h3>Второй раунд</h3>
    <h4>Вопросы от… (600)</h4>
    <figure typeof="mw:File/Thumb">
      <a href="/wiki/%D0%A4%D0%B0%D0%B9%D0%BB:RU-SI-2016-12-24-19.jpg" class="mw-file-description">
        <img src="/w/images/thumb/4/4e/RU-SI-2016-12-24-19.jpg/200px-RU-SI-2016-12-24-19.jpg"/>
      </a>
      <figcaption>В теме «Вопросы от…» Анастасия Чернобровина</figcaption>
    </figure>
    <p><i><b>Вопросы по теме «Европа» задаёт советник президента Русского географического
    общества по информационной политике Анастасия Чернобровина.</b></i><br/>
    </p>
    <figure typeof="mw:File/Thumb">
      <a href="/wiki/%D0%A4%D0%B0%D0%B9%D0%BB:RU-SI-2016-12-24-20.jpg" class="mw-file-description">
        <img src="/w/images/thumb/2/20/RU-SI-2016-12-24-20.jpg/200px-RU-SI-2016-12-24-20.jpg"/>
      </a>
      <figcaption>Вопросы от… (600)</figcaption>
    </figure>
    <p>Музей алхимиков и магов в Старом городе этой столицы напоминает о временах
    императора Рудольфа II, покровителя магов и колдунов.
    </p>
    <p>Отвечает Егор.<br/>
    Правильный ответ: <i>Прага</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["topic"] == "Европа"
    assert entry["price"] == 600
    assert entry["answer"] == "Прага"
    assert entry["content"] == ["RU-SI-2016-12-24-20.jpg"]


def test_rgo_guest_without_explicit_theme_falls_back_to_rgo(tmp_path):
    html_body = """
    <h3>Второй раунд</h3>
    <h4>Вопросы от… (600)</h4>
    <figure><figcaption>В теме «Вопросы от…» Анастасия Чернобровина</figcaption></figure>
    <p><i><b>Вопросы задаёт советник президента Русского географического общества по
    информационной политике Анастасия Чернобровина.</b></i><br/>
    </p>
    <figure><figcaption>Вопросы от… (600)</figcaption></figure>
    <p>Некий вопрос без явно указанной темы.
    </p>
    <p>Отвечает Егор.<br/>
    Правильный ответ: <i>Ответ</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    assert entries[0]["topic"] == "Вопросы от РГО"


def test_subsequent_price_tiers_reuse_resolved_topic_name(tmp_path):
    html_body = """
    <h3>Второй раунд</h3>
    <h4>Вопросы от… (600)</h4>
    <p><i><b>Вопросы задаёт психолог-гипнотерапевт Олеся Фоминых.</b></i><br/>
    Первый вопрос от психолога.
    </p>
    <p>Отвечает Геннадий.<br/>
    Правильный ответ: <i>Ответ 1</i>
    </p>
    <h4>Вопросы от… (800)</h4>
    <p>Второй вопрос, без вступительной фразы.
    </p>
    <p>Отвечает Егор.<br/>
    Правильный ответ: <i>Ответ 2</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 2
    assert entries[0]["topic"] == "Вопросы от психолога-гипнотерапевта"
    assert entries[1]["topic"] == "Вопросы от психолога-гипнотерапевта"


def test_new_round_resets_resolved_topic_name(tmp_path):
    html_body = """
    <h3>Второй раунд</h3>
    <h4>Вопросы от… (600)</h4>
    <p><i><b>Вопросы задаёт психолог-гипнотерапевт Олеся Фоминых.</b></i><br/>
    Вопрос второго раунда.
    </p>
    <p>Отвечает Геннадий.<br/>
    Правильный ответ: <i>Ответ 1</i>
    </p>
    <h3>Третий раунд</h3>
    <h4>Вопросы от… (900)</h4>
    <p>Вопрос третьего раунда, из другой темы (без вступления в этом фрагменте).
    </p>
    <p>Отвечает Егор.<br/>
    Правильный ответ: <i>Ответ 2</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 2
    assert entries[0]["topic"] == "Вопросы от психолога-гипнотерапевта"
    # No announcer sentence in round 3 and no earlier resolution in that
    # round -> falls back to the raw, unresolved heading text.
    assert entries[1]["topic"] == "Вопросы от…"


# --------------------------------------------------------------------------
# "Кот в мешке" (cat-in-the-bag) "Тема: <topic>" lead-in stripping
# --------------------------------------------------------------------------


def test_cat_in_the_bag_strips_exact_topic_with_no_separating_punctuation(tmp_path):
    # The real question directly follows the repeated topic name with only a
    # space in between (no period) -- a naive "strip up to the first
    # period" heuristic would swallow the entire question here, since the
    # only period in the whole text is the one ending the real question.
    html_body = """
    <h3>Первый раунд</h3>
    <h4>Шёлковая тема (300)</h4>
    <figure typeof="mw:File/Thumb">
      <a href="/wiki/%D0%A4%D0%B0%D0%B9%D0%BB:RU-SI-1.jpg" class="mw-file-description">
        <img src="/w/images/thumb/1/11/RU-SI-1.jpg/200px-RU-SI-1.jpg"/>
      </a>
      <figcaption>Что у нас на голове (500)</figcaption>
    </figure>
    <p>Кот в мешке. Тема: Что у нас на голове Мужчина, голову которого Вы видите, сделал
    причёску в честь этого прошлогоднего события.
    </p>
    <p>Играет Евгений. Ставка — 500.<br/>
    Правильный ответ: <i>Чемпионат мира по футболу-2014</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["topic"] == "Что у нас на голове"
    assert entry["price"] == 500
    assert entry["tag"] == "cat"
    assert "Тема:" not in entry["question"]
    assert entry["question"] == (
        "Мужчина, голову которого Вы видите, сделал причёску в честь этого "
        "прошлогоднего события."
    )
    assert entry["answer"] == "Чемпионат мира по футболу-2014"


def test_cat_in_the_bag_topic_ending_in_exclamation_mark(tmp_path):
    # The topic itself ends in "!" instead of a period, which the old
    # period-only TEMA_PREFIX_RE heuristic didn't recognize as a terminator,
    # leaving "Тема: В космос!" stuck at the front of the question.
    html_body = """
    <h3>Первый раунд</h3>
    <h4>Деревья в Библии (200)</h4>
    <figure typeof="mw:File/Thumb">
      <a href="/wiki/%D0%A4%D0%B0%D0%B9%D0%BB:RU-SI-2.jpg" class="mw-file-description">
        <img src="/w/images/thumb/1/12/RU-SI-2.jpg/200px-RU-SI-2.jpg"/>
      </a>
      <figcaption>В космос! (500)</figcaption>
    </figure>
    <p>Кот в мешке. Тема: В космос! «Их вывел на трассу народ-исполин, Гагарин, Титов,
    Николаев, …»
    </p>
    <p>Играет Станислав. Ставка — 500.<br/>
    Правильный ответ: <i>Павел Романович Попович</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["topic"] == "В космос!"
    assert "Тема:" not in entry["question"]
    assert entry["question"].startswith("«Их вывел на трассу народ-исполин")


def test_cat_in_the_bag_marker_with_exclamation_mark(tmp_path):
    # The "Кот в мешке" marker itself can be followed by "!"/"?"/"…" instead
    # of a plain period.
    html_body = """
    <h3>Третий раунд</h3>
    <h4>Юбилеи-2015 (1 200)</h4>
    <figure typeof="mw:File/Thumb">
      <a href="/wiki/%D0%A4%D0%B0%D0%B9%D0%BB:RU-SI-3.jpg" class="mw-file-description">
        <img src="/w/images/thumb/1/13/RU-SI-3.jpg/200px-RU-SI-3.jpg"/>
      </a>
      <figcaption>Спорт (1 500)</figcaption>
    </figure>
    <p>Кот в мешке! Тема: Спорт Назовите вид спорта.
    </p>
    <p>Играет Станислав. Ставка — 1 500.<br/>
    Правильный ответ: <i>Теннис</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["topic"] == "Спорт"
    assert "Кот в мешке" not in entry["question"]
    assert "Тема:" not in entry["question"]
    assert entry["question"] == "Назовите вид спорта."


def test_cat_in_the_bag_reveal_figure_precedes_its_grid_slot_heading(tmp_path):
    # In older (pre-~2005) pages, the reveal figure naming the real topic
    # sometimes appears *before* the <h4> grid-slot heading the player
    # actually picked (rather than after it, as in newer pages). The grid
    # slot's own heading text ("Театр") is irrelevant/misleading here -- the
    # real topic ("Химия") should win, matched by the reveal figure's price
    # (30) equalling the grid-slot heading's own price.
    html_body = """
    <h3>Первый раунд</h3>
    <h4>Налоги (30)</h4>
    <p>Какой-то другой вопрос.
    </p>
    <p>Отвечает Олег.<br/>
    Правильный ответ: <i>Ответ</i>
    </p>
    <figure typeof="mw:File/Thumb">
      <a href="/wiki/%D0%A4%D0%B0%D0%B9%D0%BB:RU-SI-2000-05-27-4.jpg" class="mw-file-description">
        <img src="/w/images/thumb/9/92/RU-SI-2000-05-27-4.jpg/200px-RU-SI-2000-05-27-4.jpg"/>
      </a>
      <figcaption>Химия (30)</figcaption>
    </figure>
    <h4>Театр (30)</h4>
    <p><b>Кот в мешке</b>. <i>Тема: <b>Химия</b></i><br/>
    Назовите закрытый на экране элемент периодической таблицы.
    </p>
    <p>Играет Олег. Ставка — 30.<br/>
    Игрок не даёт ответа.<br/>
    Правильный ответ: <i>Кислород</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 2
    cat_entry = entries[1]
    assert cat_entry["topic"] == "Химия"
    assert cat_entry["price"] == 30
    assert cat_entry["tag"] == "cat"
    assert "Тема:" not in cat_entry["question"]
    assert cat_entry["question"] == (
        "Назовите закрытый на экране элемент периодической таблицы."
    )
    assert cat_entry["answer"] == "Кислород"
    assert cat_entry["content"] == ["RU-SI-2000-05-27-4.jpg"]


def test_cat_in_the_bag_inline_bold_topic_with_no_separator_before_question(tmp_path):
    # In pages with no reveal figure at all, the real topic is only named
    # inline as "Тема: <b>X</b>" (typically the whole "Тема: X" phrase
    # wrapped in <i>...</i>, with just "X" in <b>) -- and the real question
    # sometimes follows *immediately*, with no separating space or
    # punctuation whatsoever. A plain-text heuristic can't tell where the
    # bolded topic name ends and the question begins here; the DOM
    # structure (the closing </b></i> tags) is the only reliable signal.
    html_body = """
    <h3>Синий раунд</h3>
    <h4>Плачевная тема (50)</h4>
    <p><b>Кот в мешке</b>. <i>Тема: <b>Физики и лирики</b></i>Опасаясь, что отсутствие
    хэппи-энда оттолкнёт молодёжь от ядерной физики, на сценарии этого фильма Михаила
    Ромма написали: «Запрещено к публикации на территории СССР».
    </p>
    <p>Играет Евгений. Ставка — 40.<br/>
    Игрок не даёт ответа.<br/>
    Правильный ответ: <i>«Девять дней одного года»</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["topic"] == "Физики и лирики"
    assert entry["price"] == 50
    assert entry["tag"] == "cat"
    assert "Тема:" not in entry["question"]
    assert entry["question"].startswith("Опасаясь, что отсутствие")
    assert entry["answer"] == "«Девять дней одного года»"


def test_cat_in_the_bag_inline_bold_topic_separated_by_br(tmp_path):
    # Same inline "Тема: <b>X</b>" construct, but this time with a <br/>
    # between it and the question -- the topic (bolded, "X") differs from
    # the grid-slot heading's own literal text ("Имена") and should win.
    html_body = """
    <h3>Синий раунд</h3>
    <h4>Имена (20)</h4>
    <p><b>Кот в мешке</b>. <i>Тема: <b>Светит месяц…</b></i><br/>
    Его можно назвать самым известным исполнителем мелодии «Светит месяц». Разумеется,
    на балалайке, и, конечно, если верить Булгакову.
    </p>
    <p>Играет Сергей. Ставка — 60.<br/>
    Правильный ответ: <i>Полиграф Полиграфович Шариков</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["topic"] == "Светит месяц…"
    assert "Тема:" not in entry["question"]
    assert entry["question"].startswith("Его можно назвать")
    assert entry["answer"] == "Полиграф Полиграфович Шариков"


# --------------------------------------------------------------------------
# "Вопросы от…" announcer sentence merged with the real question
# --------------------------------------------------------------------------


def test_announcer_sentence_merged_with_question_same_line(tmp_path):
    # No <br/> between the announcer sentence and the real question (they
    # share a single text node) -- a `$`-anchored full-line match would
    # swallow the whole thing as "topic", leaving the question empty.
    html_body = """
    <h3>Второй раунд</h3>
    <h4>Вопросы от… (600)</h4>
    <p><i><b>Вопросы задаёт кузнец Александр Василенков.</b></i>На гербе этого
    российского города изображена кузница в жёлтом поле.
    </p>
    <p>Отвечает Иван.<br/>
    Правильный ответ: <i>Тула</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["topic"] == "Вопросы от кузнеца"
    assert "Вопросы задаёт" not in entry["question"]
    assert entry["question"] == (
        "На гербе этого российского города изображена кузница в жёлтом поле."
    )
    assert entry["answer"] == "Тула"


def test_announcer_plural_group_resolved_from_figcaption(tmp_path):
    # "Вопросы задают участники группы «Самоцветы»." doesn't match the
    # singular-guest announcer wording at all, so without the figcaption
    # fallback the whole sentence (and the real question after it) used to
    # end up dumped into the question text, with the topic left unresolved.
    html_body = """
    <h3>Второй раунд</h3>
    <h4>Вопросы от… (800)</h4>
    <figure typeof="mw:File/Thumb">
      <a href="/wiki/%D0%A4%D0%B0%D0%B9%D0%BB:RU-SI-4.jpg" class="mw-file-description">
        <img src="/w/images/thumb/1/14/RU-SI-4.jpg/200px-RU-SI-4.jpg"/>
      </a>
      <figcaption>Вопросы от группы «Самоцветы»</figcaption>
    </figure>
    <p><b>Вопросы задают участники группы «Самоцветы».</b>Этот артист дебютировал в
    «Самоцветах» с пародиями на Сличенко, Высоцкого, Магомаева и Хазанова. Кто это?
    </p>
    <p>Отвечает Евгений.<br/>
    Правильный ответ: <i>Владимир Натанович Винокур</i>
    </p>
    <h4>Вопросы от… (600)</h4>
    <p>В 1975 году в Берлине был записан диск. Кроме «Самоцветов», в список вошли этот
    знаменитый ансамбль.
    </p>
    <p>Правильный ответ: <i>«Beetles»</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 2
    assert entries[0]["topic"] == "Вопросы от группы «Самоцветы»"
    assert "Вопросы задают" not in entries[0]["question"]
    assert entries[0]["question"].startswith("Этот артист дебютировал")
    # The locked-in figcaption topic is reused for the next price tier too.
    assert entries[1]["topic"] == "Вопросы от группы «Самоцветы»"


# --------------------------------------------------------------------------
# "Ответ игрока: ... / Правильный ответ: ..." glued onto the same line
# --------------------------------------------------------------------------


def test_correct_answer_recovered_when_not_separated_by_br(tmp_path):
    # No <br/> between "Ответ игрока: ..." and "Правильный ответ: ..." --
    # they end up as one text node, separated only by a raw newline in the
    # source markup. Without splitting on the embedded "Правильный ответ:"
    # marker, the greedy ANSWERS_LINE_RE regex swallows it as part of the
    # player's own answer, and both the correct answer and the given
    # answer's correctness are lost.
    html_body = """
    <h3>Первый раунд</h3>
    <h4>Книжные монархи (400)</h4>
    <p>У романтика Шиллера эта королева — само совершенство и не повинна ни в
    убийстве мужа, ни в заговорах.
    </p>
    <p>Отвечает Вадим. <br/>
    Ответ игрока: <i>Леди Макбет</i>
    Правильный ответ: <i>Мария Стюарт</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["answer"] == "Мария Стюарт"
    assert entry["players_answers"] == [{"answer": "Леди Макбет", "correct": False}]


def test_auction_bet_line_not_split_by_embedded_marker_fix(tmp_path):
    # Sanity check: "Играет X. Ставка — N (ва-банк)." must stay on one
    # (recognized) line -- the fix for the missing-<br/> case above must not
    # start splitting on "Ставка", which is the normal, intentional
    # single-line format for an auction turn.
    html_body = """
    <h3>Первый раунд</h3>
    <h4>Шёлковая тема (500)</h4>
    <p>Вопрос-аукцион. Какой-то вопрос.
    </p>
    <p>Играет Дмитрий. Ставка — 1 300 (ва-банк).<br/>
    Правильный ответ: <i>Ответ</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    assert entries[0]["answer"] == "Ответ"
    assert entries[0]["players_answers"] == [{"answer": "Ответ", "correct": True}]


def test_multiline_announcer_sentence_not_split_by_embedded_marker_fix(tmp_path):
    # Sanity check: a question/announcer sentence that merely wraps across
    # multiple physical source lines (no log marker involved) must still be
    # recognized as a single logical line/sentence.
    html_body = """
    <h3>Второй раунд</h3>
    <h4>Вопросы от… (600)</h4>
    <p><i><b>Вопросы по теме «Европа» задаёт советник президента Русского
    географического общества по информационной политике Анастасия Чернобровина.</b></i><br/>
    </p>
    <p>Музей алхимиков и магов в Старом городе этой столицы напоминает о временах
    императора Рудольфа II, покровителя магов и колдунов.
    </p>
    <p>Отвечает Егор.<br/>
    Правильный ответ: <i>Прага</i>
    </p>
    """
    entries = _parse(html_body, tmp_path=tmp_path)
    assert len(entries) == 1
    assert entries[0]["topic"] == "Европа"
    assert entries[0]["answer"] == "Прага"


# --------------------------------------------------------------------------
# Data-quality checks over the already-generated dataset
# --------------------------------------------------------------------------

_DATASET_FILES = sorted(glob.glob(os.path.join(DATASET_RU_DIR, "*", "questions.json")))


@pytest.mark.parametrize("path", _DATASET_FILES, ids=lambda p: os.path.basename(os.path.dirname(p)))
def test_no_duplicate_topic_price_pairs(path):
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)

    seen = {}
    duplicates = []
    for entry in entries:
        if entry.get("round") == "final" or entry.get("tag") == "cat":
            continue
        key = (entry.get("topic"), entry.get("price"))
        if key in seen:
            duplicates.append(key)
        seen[key] = True

    assert not duplicates, f"{path}: duplicate (topic, price) pairs: {duplicates}"


@pytest.mark.parametrize("path", _DATASET_FILES, ids=lambda p: os.path.basename(os.path.dirname(p)))
def test_question_and_answer_are_nonempty(path):
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)

    empty_question = [i for i, e in enumerate(entries) if not e.get("question")]
    empty_answer = [i for i, e in enumerate(entries) if not e.get("answer")]

    assert not empty_question, f"{path}: entries with empty 'question': {empty_question}"
    assert not empty_answer, f"{path}: entries with empty 'answer': {empty_answer}"


@pytest.mark.parametrize("path", _DATASET_FILES, ids=lambda p: os.path.basename(os.path.dirname(p)))
def test_at_most_five_questions_per_topic(path):
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)

    counts = {}
    for entry in entries:
        if entry.get("round") == "final" or entry.get("tag") == "cat":
            continue
        topic = entry.get("topic")
        counts[topic] = counts.get(topic, 0) + 1

    offenders = {topic: n for topic, n in counts.items() if n > 5}
    assert not offenders, f"{path}: topics with more than 5 questions: {offenders}"


_DATASET_DIRS = sorted(os.path.dirname(p) for p in _DATASET_FILES)


@pytest.mark.parametrize("dir_path", _DATASET_DIRS, ids=lambda p: os.path.basename(p))
def test_each_media_file_referenced_exactly_once(dir_path):
    with open(os.path.join(dir_path, "questions.json"), encoding="utf-8") as f:
        entries = json.load(f)

    referenced = Counter()
    for entry in entries:
        referenced.update(entry.get("content") or [])

    media_files = {
        name
        for name in os.listdir(dir_path)
        if name != "questions.json" and os.path.isfile(os.path.join(dir_path, name))
    }

    missing = sorted(name for name in media_files if referenced[name] == 0)
    duplicated = sorted(name for name in media_files if referenced[name] > 1)

    assert not missing, f"{dir_path}: media file(s) on disk not referenced in questions.json: {missing}"
    assert not duplicated, (
        f"{dir_path}: media file(s) referenced more than once in questions.json: {duplicated}"
    )
