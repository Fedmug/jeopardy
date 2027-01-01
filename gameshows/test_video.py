"""No network, model weights or private recordings required."""

import json
from pathlib import Path
import subprocess
import shutil

import numpy as np
import pytest

from .archive import recording_date, queue
from .corpus import encode
from .draft import align, candidate, produce, speech_window, verdicts, clip
from .vision import board, CENTERS, COLUMNS, frames
from .speech import identify
from .video import process
from AI.extract_svoya_igra import excerpt


@pytest.mark.parametrize(
    "name,expected",
    [
        ("17_14_03_26.mkv", "2026-03-14"),
        ("17_14_03_2026_Name.mp4", "2026-03-14"),
        ("Своя игра. 2026.03.14.mkv", "2026-03-14"),
        ("17_31_02_26.mkv", None),
        ("unknown.mkv", None),
    ],
)
def test_recording_date(name, expected):
    assert recording_date(Path(name)) == expected


def test_duplicates_are_one_job(tmp_path):
    path = tmp_path / "archive.json"
    path.write_bytes(
        encode(dict(recordings={"2026-03-14": [{"source": "one"}, {"source": "two"}]}))
    )
    queue(path, tmp_path / "queue.json")
    assert json.loads((tmp_path / "queue.json").read_bytes()) == [
        dict(game=2264, date="2026-03-14", source="one")
    ]


def test_grid_geometry_and_icon():
    f = np.zeros((180, 320, 3), np.uint8)
    assert board(f) is None
    for y in CENTERS:
        f[y - 10 : y + 10, 24:106] = 200
        for x in COLUMNS:
            f[y - 10 : y + 10, x - 17 : x + 17] = 200
    y, x = CENTERS[1], COLUMNS[2]
    f[y - 10 : y + 10, 24:106] = [0, 190, 250]
    f[y - 10 : y + 10, x - 17 : x + 17] = [0, 190, 250]
    assert board(f) == dict(row=1, col=2, kind="normal")
    f[:, 110:] = 0
    f[60:82, 170:210] = 230
    assert board(f)["kind"] == "auction"
    f[y - 10 : y + 10, 24:106] = 200
    assert board(f)["kind"] == "cat"


def words(text):
    return [
        dict(text=w, start=i, end=i + 0.6, confidence=0.9)
        for i, w in enumerate(text.split())
    ]


def test_align_without_dialogue():
    data = words("Города 200. Эта столица стоит на Сене. Париж. Верно!")
    sample = dict(first=10, last=12, stop=50, kind="normal")
    reading, tail, score = speech_window(sample, data, "Эта столица стоит на Сене")
    assert reading == data[2:7] and score == 1
    assert verdicts(tail) == [dict(answer="Париж", correct=True)]
    assert verdicts(words("Париж.")) == []
    assert align("", data) == (0, 0, 0)


def test_missing_caption_and_unknown_answer_are_reviewed(tmp_path):
    event = dict(first=5, last=6, stop=50, kind="normal", row=0, round=1, price=200)
    plan = dict(rounds=[0], events=[event])
    result = produce(None, tmp_path, 10, "2026-02-21", plan, {"0": ["Тема"]}, [], {})
    assert result["review"]["answer"] == 1 and result["review"]["voice"] == 1
    row = json.loads((tmp_path / "draft/questions.json").read_bytes())[0]
    assert row["answer"] == {} and "voice" not in row["question"]


def test_manual_text_does_not_leak_into_prediction(tmp_path, monkeypatch):
    event = dict(
        first=10,
        last=12,
        stop=50,
        kind="normal",
        row=0,
        round=1,
        price=200,
        caption=[13, 23],
    )
    plan = dict(rounds=[0], events=[event])
    data = words("Города 200. Эта столица стоит на Сене. Париж. Верно!")
    ocr = {"0": ["Города"], "18": "Эта столица стоит на Сене"}
    reference = tmp_path / "original"
    reference.mkdir()
    original = encode(
        [
            dict(
                index=1,
                topic="Города",
                air_date="2026-01-01",
                price=200,
                round=1,
                question=dict(text="Эта столица стоит на Сене"),
                answer=dict(text="Другая версия"),
            )
        ]
    )
    (reference / "questions.json").write_bytes(original)

    def mock_clip(source, path, start, end):
        assert 0 < start < end < 7
        path.write_bytes(b"audio")

    monkeypatch.setattr("gameshows.draft.clip", mock_clip)
    stats = produce(None, tmp_path, 12, "2026-01-01", plan, ocr, data, {}, reference)
    assert stats["comparison_enabled"] and stats["counts"]["voice_clips"] == 1
    assert (reference / "questions.json").read_bytes() == original
    row = json.loads((tmp_path / "draft/questions.json").read_bytes())[0]
    assert row["answer"] == {"text": "Париж"}
    assert row["question"]["voice"] == "12_1_voice.mp3"
    assert (tmp_path / "enriched/12_1_voice.mp3").read_bytes() == b"audio"
    assert "Другая версия" in (tmp_path / "review.html").read_text()


def test_timing_override_and_retraction(tmp_path, monkeypatch):
    event = dict(first=5, last=6, stop=50, kind="normal", row=0, round=1, price=200)
    plan = dict(rounds=[0], events=[event])
    data = words("Города 200. Эта столица стоит на Сене. Париж. Верно!")
    args = (None, tmp_path, 12, "2026-01-01", plan, {"0": ["Города"]}, data, {})
    timing = tmp_path / "timings.json"
    timing.write_bytes(encode({"1": {"voice": {"start": 2, "end": 6.8}}}))

    def mock_clip(source, path, start, end):
        assert (start, end) == (2, 6.8)
        path.write_bytes(b"audio")

    monkeypatch.setattr("gameshows.draft.clip", mock_clip)
    produce(*args)
    draft = tmp_path / "draft/questions.json"
    row = json.loads(draft.read_bytes())[0]
    assert row["question"]["text"] == "Эта столица стоит на Сене"
    assert row["answer"]["text"] == "Париж"
    timing.write_bytes(encode({"1": {"voice": False}}))
    produce(*args)
    row = json.loads(draft.read_bytes())[0]
    assert row["question"] == row["answer"] == {}
    assert not (tmp_path / "draft/12_1_voice.mp3").exists()
    assert (tmp_path / "rejected/draft/12_1_voice.mp3").read_bytes() == b"audio"


def test_cache_identity(tmp_path):
    source = tmp_path / "test.mp4"
    source.write_bytes(b"old")
    (tmp_path / "frames.json").write_bytes(encode(dict(**identify(source), fps=5)))
    source.write_bytes(b"different")
    with pytest.raises(ValueError, match="mismatch"):
        frames(source, tmp_path)


def test_cloud_duration_limit(tmp_path):
    with pytest.raises(ValueError):
        excerpt(tmp_path / "absent", 0, 61)


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg unavailable",
)
def test_audio_cut(tmp_path):
    source = tmp_path / "input.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=3", str(source)],
        check=True,
    )
    output = tmp_path / "test.mp3"
    clip(source, output, 1, 2)
    duration = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(output),
        ]
    )
    assert 1 <= float(duration) < 1.1


@pytest.mark.parametrize("letter", ["ё", "й"])
def test_upper_mark_stays_in_its_line(letter):
    from .vision import read_lines, line_ranges

    mask = np.zeros((88, 140), dtype=np.uint8)
    mask[2:30, 18:95] = 255
    mask[46:77, 25:110] = 255
    if letter == "ё":
        mask[35:41, 40:46] = mask[35:41, 54:60] = 255
    else:
        mask[38:41, 40:60] = 255
        mask[35:38, 40:44] = mask[35:38, 56:60] = 255
    assert line_ranges(mask) == [(2, 30), (35, 77)]

    class Reader:
        def recognize(self, crop, **kwargs):
            if crop.shape[0] == 28 + 12:
                return ["Вопрос..."]
            assert np.array_equal(crop[6:-6, 8:-8], 255 - mask[35:77, 25:110])
            return [letter]

    assert read_lines(Reader(), mask) == "Вопрос... " + letter


def test_small_marks_alignment_and_spacing():
    from .vision import line_ranges

    mask = np.zeros((45, 60), np.uint8)
    mask[14:34, 20:50] = 255
    mask[9:12, 22:28] = 255
    assert line_ranges(mask) == [(9, 34)]
    mask[9:12] = 0
    mask[9:12, 1:6] = 255
    assert line_ranges(mask) == [(14, 34)]
    mask[1:5, 22:28] = 255
    assert line_ranges(mask) == [(14, 34)]
    assert line_ranges(np.zeros_like(mask)) == []


def test_russian_distinct_letters_and_combining_marks():
    from .draft import clean

    assert clean("Ёж, Йод") == clean("Е\u0308ж И\u0306од") == "ёж йод"
    assert clean("всё") != clean("все")
    assert clean("май") != clean("маи")


@pytest.mark.parametrize(
    "s,expected",
    [
        ('| фильм"Титаник",снятый в 20 веке. *', "Фильм «Титаник», снятый в XX веке"),
        ("санкт-Петербург - город Петра Первого.", "Санкт-Петербург — город Петра I"),
        ("при Людовике Шестнадцатом", "При Людовике XVI"),
        ("Иван Четвёртый и Александр 2-й", "Иван IV и Александр II"),
        ("17-18 веков,в двадцать первом веке", "XVII–XVIII веков, в XXI веке"),
        ("Александр 5 мая 1972 года", "Александр 5 мая 1972 года"),
        ("было 2,5 метра?", "Было 2,5 метра?"),
        ("и всё же...", "И всё же..."),
    ],
)
def test_editorial_text(s, expected):
    from .typography import format_text

    assert format_text(s, question=True) == expected
    assert format_text(expected, question=True) == expected


@pytest.mark.parametrize(
    "prefix",
    [
        "может быть",
        "возможно",
        "рискну предположить, что",
        "я считаю, что",
        "думаю",
        "полагаю",
    ],
)
def test_intro(prefix):
    from .typography import format_text

    assert (
        format_text(prefix + " это иван Бездомный.", spoken_answer=True)
        == "Иван Бездомный"
    )
    assert format_text("Может быть", spoken_answer=True) == "Может быть"


def test_pause_inside_auction_and_long_final_word():
    event = dict(first=0, last=1, stop=90, kind="auction")
    data = words(
        "Играем. Название этого знака из букв заканчивается женским именем. Дева. Верно."
    )
    data[5]["end"] = 5.1
    for w in data[6:]:
        w["start"] += 0.4
        w["end"] += 0.4
    data[9]["start"] = 10.8
    read, tail, _ = speech_window(event, data, "")
    assert read == data[1:9]
    assert tail[0]["text"] == "Дева."
    data[8]["end"] = 13.4
    assert (
        speech_window(event, data[:9], "", dict(start=1, end=9.4))[0][-1]["text"]
        == "именем."
    )


def test_announced_topics():
    from .draft import resolve_authors

    event = dict(first=0, last=5, stop=120, round=1, row=None, kind="cat")
    text = "Кот в мешке. Кому отдадите вопрос в этом раунде? Алексей, тема — двойники: 200 или 1000. Внимание на экран."
    row, _ = candidate(event, words(text), {}, {}, "2026-01-01", 1)
    assert row["topic"] == "Двойники"
    event.update(kind="normal", row=1, first=24, last=25)
    row, _ = candidate(
        event,
        words("Вопросы от дизайнера интерьеров за 600. Этот предмет"),
        {"rounds": [1]},
        {"1": ["", "Вопросы от..."]},
        "2026-01-01",
        1,
    )
    rows = [row, {"topic": "Вопросы от…"}, {"topic": "Вопросы от…"}]
    resolve_authors([event, event, dict(event, round=2)], rows)
    assert rows[0]["topic"] == rows[1]["topic"] == "Вопросы от дизайнера интерьеров"
    assert rows[2]["topic"] == "Вопросы от…"


def test_trim_only_paired_studio_borders():
    from .vision import content_rect

    img = np.full((180, 320, 3), 200, np.uint8)
    img[:, :60] = (70, 60, 10)
    assert content_rect(img) == (0, 0, 320, 180)
    img[:, 260:] = (140, 135, 90)
    img[155:170, 15:27] = 255
    x, y, r, b = content_rect(img)
    assert 53 <= x <= 60 and 260 <= r <= 267 and (y, b) == (0, 180)


def test_compact_slide_keeps_wider_heading():
    from .vision import auto_frame, compact_margins

    image = np.full((620, 1128, 3), (29, 27, 0), np.uint8)
    assert auto_frame(image, "ntv26") is None
    image[:, 760:] = (123, 141, 50)
    image[:, 368:760] = 240
    left, right = compact_margins(image)
    assert 355 < left < 369 and 759 < right < 774
    image[:100, 295:833] = (20, 40, 235)
    left, right = compact_margins(image)
    assert 280 < left <= 295 and 833 <= right < 850
    image[:, :295] = 220
    assert compact_margins(image) == (0, 1128)


def test_late_cat_reveal_after_duplicate(monkeypatch):
    from . import vision

    monkeypatch.setattr(vision, "screen", lambda frame: False)
    monkeypatch.setattr(vision, "grid", lambda frame: None)
    movie = np.zeros((235, 180, 320, 3), np.uint8)
    for i in (10, 100, 214):
        movie[i : i + 10, 11:169, 17:303] = (85, 155, 195)
        movie[i : i + 10, 30:65, 140:170] = 255 if i > 200 else 0
    ticks = vision.pictures(movie, dict(kind="cat", last=0, stop=235))
    assert len(ticks) == 2 and ticks[0] < 20 and ticks[1] > 210


def single_board(dy=0):
    f = np.zeros((180, 320, 3), np.uint8)
    for y in CENTERS:
        f[y - 10 : y + 10, 24:106] = 200
        for x in COLUMNS:
            f[y - 10 : y + 10, x - 17 : x + 17] = 200
    y, x = CENTERS[1], COLUMNS[2]
    f[y - 10 : y + 10, 24:106] = [0, 190, 250]
    f[y - 10 : y + 10, x - 17 : x + 17] = [0, 190, 250]
    return np.roll(f, dy, axis=0)


@pytest.mark.parametrize("dy", [-4, 0])
def test_sparse_shifted_schedule(dy):
    from .vision import schedule, board_offset

    high, standard = single_board(-4), single_board()
    assert board_offset(high) == -4 and board_offset(standard) == 0
    high = single_board(dy)
    blank = np.zeros_like(high)
    movie = [blank] * 2800
    for start in (0, 950, 1900):
        for i in range(24):
            movie[start + i * 35] = standard if i % 5 == 0 else high
    plan = schedule(movie)
    assert plan["single_selection"]
    assert plan["rounds"] == [0, 950, 1900]
    assert len(plan["events"]) == 72
    assert [plan["events"][i]["price"] for i in [0, 25, 49]] == [300, 600, 900]
    with pytest.raises(ValueError):
        schedule(movie[:500])


def test_separate_bags_only_after_another_selection():
    from .vision import detect

    f = single_board()
    f[:, :110] = 200
    f[:, 110:] = 0
    f[60:82, 170:210] = 230
    movie = [np.zeros_like(f)] * 190
    for i in [1, 55, 152]:
        movie[i] = f
    assert len(detect(movie)[0]) == 1
    selection = single_board()
    for x in COLUMNS:
        selection[23:31, x - 5 : x + 5] = 0
    movie[145] = selection
    events, _ = detect(movie)
    assert [(e["first"], e["last"]) for e in events] == [(1, 55), (145, 152)]


def test_coat_of_arms_not_a_caption():
    from .vision import screen

    f = np.full((180, 320, 3), (70, 80, 40), dtype=np.uint8)
    f[60:90, 130:190] = (0, 180, 245)
    assert screen(f)
    f[92:120, 130:190] = (0, 0, 230)
    assert not screen(f)


def test_auction_reading_during_animation():
    data = words(
        "Ва банк играет в лицейском стихотворении Пушкин назвал этого баснописца. Крылов? Нет."
    )
    data[9]["end"] = 11
    data[10].update(start=11.2, end=11.7)
    data[11].update(start=12, end=12.5)
    event = dict(first=0, last=34, stop=80, kind="auction")
    read, tail, _ = speech_window(event, data, "")
    assert read == data[3:10]
    assert tail[0]["text"] == "Крылов?"


def test_price_stretched_over_music():
    data = [dict(text="1500,", start=9.5, end=32)]
    data.extend(
        dict(text=t, start=32 + i * 0.4, end=32.3 + i * 0.4)
        for i, t in enumerate(
            "Эта неаполитанская песня была популярна. Пусть будет гимн.".split()
        )
    )
    event = dict(first=50, last=55, stop=220, kind="normal")
    reading, dialogue, _ = speech_window(event, data, "")
    assert reading[0]["text"] == "Эта"
    assert dialogue[0]["text"] == "Пусть"


def test_final_topic_before_bets():
    event = dict(first=100, last=100, stop=230, kind="final", round="final", row=None)
    row, _ = candidate(
        event,
        words(
            "Сегодня выбрана круглая тема. Круглая тема, ставки сделаны, и вот вопрос."
        ),
        {},
        {},
        "2026-01-18",
        81,
    )
    assert row["topic"] == "Круглая тема"


def test_long_auction_return_vs_fresh_animation(monkeypatch):
    from . import vision

    opening = np.zeros((180, 320, 3), np.uint8)
    completed = opening.copy()
    completed[50:65, 180:200, 2] = 255
    monkeypatch.setattr(
        vision,
        "selection",
        lambda f: dict(kind="auction", row=3, col=None) if f is not None else None,
    )
    monkeypatch.setattr(vision, "screen", lambda f: False)
    monkeypatch.setattr(vision, "grid", lambda f: None)
    movie = [opening] + [None] * 221 + [completed]
    events, _ = vision.detect(movie)
    assert len(events) == 1 and events[0]["last"] == 222
    movie[-1] = opening
    assert len(vision.detect(movie)[0]) == 2


def test_confirmed_round_titles():
    from .topics import reconcile, match_title

    assert reconcile("# буквы", 5, 1, "буквы.", "буквы", "БУКВЫ") == "Буквы"
    assert reconcile("Л супы", 5, 1, "супы.", "супы", "СУПЫ") == "Супы"
    assert reconcile("Я робот", 5, 1, "робот", "робот", "Я РОБОТ") == "Я робот"
    assert (
        reconcile(
            "Ааграды и премии",
            1,
            0.93,
            "награды и премии",
            "Ааграды и премии",
            "НАГРАДЫ И ПРЕМИМ",
        )
        == "Награды и премии"
    )
    assert (
        match_title("Л супы", words("Темы рыбы и супы. Супы за 800"), 5)[2] == "супы."
    )


def test_alphabet_and_typography():
    from .typography import format_text

    assert (
        format_text("Pусcкая буква, ёж, йод и Microsoft в XXI веке. ", question=True)
        == "Русская буква, ёж, йод и Microsoft в XXI веке"
    )
    assert format_text("Уже 3,5 века.", question=True) == "Уже 3,5 века"
    from .typography import format_row

    row = dict(question=dict(text="Шар размером c Землю и x + y"), answer={})
    assert (
        format_row(row, automatic=True)["question"]["text"]
        == "Шар размером с Землю и x + y"
    )
    assert format_text("*, астерикс") == "*, астерикс"


def test_mixed_ocr_transliteration():
    from .typography import clean_recognized_question

    assert (
        clean_recognized_question("метаll-оrгаnических, a потом Nакамура свёl")
        == "металл-органических, а потом Накамура свёл"
    )
    assert (
        clean_recognized_question("«Thе Who», ХIX век и 4WD")
        == "«The Who», XIX век и 4WD"
    )


def test_compact_cat_photos_overlap_last_board_detection():
    from .vision import pictures

    slides = np.zeros((5, 180, 320, 3), np.uint8)
    for i, color in enumerate(
        [(20, 120, 210), (155, 70, 10), (100, 200, 40), (200, 200, 220)]
    ):
        slides[i, 15:163, 25:291] = color
        y, x = 15 + i // 2 * 74, 25 + i % 2 * 133
        slides[4, y : y + 74, x : x + 133] = color
    movie = np.repeat(slides, [5, 5, 3, 5, 7], axis=0)
    event = dict(first=0, last=12, stop=len(movie), kind="cat", compact=True)
    assert pictures(movie, event) == [2, 7, 11, 15, 21]
    movie[:10] = movie[:10][::-1].copy()
    assert not pictures(movie, event)


def test_choice_sequence_needs_matching_quadrants():
    from .vision import choice_sequence

    movie = np.zeros((6, 180, 320, 3), np.uint8)
    for i, color in enumerate(
        [(20, 120, 210), (155, 70, 10), (100, 200, 40), (200, 200, 220)]
    ):
        movie[i, 9:167, 15:299] = color
        y, x = 9 + i // 2 * 79, 15 + i % 2 * 142
        movie[4, y : y + 79, x : x + 142] = color
    movie[5] = movie[1]
    assert choice_sequence(movie, list(range(6))) == [0, 1, 2, 3, 4]
    assert not choice_sequence(movie, [1, 0, 2, 3, 4])
    assert not choice_sequence(movie, [0, 1, 2, 3, 5])


def test_price_and_country_in_recognized_question():
    from .typography import format_row

    def text(s, price):
        row = dict(price=price, question=dict(text=s), answer={})
        return format_row(row, automatic=True)["question"]["text"]

    assert text('1500". Уже в СшА', 1500) == "Уже в США"
    assert text("800», этот остров", 800) == "Этот остров"
    assert text("200 лет назад", 200) == "200 лет назад"
    assert text('1500". Уже в США', 300).startswith("1500")


def test_compact_title_damage_from_promo_and_logo():
    from .topics import match_title, reconcile

    for slot, board, speech, screen, expected in [
        (0, "З1гуры", "фигуры,", "", "Фигуры"),
        (3, "Пишит€ письма", "пишите письма,", "ПИШИТf ПИСЬМ:", "Пишите письма"),
        (5, "#ран..", "ран", ". ,РАН ", "...ран..."),
    ]:
        score, _, said, part = match_title(board, words(speech), slot)
        assert reconcile(board, slot, score, said, part, screen) == expected


def test_compact_board_faint_price_and_obscured_top_scanline():
    from .vision import board

    frame = np.full((180, 320, 3), (195, 192, 146), np.uint8)
    for y, row in [(27, 0), (102, 3)]:
        f = frame.copy()
        f[y - 6 : y + 7, 30:100] = (149, 179, 181)
        f[y - 6 : y + 7, 150:178] = (157, 182, 177)
        assert board(f, compact=True) == dict(row=row, col=1, kind="normal")
        assert board(f) is None
        f[y - 6 : y + 7, 190:215] = (157, 182, 177)
        assert board(f, compact=True) is None


def test_compact_cyan_board_schedule():
    from .vision import schedule, selection

    f = np.zeros((180, 320, 3), np.uint8)
    for y in [29, 53, 77, 100, 124, 148]:
        f[y - 10 : y + 10, 31:110] = (192, 190, 147)
        for x in [129, 165, 201, 237, 272]:
            f[y - 10 : y + 10, x - 16 : x + 16] = (192, 190, 147)
    # A short, partially faded highlight in the bottom row.
    f[138:158, 31:110] = f[137:156, 221:253] = (120, 183, 213)
    assert selection(f) is None
    movie = [np.zeros_like(f)] * 2800
    for start in (0, 950, 1900):
        for i in range(24):
            movie[start + 35 * i] = f
    plan = schedule(movie)
    assert plan["rounds"] == plan["single_rounds"] == [0, 950, 1900]
    assert len(plan["events"]) == 72
    last = plan["events"][-1]
    assert (last["row"], last["col"], last["price"]) == (5, 3, 1200)
    assert last["compact"] and last["board_dy"] == -4


def test_compact_label_skips_highlight_and_tries_next_selection(monkeypatch):
    from . import topics

    def frame(source, tick):
        img = np.zeros((720, 1280, 3), np.uint8)
        img[80:152, 129:431] = (192, 190, 147) if tick == 5 else (30, 183, 220)
        img[105:125, 180:230] = 0
        return img

    monkeypatch.setattr(topics, "highres", frame)
    monkeypatch.setattr(topics, "read_lines", lambda reader, mask: "КРОКОДИЛЫ")
    events = [
        dict(row=0, kind="normal", first=1, last=2),
        dict(row=0, kind="normal", first=5, last=6),
    ]
    assert not topics.compact_label(None, events[:1], 0, object)
    assert topics.compact_label(None, events, 0, object) == "Крокодилы"


@pytest.mark.parametrize("name", ["...ай...", "…АЙ…", ".ай .", "| ...АЙ... |"])
def test_matrix_topic(name):
    from .draft import topic_name

    assert topic_name(name) == "...ай..."
    assert topic_name("...НИК") == "...ник"
    assert topic_name("Кино...") == "Кино..."
    assert topic_name("Наука.") == "Наука"


@pytest.mark.parametrize("stake", ["за 800 с Дмитрием.", "с вами за 1200."])
def test_auction_bidding_before_reading(stake):
    speech = words(
        f'Ставка номинал. Номинал у нас 400. Пас. Играем {stake} Когда Ляле было два года, она сказала: "Я мамина". Может быть, Чуковский?'
    )
    read, rest, _ = speech_window(
        dict(first=0, last=50, stop=175, kind="auction"), speech, ""
    )
    assert read[0]["text"] == "Когда"
    assert rest[0]["text"] == "Может"


def test_cat_mid_sentence_pause_before_clue():
    speech = words(
        "Внимание на экран. На рисунке XVII века этот зверёк едет на улитке. Заяц посмотрим точно."
    )
    for word in speech[7:]:
        word["start"] += 1
        word["end"] += 1
    read, rest, _ = speech_window(
        dict(first=0, last=10, stop=120, kind="cat"), speech, ""
    )
    assert read[-1]["text"] == "улитке."
    assert rest[0]["text"] == "Заяц"


@pytest.mark.parametrize("left,right", [("«", "»"), ('"', '"'), ("„", "“")])
def test_nested_quotes(left, right):
    from .typography import format_text

    inner = 'Он спросил: "Ты хотела бы быть моей дочкой?" Она ответила: "Я мамина!"'
    expected = "«" + inner + "»"
    assert format_text(left + inner + right, question=True) == expected
    assert format_text(expected, question=True) == expected
    assert format_text("«Он сказал: «Да!»»") == '«Он сказал: "Да!"»'
    assert format_text('"Раз" и "два"') == "«Раз» и «два»"


def test_compact_still_without_caption_excludes_music_card():
    from .vision import pictures

    movie = np.zeros((20, 180, 320, 3), np.uint8)
    movie[4:16, 15:163, 25:291] = (90, 100, 35)
    movie[4:16, 44:134, 117:206] = (180, 190, 155)
    event = dict(kind="normal", compact=True, last=0, stop=len(movie))
    assert not pictures(movie, event)
    movie[4:16, :, 295:] = (60, 1, 0)
    assert len(pictures(movie, event)) == 1
    for y in (67, 113):
        movie[4:16, y, 40:112, 1] = 215
    assert not pictures(movie, event)


def test_compact_inset_after_caption_only():
    from .vision import pictures

    movie = np.zeros((36, 180, 320, 3), np.uint8)
    movie[:, :, 295:] = (70, 2, 0)
    movie[2:14, 15:163, 25:291] = (140, 120, 65)
    movie[20:32, 15:163, 25:291] = (80, 140, 190)
    event = dict(kind="normal", compact=True, last=0, stop=len(movie), caption=[6, 16])
    ticks = pictures(movie, event)
    assert len(ticks) == 1 and 20 <= ticks[0] < 32


def test_compact_cat_dark_surround_and_reveal():
    from .vision import pictures

    movie = np.zeros((36, 180, 320, 3), np.uint8)
    movie[:, :, 295:] = (7, 17, 0)
    movie[4:16, 15:163, 25:291] = (140, 120, 65)
    movie[20:32] = movie[4:16]
    movie[20:32, 60:120, 110:210] = (30, 70, 200)
    event = dict(kind="cat", compact=True, first=0, last=0, stop=len(movie))
    first, reveal = pictures(movie, event)
    assert 4 <= first < 16 and 20 <= reveal < 32
    movie[:, :, 295:] = (35, 35, 35)
    assert not pictures(movie, event)


def test_late_sponsored_photo_belongs_to_question(tmp_path, monkeypatch):
    from . import draft

    event = dict(first=0, last=2, stop=180, kind="normal", row=0, round=1, price=400)
    data = words("Вопрос от спонсора программы. Вот вопрос: Этот снимок сделан где?")
    for word in data[4:]:
        word["start"] += 15
        word["end"] += 15
    (tmp_path / "stills").mkdir()
    (tmp_path / "stills/112.jpg").write_bytes(b"photo")
    monkeypatch.setattr(draft, "trim_picture", lambda path: None)
    monkeypatch.setattr(draft, "clip", lambda *args: None)
    produce(
        None,
        tmp_path,
        10,
        "2025-01-19",
        dict(rounds=[0], events=[event]),
        {"0": ["Первые"]},
        data,
        {"1": [112]},
    )
    row = json.loads((tmp_path / "draft/questions.json").read_bytes())[0]
    assert row["question"]["text"].startswith("Этот снимок")
    assert row["question"]["content"] and "content" not in row["answer"]


def test_photo_camera_independent_of_full_board():
    from .vision import pictures

    movie = np.zeros((24, 180, 320, 3), np.uint8)
    # Neutral side padding and a dark right panel like the opening rounds of 2250.
    movie[4:16, 8:166, 14:299] = (70, 80, 40)
    movie[4:16, 8:166, 65:240] = (50, 120, 210)
    event = dict(last=0, stop=len(movie), kind="normal")
    hits = pictures(movie, event)
    assert len(hits) == 1 and 4 <= hits[0] < 16
    movie[:, 8:166, :14] = movie[:, 8:166, 14:15]
    assert not pictures(movie, event)


def test_detailed_choice_panels_survive_resampling():
    from .vision import choice_sequence
    import cv2

    movie = np.zeros((5, 180, 320, 3), np.uint8)
    rng = np.random.default_rng(2250)
    colors = [(10, 30, 170), (200, 190, 50), (20, 150, 20), (190, 10, 210)]
    for i, color in enumerate(colors):
        noise = rng.choice([-60, 60], (79, 142, 1))
        panel = np.clip(noise + color, 0, 255).astype(np.uint8)
        movie[i, 9:167, 15:299] = cv2.resize(
            panel, (284, 158), interpolation=cv2.INTER_NEAREST
        )
        y, x = 9 + i // 2 * 79, 15 + i % 2 * 142
        movie[4, y : y + 79, x : x + 142] = np.roll(panel, 1, axis=1)
    assert choice_sequence(movie, list(range(5))) == list(range(5))
    assert not choice_sequence(movie, [0, 1, 1, 3, 4])
