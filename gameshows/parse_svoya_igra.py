"""
Parser for "Своя игра" (Russian Jeopardy!) review pages (wiki-style HTML export).

Usage:
    from parse_svoya_igra import parse_svoya_igra
    entries = parse_svoya_igra(html_content, air_date='21-04-2004', index=678)

This writes datasets_ru/{index}/question.json (the full list of entries) and
downloads any referenced audio/images into that same folder, in addition to
returning the entries list.

Design notes / assumptions (the source HTML has no formal schema, so some
editorial conventions were reverse-engineered from the sample page):

* The page is split into an "Участники" (players) section -- ignored -- and a
  "Ход игры" (game play) section that contains one <h3> per round
  ("Первый раунд", "Второй раунд", "Третий раунд", "Финальный раунд").
* Inside a round, each question normally starts with an <h4> heading of the
  form "Topic (price)". Everything up to the next heading/figure belongs to
  that question: first a descriptive paragraph (the question text, optionally
  prefixed with a bold "Кот в мешке." / "Вопрос-аукцион." marker), then a
  paragraph with the game log ("Отвечает X.", "Ответ игрока: ...",
  "Правильный ответ: ...", etc).
* "Кот в мешке" (Cat in the bag) questions are laid out differently: the grid
  slot the player picked is an <h4> that frequently carries no visible
  question text of its own (sometimes just an audio clip), because in the
  actual show the real topic/price/question for a "cat in the bag" pick is
  only revealed *after* selection. That reveal shows up as a <figure> whose
  caption gives the real "Topic (price)", followed by the real question
  text. Both the grid slot's own media (if any) and the reveal image belong
  to that single revealed question, so a heading with no question/answer
  text of its own never produces a standalone entry -- any media it carries
  is folded into the next entry that actually has question/answer content.
* The final round has no <h4> headings; topic comes from a "Тема: X" line,
  price is not fixed (players wager individually) so it is stored as null.
* Every entry's "content" field is a list of filenames (empty list if the
  question has no attached media -- it can contain more than one file, e.g.
  an audio clip plus a reveal image for a "cat in the bag" question).
"""

import argparse
import pickle
import requests
import json
import os
import re
import urllib.parse
import urllib.request

from bs4 import BeautifulSoup, NavigableString, Tag

WIKI_BASE = "https://gameshows.ru"

ROUND_NAME_TO_NUMBER = {
    "Первый раунд": 1,
    "Второй раунд": 2,
    "Синий раунд": 1,
    "Красный раунд": 2,
    "Третий раунд": 3,
    "Финальный раунд": "final",
}

CAT_MARKER = "Кот в мешке"
AUCTION_MARKER = "Вопрос-аукцион"
SVOYA_IGRA_MARKER = "Своя игра"

NBSP = "\xa0"

# Some (mostly older) pages append a subtitle to the round heading, e.g.
# "Финальный раунд «Своя игра»" instead of a plain "Финальный раунд". Match
# on a word boundary right after the known round name instead of requiring
# an exact match, so these variants are still recognized as round headings.
ROUND_HEADING_RE = re.compile(
    r"^(" + "|".join(re.escape(name) for name in ROUND_NAME_TO_NUMBER) + r")\b"
)


def _match_round_heading(heading_text):
    """Return the round number/tag for a heading, or None if it isn't one."""
    m = ROUND_HEADING_RE.match(heading_text)
    if not m:
        return None
    return ROUND_NAME_TO_NUMBER[m.group(1)]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _clean_text(text):
    """Collapse whitespace, normalize non-breaking spaces, strip."""
    if text is None:
        return ""
    text = text.replace(NBSP, " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = text.strip()
    return text


def _parse_price(raw):
    """'1 200' / '1\xa0200' -> 1200 (int). Returns None if not parseable."""
    if raw is None:
        return None
    raw = raw.replace(NBSP, "").replace(" ", "").strip()
    raw = raw.strip("()")
    try:
        return int(raw)
    except ValueError:
        return None


TOPIC_PRICE_RE = re.compile(r"^(.*?)\s*\(([\d\s\xa0]+)\)\s*$")


def _split_topic_price(heading_text):
    """'Чудеса XXI века (400)' -> ('Чудеса XXI века', 400)"""
    heading_text = _clean_text(heading_text)
    m = TOPIC_PRICE_RE.match(heading_text)
    if not m:
        return heading_text, None
    topic = m.group(1).strip()
    price = _parse_price(m.group(2))
    return topic, price


# --------------------------------------------------------------------------
# "Вопросы от…" special topic handling
# --------------------------------------------------------------------------
#
# The "Вопросы от…" ("Questions from...") topic doesn't reveal its actual
# subject in the <h4> heading (it's always literally "Вопросы от…"); instead
# the real subject is announced in an intro sentence like "Вопросы задаёт
# психолог-гипнотерапевт Олеся Фоминых." or "Вопросы по теме «Европа» задаёт
# ...". That sentence should become the entry's topic (not part of the
# question text), and it sometimes precedes a second same-topic/price
# <figure> right before the real question, which would otherwise cause it to
# be mis-parsed as its own bogus, answer-less entry.

QUESTIONS_FROM_PREFIX = "Вопросы от"

# Matches just the leading "Вопросы (по теме «X») задаёт/задают ..." intro
# clause, up to its first sentence-ending punctuation mark, rather than
# requiring the whole line to be the announcer sentence -- the intro
# sentence and the real question are sometimes merged into a single text
# node/line (no <br/> between them), e.g. "Вопросы задаёт кузнец Александр
# Василенков. На гербе этого российского города...". A `$`-anchored
# full-line match would instead force the non-greedy `who` group to swallow
# the entire remaining text, including the real question.
ANNOUNCER_RE = re.compile(
    r"^Вопрос(?:ы)?(?:\s+по\s+теме\s*«(?P<theme>[^»]+)»)?\s+(?:задаёт|задают)\s+(?P<who>.+?)[.!?…]\s*"
)

# Matches a trailing personal name (2-3 capitalized words) at the end of the
# announcer's "who" phrase, e.g. "... Олеся Фоминых" or "... Анастасия
# Чернобровина", so it can be stripped to leave just the profession/role.
_NAME_TAIL_RE = re.compile(r"\s+(?:[А-ЯЁ][а-яё]+\s+){1,2}[А-ЯЁ][а-яё]+\.?$")


def _strip_trailing_name(text):
    return _NAME_TAIL_RE.sub("", text).strip()


def _ru_genitive_word(word):
    """
    Very rough heuristic Russian genitive singular for a single word,
    covering the common noun/adjective endings seen in profession names
    (e.g. "психолог" -> "психолога", "ведущий" -> "ведущего"). Not a full
    morphological analyzer -- good enough for topic-naming purposes only.
    """
    if word.endswith("ий") or word.endswith("ый"):
        return word[:-2] + "его"
    if word.endswith("ой"):
        return word[:-2] + "ого"
    if word.endswith("й"):
        return word[:-1] + "я"
    if word.endswith("ь"):
        return word[:-1] + "я"
    if word.endswith("а"):
        return word[:-1] + "ы"
    if word.endswith("я"):
        return word[:-1] + "и"
    return word + "а"


def _ru_genitive_phrase(phrase):
    """
    Decline just the (possibly hyphenated) head word of `phrase`, leaving
    any trailing dependent words untouched (they're normally already in the
    correct case in the source text, e.g. "программы «Устами младенца»").
    """
    head, _, rest = phrase.partition(" ")
    declined_head = "-".join(_ru_genitive_word(w) for w in head.split("-"))
    return f"{declined_head} {rest}".strip()


def _topic_from_announcer(theme, who):
    """Derive the real topic name from an ANNOUNCER_RE match's groups."""
    if theme:
        return theme.strip()
    profession = _strip_trailing_name(who) or who.strip()
    if re.search(r"географическ", profession, re.IGNORECASE):
        return "Вопросы от РГО"
    return f"Вопросы от {_ru_genitive_phrase(profession)}"


def _filename_from_title(title):
    """'Файл:RU-SI-2004-01-03-2.mp3' -> 'RU-SI-2004-01-03-2.mp3'"""
    if not title:
        return None
    if ":" in title:
        return title.split(":", 1)[1].strip()
    return title.strip()


def _filename_from_href(href):
    """/wiki/%D0%A4%D0%B0%D0%B9%D0%BB:RU-SI-2004-01-03-2.mp3 -> filename"""
    if not href:
        return None
    href = urllib.parse.unquote(href)
    if ":" in href:
        return href.rsplit(":", 1)[1].strip()
    return None


def _original_image_url_from_thumb_src(src):
    """
    Thumbnail src looks like:
      /w/images/thumb/3/39/RU-SI-2004-01-03-6.jpg/200px-RU-SI-2004-01-03-6.jpg
    The full-resolution original lives at:
      /w/images/3/39/RU-SI-2004-01-03-6.jpg
    """
    if not src or "/thumb/" not in src:
        return None
    prefix, _, _rest = src.partition("/thumb/")
    parts = _rest.split("/")
    if len(parts) < 3:
        return None
    dir1, dir2, filename = parts[0], parts[1], parts[2]
    return f"{prefix}/{dir1}/{dir2}/{filename}", filename


def _download_file(url, out_path):
    """Best-effort download; never raises."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
        with open(out_path, "wb") as f:
            f.write(data)
        return True
    except Exception as exc:  # noqa: BLE001 - best effort, log & continue
        print(f"  [warn] could not download {url}: {exc}")
        return False


def _file_path_url(filename):
    """
    MediaWiki's Special:FilePath/<filename> redirects straight to the actual
    file bytes (whether the file lives locally or on Wikimedia Commons), so
    it works uniformly for both images and audio without having to guess
    thumbnail hash-directories or scrape the file description page.
    """
    return f"{WIKI_BASE}/wiki/{urllib.parse.quote('Special:FilePath/' + filename)}"


def _find_file_reference(block_tags):
    """
    Look through a list of tags (the elements between two headings) for an
    inline file reference. Two markup styles are seen in the wild:

    1. A modern embedded player: <audio data-mwtitle="X.mp3"><source src="/w/images/.../X.mp3"></audio>
       The <source src> is a ready-made relative URL for the actual file, so
       we use it directly rather than going through Special:FilePath.
    2. An older plain link: <a title="Файл:X.mp3">Файл:X.mp3</a> (or, for a
       missing/broken file, the same wrapped in a "new"-class link).

    Returns (filename, download_url, matched_tag_for_exclusion) or
    (None, None, None). `matched_tag_for_exclusion` lets the caller drop
    that tag's own label text (e.g. "Файл:X.mp3") from the question body;
    <audio> embeds have no visible text so this is mostly relevant to case 2.
    """
    for tag in block_tags:
        if not isinstance(tag, Tag):
            continue

        audio = tag.find("audio")
        if audio is not None:
            filename = audio.get("data-mwtitle")
            source = audio.find("source")
            src = source.get("src") if source is not None else None
            if not filename and src:
                filename = src.rsplit("/", 1)[-1]
            if filename:
                url = f"{WIKI_BASE}{src}" if src else _file_path_url(filename)
                return filename, url, audio

        for a in tag.find_all("a"):
            title = a.get("title", "")
            if title.startswith("Файл:"):
                filename = _filename_from_title(title)
                # broken/missing file -> no real download target
                if "new" in (a.get("class") or []):
                    return filename, None, a
                return filename, _file_path_url(filename), a
    return None, None, None


def _find_figure_image(figure_tag):
    """Given a <figure> tag, return (filename, download_url)."""
    filename = None
    a = figure_tag.find("a", class_="mw-file-description")
    if a is not None:
        filename = _filename_from_href(a.get("href", ""))
    if not filename:
        img = figure_tag.find("img")
        if img is not None:
            result = _original_image_url_from_thumb_src(img.get("src", ""))
            if result is not None:
                _, filename = result
    if not filename:
        return None, None
    return filename, _file_path_url(filename)


# --------------------------------------------------------------------------
# answer-block parsing (the "Отвечает X. / Ответ игрока: ... / Правильный
# ответ: ..." log that follows every question)
# --------------------------------------------------------------------------

ANSWERS_LINE_RE = re.compile(r"^Ответ игрока:\s*(.+)$")
CORRECT_LINE_RE = re.compile(r"^Правильный ответ:\s*(.+)$")
PLAYER_TURN_RE = re.compile(r"^Отвечает\s+([^\.]+)\.?\s*$")
AUCTION_TURN_RE = re.compile(r"^Играет\s+([^\.]+)\.\s*Ставка.*$")
NO_ANSWER_RE = re.compile(r"^Игрок\s+н[ае]\s+даёт\s+ответа\.?\s*$", re.IGNORECASE)
FINAL_ANSWER_RE = re.compile(r"^Ответ\s+(\S+):\s*(.+)$")
BET_LINE_RE = re.compile(r"^Ставка.*$")

ACCEPTED_NOTE_RE = re.compile(r"\(\s*ответ\s+был\s+принят\s*\)", re.IGNORECASE)


def _normalize_answer(text):
    text = text.strip()
    text = text.strip("«»\"'")
    text = re.sub(r"\s+", " ", text)
    return text.lower()


def _parse_answer_block(lines):
    """
    lines: list of plain-text lines (already split on <br/> and cleaned)
    making up the portion of the block that starts at the first recognized
    marker (Отвечает / Играет / Ответ.../ Правильный ответ / Игрок не даёт...).

    Returns (correct_answer_text, players_answers list of {"answer","correct"})
    """
    raw_entries = []  # list of [given_answer_or_None]
    open_slot = False  # a player is "up" awaiting resolution

    correct_answer_raw = None

    for line in lines:
        line = line.strip()
        if not line:
            continue

        m = FINAL_ANSWER_RE.match(line)
        if m:
            # Final-round style: "Ответ Веры: —"
            given = m.group(2).strip()
            raw_entries.append(given)
            open_slot = False
            continue

        if BET_LINE_RE.match(line) and not AUCTION_TURN_RE.match(line):
            # standalone "Ставка — N." line (final round) -> ignore, no new info
            continue

        m = AUCTION_TURN_RE.match(line)
        if m:
            if open_slot:
                raw_entries.append(None)  # previous player resolved silently
            open_slot = True
            continue

        m = PLAYER_TURN_RE.match(line)
        if m:
            if open_slot:
                raw_entries.append(None)
            open_slot = True
            continue

        m = ANSWERS_LINE_RE.match(line)
        if m:
            raw_entries.append(m.group(1).strip())
            open_slot = False
            continue

        if NO_ANSWER_RE.match(line):
            raw_entries.append("")
            open_slot = False
            continue

        m = CORRECT_LINE_RE.match(line)
        if m:
            correct_answer_raw = m.group(1).strip()
            if open_slot:
                raw_entries.append(None)
                open_slot = False
            continue

        # Unrecognized line (e.g. a "Прим.:" note) -> ignore for structured
        # parsing purposes.

    if open_slot:
        raw_entries.append(None)

    accepted_note = False
    correct_answer_text = correct_answer_raw
    if correct_answer_text is not None and ACCEPTED_NOTE_RE.search(correct_answer_text):
        accepted_note = True
        correct_answer_text = ACCEPTED_NOTE_RE.sub("", correct_answer_text).strip()
        correct_answer_text = re.sub(r"\s+", " ", correct_answer_text)

    players_answers = []
    n = len(raw_entries)
    for i, given in enumerate(raw_entries):
        is_last = i == n - 1
        if given is None:
            # player's turn resolved without an explicit "Ответ игрока" line
            # right before the correct answer was revealed -> they got it.
            final_answer = correct_answer_text or ""
            correct = True
        elif given in ("", "—", "-"):
            final_answer = ""
            correct = False
        else:
            final_answer = given
            correct = False
            if correct_answer_text is not None:
                correct = _normalize_answer(given) == _normalize_answer(correct_answer_text)
            if not correct and accepted_note and is_last:
                correct = True
        players_answers.append({"answer": final_answer, "correct": correct})

    return correct_answer_text, players_answers


# --------------------------------------------------------------------------
# question-text / tag extraction
# --------------------------------------------------------------------------

MARKER_LINE_RES = [
    re.compile(r"^Отвечает\s"),
    re.compile(r"^Играет\s"),
    re.compile(r"^Ответ игрока:"),
    re.compile(r"^Правильный ответ:"),
    re.compile(r"^Игрок\s+н[ае]\s+даёт\s+ответа", re.IGNORECASE),
    re.compile(r"^Ответ\s+\S+:"),
    re.compile(r"^Ставка"),
]


def _is_marker_line(line):
    line = line.strip()
    return any(r.match(line) for r in MARKER_LINE_RES)


# Fallback heuristic used only when the exact topic name isn't known: strip
# up to the first sentence-ending punctuation mark (not just a period, since
# the topic itself can end in "!"/"…", e.g. "Тема: В космос! ...").
TEMA_PREFIX_RE = re.compile(r"^Тема:\s*.+?[.!?…]\s*")


def _strip_tema_prefix(question_text, expected_topic):
    """
    Strip a leading "Тема: <topic>" lead-in from a "Кот в мешке" question's
    text. When the actual (already-known, e.g. from the reveal figure's
    caption) topic name is available, match it exactly rather than
    guessing where the topic name ends and the real question begins --
    guessing by "first sentence-ending punctuation" is wrong whenever the
    topic itself has no punctuation before the real question starts (e.g.
    "Тема: Моря Именно так выглядит...") or the real question's first
    sentence is the only one ending in punctuation (which would otherwise
    swallow the entire question).
    """
    if expected_topic:
        exact_re = re.compile(
            r"^Тема:\s*" + re.escape(expected_topic) + r"\s*[.!?…]*\s*"
        )
        stripped = exact_re.sub("", question_text, count=1)
        if stripped != question_text:
            return stripped.strip()
    return TEMA_PREFIX_RE.sub("", question_text, count=1).strip()


# "Кот в мешке"/"Вопрос-аукцион"/"Своя игра" markers are normally followed by
# optional punctuation (., !, ?, or an ellipsis) before the actual lead-in or
# question text, e.g. "Кот в мешке. Тема: ...", "Кот в мешке! ...".
CAT_MARKER_RE = re.compile(r"^" + re.escape(CAT_MARKER) + r"[.!?…]*\s*")


def _extract_tag_and_strip(question_text, expected_topic=None):
    tag = None
    if CAT_MARKER in question_text:
        tag = "cat"
        question_text = CAT_MARKER_RE.sub("", question_text, count=1)
        question_text = question_text.replace(CAT_MARKER, "")
    elif AUCTION_MARKER in question_text:
        tag = "auction"
        question_text = question_text.replace(AUCTION_MARKER + ".", "")
        question_text = question_text.replace(AUCTION_MARKER, "")
    elif SVOYA_IGRA_MARKER in question_text:
        tag = "svoya_igra"
        question_text = question_text.replace(SVOYA_IGRA_MARKER + ".", "")
        question_text = question_text.replace(SVOYA_IGRA_MARKER, "")
    question_text = re.sub(r"\s+", " ", question_text).strip()
    if tag == "cat":
        # "Кот в мешке" questions restate their (already-captured-in-`topic`)
        # theme inline, e.g. "Тема: Я вам спою. Назовите группу...". Drop
        # that lead-in since it's redundant with the entry's topic field.
        # Prefer stripping the *exact* known topic name (from the reveal
        # figure's caption/heading) rather than guessing where it ends.
        question_text = _strip_tema_prefix(question_text, expected_topic)
    return tag, question_text


# Markers that indicate the start of a new "log" line in the answer block
# (see _parse_answer_block). Used to split a flattened chunk of text further
# wherever one of these starts *mid-line*, not just at its very start.
# Deliberately excludes "Ставка"/"Играет" as split points: "Играет X. Ставка
# — N (ва-банк)." is the normal, intentional single-line format for an
# auction turn, and splitting on "Ставка" there would break it.
_LOG_MARKER_SPLIT_RES = [
    re.compile(r"Отвечает\s"),
    re.compile(r"Ответ игрока:"),
    re.compile(r"Правильный ответ:"),
    re.compile(r"Ответ\s+\S+:"),
    re.compile(r"Игрок\s+н[ае]\s+даёт\s+ответа", re.IGNORECASE),
]


def _split_embedded_log_markers(text):
    """
    Split a flattened chunk of text into multiple lines wherever one of the
    "log" markers ("Отвечает X." / "Ответ игрока: ..." / "Правильный ответ:
    ..." / "Ответ <имя>: ..." / "Игрок не даёт ответа") starts mid-string.

    Some pages omit the <br/> between two such log lines -- e.g. "Ответ
    игрока: X" is directly followed by "Правильный ответ: Y" with only a raw
    "\n" (or nothing at all) in between -- which would otherwise let the
    greedy `.+` in ANSWERS_LINE_RE swallow the correct answer as part of the
    player's own answer text. This only looks for these specific markers
    (not e.g. arbitrary "\n"s from normal question-text line wrapping), so
    it won't split up an unrelated sentence that merely spans multiple
    physical source lines.
    """
    positions = set()
    for pattern in _LOG_MARKER_SPLIT_RES:
        for m in pattern.finditer(text):
            if m.start() > 0:
                positions.add(m.start())
    if not positions:
        return [text]
    pieces = []
    start = 0
    for pos in sorted(positions):
        piece = text[start:pos].strip()
        if piece:
            pieces.append(piece)
        start = pos
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def _block_to_lines(block_tags, skip_tags=()):
    """
    Turn a list of tags (paragraphs etc, with any <figure> already filtered
    out by the caller) into a flat list of plain-text lines, splitting on
    <br/> so the "Отвечает X. / Ответ игрока: ..." log lines are separated.

    Some pages omit the <br/> between two such log lines entirely (e.g.
    "Ответ игрока: X" and "Правильный ответ: Y" end up as one text node,
    sometimes separated only by a raw "\n" in the source markup, sometimes
    not separated at all) -- `_split_embedded_log_markers` recovers the
    intended line boundaries by splitting wherever one of those markers
    starts mid-line.

    `skip_tags`: any text that is a descendant of one of these specific tag
    instances is omitted (used to drop a "Файл:..." link's own label text,
    or an inline "Тема: X" construct's own text, from the question -- neither
    is real question content).
    """
    lines = []
    for tag in block_tags:
        if not isinstance(tag, Tag):
            continue
        # Split on <br> manually to keep line structure.
        current = []
        for child in tag.descendants:
            if isinstance(child, Tag) and child.name == "br":
                lines.extend(_split_embedded_log_markers(_clean_text("".join(current))))
                current = []
            elif isinstance(child, NavigableString):
                if any(skip_tag in child.parents for skip_tag in skip_tags):
                    continue
                # skip text that is itself inside a nested <a>/<i> already
                # captured by parent traversal -- descendants gives us every
                # NavigableString exactly once, so just append.
                current.append(str(child))
        if current:
            lines.extend(_split_embedded_log_markers(_clean_text("".join(current))))
    # drop empties created by stray <br><br>
    return [l for l in lines if l]


def _find_inline_tema_topic(block_tags):
    """
    "Кот в мешке" (and the final round) questions often name their real
    topic via an inline "Тема: <b>X</b>" construct -- typically the whole
    "Тема: X" phrase wrapped in <i>...</i>, with just "X" itself in <b>.
    Extracting X directly from this DOM structure is far more reliable than
    guessing where the topic name ends in the flattened text: in older
    pages the real question sometimes follows *immediately*, with no
    separating space or punctuation at all (e.g. "Тема: Физики и
    лирикиОпасаясь, что ..."), which a text-only heuristic can't
    disambiguate from the topic name itself continuing.

    Returns (topic_text, container_tag) so the caller can exclude the
    container's own text when flattening to plain-text lines, or
    (None, None) if no such construct is found.
    """
    for tag in block_tags:
        if not isinstance(tag, Tag):
            continue
        for b in tag.find_all("b"):
            parent = b.parent
            if parent is None:
                continue
            parent_text = _clean_text(parent.get_text())
            if not parent_text.startswith("Тема:"):
                continue
            b_text = _clean_text(b.get_text())
            candidate = _clean_text(parent_text[len("Тема:"):])
            if b_text and candidate == b_text:
                return b_text, parent
    return None, None


def _build_question_and_answer(block_tags, expected_topic=None):
    """
    block_tags: tags between a heading/figcaption and the next heading/figure
    (paragraphs only, figures handled separately by the caller).

    `expected_topic`: the topic already known for this question (from the
    <h4> heading or reveal-figure caption), used to precisely strip a "Кот в
    мешке" question's redundant "Тема: <topic>" lead-in.

    Returns dict with question, answer, players_answers, tag, content(from
    inline file refs only -- figure-derived content is handled by caller).
    """
    inline_filename, inline_url, file_anchor_tag = _find_file_reference(block_tags)
    inline_tema_topic, tema_container_tag = _find_inline_tema_topic(block_tags)

    skip_tags = [t for t in (file_anchor_tag, tema_container_tag) if t is not None]
    lines = _block_to_lines(block_tags, skip_tags=skip_tags)

    extracted_topic = inline_tema_topic
    tema_re = re.compile(r"^Тема:\s*(.+)$")
    if lines and extracted_topic is None:
        m = tema_re.match(lines[0])
        if m:
            extracted_topic = m.group(1).strip().rstrip(".")
            lines = lines[1:]

    question_from = ""
    if lines:
        # Collapse any embedded newlines/extra whitespace (the source HTML
        # is sometimes manually line-wrapped inside a single text node)
        # before matching, so the announcer sentence is still recognized
        # regardless of how it's wrapped.
        candidate = re.sub(r"\s+", " ", lines[0]).strip()
        # Match only the leading announcer clause, up to its first
        # sentence-ending punctuation, rather than the whole line: the
        # announcer sentence and the real question are sometimes merged
        # into the same line/text node (no <br/> between them), e.g.
        # "Вопросы задаёт кузнец Александр Василенков. На гербе этого
        # российского города...". A `$`-anchored full-line match here
        # instead would force the non-greedy "who" group to swallow the
        # entire remaining text (including the real question) whenever
        # there's no <br/> to stop it at.
        m = ANNOUNCER_RE.match(candidate)
        if m:
            extracted_topic = _topic_from_announcer(m.group("theme"), m.group("who"))
            remainder = candidate[m.end():].strip()
            lines = ([remainder] if remainder else []) + lines[1:]
            # question_from = candidate[: m.end()].strip().rstrip(".")

    split_idx = len(lines)
    for i, line in enumerate(lines):
        if _is_marker_line(line):
            split_idx = i
            break

    question_lines = lines[:split_idx]
    answer_lines = lines[split_idx:]

    question_text = " ".join(question_lines).strip()
    tag, question_text = _extract_tag_and_strip(question_text, expected_topic)

    correct_answer, players_answers = _parse_answer_block(answer_lines)

    # sometimes the correct answer is missing
    # then it coincides with ther last players_answers
    if not correct_answer and players_answers:
        correct_answer = players_answers[-1]["answer"]

    media = [{"filename": inline_filename, "url": inline_url}] if inline_filename else []

    return {
        "question": question_text,
        "answer": correct_answer or "",
        "players_answers": players_answers,
        "tag": tag,
        "media": media,
        "extracted_topic": extracted_topic,
        # "question_from": question_from,
    }

# questions_from = {}

# --------------------------------------------------------------------------
# top level parse
# --------------------------------------------------------------------------

def parse_svoya_igra(html_content, air_date, index, download_content=True):
    """
    Parse a single game's review page HTML, return the list of question
    dicts, AND persist them as JSON to disk.

    Output layout (created at the start of the call):
        datasets_ru/{index}/question.json   <- the full list of entries
        datasets_ru/{index}/<filename>      <- any downloaded audio/images

    `air_date` tags each entry with the game air date. `index` identifies the game
    (e.g. "01-03" for RU-SI-2004-01-03) and is used as the output subfolder
    name.

    Each entry's "content" field is always a list of filenames (empty list
    if the question had no attached media). A single question can have more
    than one file - most commonly a "Кот в мешке" (cat-in-the-bag) question,
    which is laid out across the source HTML as: the grid heading the player
    picked (frequently carrying just an audio clip and no visible question
    text of its own, since the *real* question is revealed after selection),
    followed by a <figure> whose caption gives the actually-revealed topic
    and price, followed by the real question text. Both the grid heading's
    audio and the reveal image belong to that single revealed question, so
    they end up together in one entry's "content" list. Headings with no
    question/answer text of their own never produce a standalone entry --
    any media they carry is folded into the next entry that actually has
    question/answer content.
    """
    soup = BeautifulSoup(html_content, "html.parser")

    output_dir = os.path.join("../dataset_ru", str(index))
    os.makedirs(output_dir, exist_ok=True)

    all_tags = soup.find_all(["h2", "h3", "h4", "p", "ul", "figure"])

    entries = []

    current_round = None
    in_game_section = False

    current_topic = None
    current_price = None
    current_block_tags = []
    have_pending_heading = False
    carried_media = []  # media (audio/images) waiting to attach to the next real entry

    # Once a "Вопросы от…" heading's real topic has been resolved (from its
    # announcer sentence), every other price tier for the same guest reuses
    # the literal "Вопросы от…" heading text without repeating the intro, so
    # remember the resolved name here and reuse it for the rest of the round.
    active_from_topic_name = None
    # True once `active_from_topic_name` was set directly from an explicit
    # reveal figure's caption (e.g. "Вопросы от группы «Самоцветы»") for the
    # current heading, rather than guessed from an announcer sentence in the
    # question text -- takes priority over any (possibly less reliable)
    # topic guess extracted from the block's own text.
    topic_locked_by_figure = False

    # In older (pre-~2005) pages, a "Кот в мешке" reveal figure sometimes
    # appears *before* its own <h4> grid-slot heading (rather than after it,
    # as in newer pages), e.g. a figure captioned "Химия (30)" followed by
    # an unrelated-looking <h4>Театр (30)</h4> -- "Театр" here is just the
    # (irrelevant) grid slot the player picked; "Химия" is the real, revealed
    # topic. Remember such a reveal here so the *next* <h4> heading (if its
    # own price matches) can adopt the revealed topic instead of its own
    # literal heading text.
    pending_cat_reveal = None

    def download_media(media_list):
        filenames = []
        for m in media_list:
            fn = m.get("filename")
            if not fn:
                continue
            filenames.append(fn)
            url = m.get("url")
            if url and download_content:
                _download_file(url, os.path.join(output_dir, fn))
        return filenames

    def flush_current():
        nonlocal carried_media, current_block_tags, have_pending_heading, active_from_topic_name, topic_locked_by_figure, pending_cat_reveal
        if not have_pending_heading:
            return
        if not current_block_tags:
            parsed = {
                "question": "",
                "answer": "",
                "players_answers": [],
                "tag": None,
                "media": [],
                "extracted_topic": None,
                # "question_from": "",
            }
        else:
            parsed = _build_question_and_answer(current_block_tags, current_topic)

        media_list = carried_media + parsed["media"]

        topic = current_topic
        price = current_price
        if topic is not None and topic.startswith(QUESTIONS_FROM_PREFIX):
            if topic_locked_by_figure and active_from_topic_name:
                topic = active_from_topic_name
            elif parsed.get("extracted_topic"):
                topic = parsed["extracted_topic"]
                active_from_topic_name = topic
            elif active_from_topic_name:
                topic = active_from_topic_name
        elif topic is None and parsed.get("extracted_topic"):
            topic = parsed["extracted_topic"]
        elif parsed.get("tag") == "cat" and parsed.get("extracted_topic"):
            # An inline "Тема: <b>X</b>" construct (or, in old pages, a
            # reveal figure) named a real topic that differs from this grid
            # slot's own literal heading text -- trust it over the heading.
            topic = parsed["extracted_topic"]

        if not parsed["question"] and not parsed["answer"]:
            # Nothing substantive for this heading (e.g. a grid slot whose
            # only trace is an audio clip for the cat-in-the-bag question
            # that follows). Don't emit an entry - just carry the media
            # forward so it attaches to the next real question instead.
            carried_media = media_list
            current_block_tags = []
            have_pending_heading = False
            topic_locked_by_figure = False
            return

        content_filenames = download_media(media_list)

        entry = {
            "air_date": air_date,
            "topic": topic,
            "price": price,
            "round": current_round,
            "tag": parsed["tag"],
            "content": content_filenames,
            "question": parsed["question"],
            "answer": parsed["answer"],
            "players_answers": parsed["players_answers"],
        }
        # if parsed.get("question_from"):
        #     questions_from[index] = parsed["question_from"]
        entries.append(entry)

        carried_media = []
        current_block_tags = []
        have_pending_heading = False
        topic_locked_by_figure = False
        # This heading's content was resolved directly (not via an
        # old-style pre-heading reveal awaiting its grid-slot <h4>), so any
        # pending reveal is now stale -- drop it rather than letting it leak
        # into an unrelated later heading.
        pending_cat_reveal = None

    for tag in all_tags:
        if tag.name == "h2":
            heading_text = _clean_text(tag.get_text())
            if heading_text == "Ход игры":
                in_game_section = True
            elif heading_text == "Итог игры":
                flush_current()
                in_game_section = False
                break
            elif in_game_section:
                # Some other h2 (e.g. "Интересный факт", "См. также")
                # showing up after we've already been collecting rounds -
                # the game content is over, flush and stop.
                flush_current()
                in_game_section = False
                break
            continue

        if tag.name == "h3":
            heading_text = _clean_text(tag.get_text())
            round_number = _match_round_heading(heading_text)
            if round_number is None:
                # Not a round boundary - e.g. some pages insert an aside
                # heading like "Общая сумма двух проведённых игр" between
                # the last round's <h3> and its actual paragraphs, or a
                # round summary heading like "Итог раунда". Treat it as
                # noise: don't touch whatever block is currently being
                # collected, and don't require an explicit "Ход игры" h2 to
                # have been seen first (some pages omit it entirely).
                continue
            if not in_game_section:
                in_game_section = True
            flush_current()
            current_round = round_number
            active_from_topic_name = None
            topic_locked_by_figure = False
            pending_cat_reveal = None
            if heading_text.startswith("Финальный раунд"):
                current_topic = None
                current_price = None
                # no <h4> precedes the final round's single question, so
                # start collecting paragraphs for it right away
                have_pending_heading = True
                current_block_tags = []
            continue

        if not in_game_section:
            continue

        if tag.name == "h4":
            heading_text = _clean_text(tag.get_text())
            if heading_text.startswith("Итог раунда"):
                flush_current()  # scoreboard heading, not a question
                continue
            flush_current()
            heading_topic, heading_price = _split_topic_price(heading_text)
            if pending_cat_reveal is not None and pending_cat_reveal["price"] == heading_price:
                # Old-style page layout: a reveal figure naming the real
                # topic appeared *before* this <h4>, which is just the grid
                # slot's own (irrelevant) label -- use the revealed topic
                # instead of the heading's literal text.
                current_topic, current_price = pending_cat_reveal["topic"], heading_price
            else:
                current_topic, current_price = heading_topic, heading_price
            pending_cat_reveal = None
            have_pending_heading = True
            topic_locked_by_figure = False
            continue

        if tag.name == "ul":
            # Either the round's theme list ("Темы:") or a scoreboard list;
            # neither carries question data.
            continue

        if tag.name == "figure":
            figcaption = tag.find("figcaption")
            fc_text = _clean_text(figcaption.get_text()) if figcaption else ""
            fc_topic, fc_price = _split_topic_price(fc_text) if fc_text else (None, None)

            if fc_price is not None:
                same_question_reveal = (
                    current_topic is not None
                    and current_topic.startswith(QUESTIONS_FROM_PREFIX)
                    and fc_topic == current_topic
                    and fc_price == current_price
                )
                if same_question_reveal:
                    # A "Вопросы от…" heading whose real question is
                    # revealed further down: this figure's caption is just
                    # "Вопросы от… (price)" again (same topic/price as the
                    # heading), not an actual new question. If an intro/
                    # announcer paragraph was collected before it (e.g.
                    # "Вопросы по теме «Европа» задаёт..."), extract its
                    # topic hint instead of letting it flush as a bogus,
                    # answer-less entry, and keep collecting the real
                    # question under the same heading.
                    if current_block_tags:
                        parsed = _build_question_and_answer(current_block_tags, current_topic)
                        if not parsed["question"] and not parsed["answer"]:
                            if parsed.get("extracted_topic"):
                                current_topic = parsed["extracted_topic"]
                                active_from_topic_name = current_topic
                            carried_media = carried_media + parsed["media"]
                        else:
                            # Unexpected real content already present -
                            # flush normally rather than silently dropping it.
                            flush_current()
                    current_block_tags = []
                    filename, url = _find_figure_image(tag)
                    if filename:
                        carried_media = carried_media + [{"filename": filename, "url": url}]
                    have_pending_heading = True
                    continue

                # This figure marks the real start of a "Кот в мешке"
                # question: flush (and likely just carry-forward, since it
                # rarely has real text) whatever the current heading had
                # accumulated, then start a new block using the figcaption's
                # topic/price, remembering the reveal image as media that
                # will attach to this new (still-to-come) entry.
                flush_current()
                filename, url = _find_figure_image(tag)
                if filename:
                    carried_media = carried_media + [{"filename": filename, "url": url}]
                current_topic, current_price = fc_topic, fc_price
                current_block_tags = []
                have_pending_heading = True
                # Remember this reveal in case it turns out to be an
                # old-style page where this figure actually precedes its own
                # <h4> grid-slot heading (which would otherwise overwrite
                # `current_topic` with the wrong, literal heading text).
                pending_cat_reveal = {"topic": fc_topic, "price": fc_price}
            elif (
                current_topic is not None
                and current_topic.startswith(QUESTIONS_FROM_PREFIX)
                and fc_text.startswith(QUESTIONS_FROM_PREFIX)
            ):
                # A "Вопросы от…" guest is sometimes introduced by a plain
                # illustrative figure whose caption directly names them
                # (e.g. "Вопросы от группы «Самоцветы»"), with no "(price)"
                # suffix (unlike the "same_question_reveal" case above).
                # That's a more reliable topic name than whatever an
                # announcer sentence in the question text might resolve to
                # (e.g. "Вопросы задают участники группы «Самоцветы»." isn't
                # matched by the singular-guest ANNOUNCER_RE wording), so
                # lock it in for this heading (and the rest of the round).
                current_topic = fc_text
                active_from_topic_name = fc_text
                topic_locked_by_figure = True
            # else: an unrelated illustrative figure (participant photo,
            # studio picture, final scoreboard picture) -> ignore.
            continue

        if tag.name == "p":
            if have_pending_heading:
                current_block_tags.append(tag)
            continue

    # final safety flush (in case "Итог игры" heading was missing)
    flush_current()

    # If media was carried but never attached to any entry (e.g. the source
    # page ended on a bare media reference), attach it to the last entry we
    # produced rather than silently losing it.
    if carried_media and entries:
        extra_filenames = download_media(carried_media)
        entries[-1]["content"].extend(
            fn for fn in extra_filenames if fn not in entries[-1]["content"]
        )
    elif carried_media:
        print(f"  [warn] {len(carried_media)} media file(s) could not be attached to any question")

    out_path = os.path.join(output_dir, "questions.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

    return entries


headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Parse Svoya Igra games from games.json for a numeric key range."
    )
    parser.add_argument("--start", type=int, required=True, help="Start key (inclusive)")
    parser.add_argument("--end", type=int, required=True, help="End key (inclusive)")
    parser.add_argument("--media", action=argparse.BooleanOptionalAction, default=True, help="Download media files")
    args = parser.parse_args(argv)

    if args.start > args.end:
        parser.error("--start must be less than or equal to --end")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    games_path = os.path.join(script_dir, "games.json")
    # dataset_root = os.path.join(os.path.pardir(script_dir), "dataset_ru")

    with open(games_path, "r", encoding="utf-8") as f:
        games = json.load(f)

    selected = []
    for key, game_data in games.items():
        try:
            numeric_key = int(key)
        except (TypeError, ValueError):
            continue

        if args.start <= numeric_key <= args.end:
            # if os.path.exists(os.path.join(dataset_root, key)):
            #     print(f"[{key}] skipping (already exists)")
            #     continue
            review_html = requests.get(game_data['link'], headers=headers, timeout=10).text
            air_date = "-".join(game_data['date'].split('-')[::-1])
            questions = parse_svoya_igra(review_html, air_date, key, args.media)
            print(f"in game {key} parsed {len(questions)} questions")
    # pickle_path = os.path.join(script_dir, "questions_from.pkl")
    # with open(pickle_path, "wb") as f:
    #    pickle.dump(questions_from, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())