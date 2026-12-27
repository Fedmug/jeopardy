"""Russian editorial conventions. Raw recognition is kept separately."""

import re
import unicodedata

_STEMS = (
    "перв втор трет четверт пят шест седьм восьм девят десят одиннадцат "
    "двенадцат тринадцат четырнадцат пятнадцат шестнадцат семнадцат "
    "восемнадцат девятнадцат двадцат"
).split()
_NUMBER = (
    r"(?:двадцать )?(?:" + "|".join(_STEMS).replace("четверт", "четв[её]рт") + r")"
    r"(?:ый|ой|ий|ья|ая|ую|ью|ым|им|ом|ем|ему|ому|его|ого|ей|ых|их|ьего|ьем|ьей|ьи|ьим|ьему)"
    r"|\d{1,2}(?:[-‑](?:й|я|го|му|м|ом|ый|ой))?"
)
_RULER = re.compile(
    r"\b((?:п[её]тр|иван|никола|александр|павел|павл|екатерин|елизавет|"
    r"анн|людовик|генрих|георг|карл|филипп|фердинанд|эдвард|эдуард|"
    r"ричард|фридрих|вильгельм|франциск|наполеон|бенедикт|иоанн|леопольд|"
    r"сигизмунд|густав|яков|рамсес|дари|сулейман|мехмед|"
    r"шарль|альфонс|клеопатр|мария|пий)(?:а|я|у|ю|е|ом|ем|ы|и|ой|ей|й)?) "
    rf"({_NUMBER})\b(?!\s+(?:лет|год\w*|руб\w*|дн\w*|раз\w*|января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\b)",
    re.I,
)
_CENTURY = re.compile(
    rf"(?<!\d[.,])\b({_NUMBER})(?:\s*([–—-]|и)\s*({_NUMBER}))? (век(?:а|е|у|ом|ов|ах|ами|ам)?)\b",
    re.I,
)
_INTRO = re.compile(
    r"^(?:ну|давайте|это|похоже на|будет|скорее всего|может быть|возможно|"
    r"наверное|вероятно|по-моему|кажется|мне кажется|"
    r"(?:я )?(?:думаю|полагаю|считаю|надеюсь|предположу|рискну предположить))"
    r"[,.:]?\s+(?:что\s+)?",
    re.I,
)


def roman(token):
    raw = token.lower().replace("ё", "е")
    if raw[0].isdigit():
        n = int(re.match(r"\d+", raw)[0])
    else:
        stem = raw.split()[-1]
        n = max(i for i, s in enumerate(_STEMS, 1) if stem.startswith(s))
        if " " in raw:
            n += 20
    if not 1 <= n <= 39:
        return token
    return (
        "X" * (n // 10)
        + ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")[n % 10]
    )


def century(m):
    span = (" и " if m[2] == "и" else "–") + roman(m[3]) if m[2] else ""
    return roman(m[1]) + span + " " + m[4]


# Only replace confusable letters inside otherwise Cyrillic words.
_HOMOGLYPHS = str.maketrans("ABCEHKMOPTXYacekopxy", "АВСЕНКМОРТХУасекорху")
_WORD = re.compile(r"[a-zA-Zа-яА-ЯёЁ]+")


def cyrillic(text):
    def convert(m):
        token = m[0]
        if not re.search("[А-Яа-яЁё]", token):
            return token
        fixed = token.translate(_HOMOGLYPHS)
        return token if re.search("[A-Za-z]", fixed) else fixed

    if not re.search("[a-zA-Z]", text):
        return text
    return _WORD.sub(convert, text)


def format_quotes(text):
    """Normalize paired quotes by nesting depth, leaving unmatched marks intact."""
    stack = []
    result = list(text)
    for i, ch in enumerate(text):
        if ch not in '«»„“”"':
            continue
        opening = ch in "«„" or (ch == "“" and (not stack or stack[-1][1] != "„"))
        if ch == '"':
            opening = (
                not stack
                or stack[-1][1] != '"'
                or (i > 0 and text[i - 1] in " (:—" and text[i + 1 : i + 2].isalnum())
            )
        if opening:
            stack.append((i, ch))
        elif stack:
            start, mark = stack[-1]
            if (mark, ch) not in {
                ("«", "»"),
                ("„", "“"),
                ("„", "”"),
                ("“", "”"),
                ('"', '"'),
            }:
                continue
            stack.pop()
            result[start], result[i] = ('"', '"') if stack else ("«", "»")
    return "".join(result)


def format_text(text, *, question=False, spoken_answer=False):
    text = re.sub(r"\bсша\b", "США", text, flags=re.I)
    # A pair of OCR border marks can surround the whole caption.
    if question and text.lstrip().startswith("|"):
        text = text.rstrip().removesuffix(" *")
    text = " ".join(cyrillic(unicodedata.normalize("NFC", text)).split()).strip(" |~•")
    if question:
        text = re.sub(r"^(?:[.,:;!?/\\]+\s+|[-–—]\s+)(?=\S)", "", text)
        if not text.endswith(": —") and not re.search(
            r"\b(?:т\. ?[дп]|др|т\. ?е|гг|вв|г|руб|тыс|им|т\. ?к|[А-ЯЁ]\.[А-ЯЁ])\.$",
            text,
        ):
            text = re.sub(r"(?<!\.)\.$|[,;:]+$|\s+[-–—/\\]+$", "", text).rstrip()
    if spoken_answer:
        text = text.strip(" —.,!?")
        while intro := _INTRO.match(text):
            rest = text[intro.end() :].strip()
            if not re.search(r"\w", rest):
                break
            text = rest
    text = format_quotes(text)
    text = re.sub(r"(?<=[\w)»])(?=«)|(?<=»)(?=\w)", " ", text)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r",(?=[^\s\d»])|(?<!\d),(?=\d)", ", ", text)
    text = re.sub(r"(?<=\S)\s+[-–—]\s+(?=\S)", " — ", text)
    text = re.sub(r"(?<=\w)—(?=\w)", " — ", text)
    text = re.sub(r"(?<=\w)\s*[—–]\s*(?=[а-яёА-ЯЁ])", " — ", text)
    text = _CENTURY.sub(century, text)
    text = _RULER.sub(lambda m: m[1] + " " + roman(m[2]), text)
    return re.sub(r'^[«(„\[“"…\s]*[а-яёa-z]', lambda m: m[0].upper(), text, count=1)


_OCR_LETTERS = {**_HOMOGLYPHS, **str.maketrans("dilnrtN", "дилнртН")}
_LATIN = {v: k for k, v in _HOMOGLYPHS.items()}


def clean_recognized_question(text, price=None):
    """Repair mixed OCR tokens while leaving purely Latin words intact."""

    def repair(match):
        token = match[0]
        count = len(re.findall("[а-яА-ЯёЁ]", token))
        if not 0 < count < len(token):
            return token
        latin = token.translate(_LATIN)
        if re.fullmatch("[IVXLCDM]+", latin) or (
            count == 1
            and len(token) >= 3
            and latin.isascii()
            and re.search("[a-zA-Z]", token.translate(_OCR_LETTERS))
        ):
            return latin
        if count * 2 >= len(token):
            fixed = token.translate(_OCR_LETTERS)
            if not re.search("[a-zA-Z]", fixed):
                return fixed
        return token

    # A closing quote after the selected price belongs to the preceding turn.
    # Keep factual openings such as "200 лет назад" even at that price.
    if isinstance(price, int) and price > 0:
        text = re.sub(rf'^\s*{price}\s*["»”’]+[.,:;!?]*\s+(?=\S)', "", text)
    text = _WORD.sub(repair, text)
    return re.sub(
        r"([а-яёА-ЯЁ][,;:]? )([caoy])(?= [а-яёА-ЯЁ])",
        lambda m: m[1] + m[2].translate(_HOMOGLYPHS),
        text,
    )


def format_row(row, *, automatic=False, recognized=False):
    if row.get("topic"):
        row["topic"] = cyrillic(row["topic"])
    if row.get("comment"):
        row["comment"] = format_text(row["comment"])
    for side in ("question", "answer"):
        part = row[side]
        if part.get("text"):
            if (automatic or recognized) and side == "question":
                part["text"] = clean_recognized_question(part["text"], row.get("price"))
            part["text"] = format_text(
                part["text"],
                question=side == "question",
                spoken_answer=automatic and side == "answer",
            )
    for attempt in row.get("players_answers", []):
        attempt["answer"] = format_text(attempt["answer"], spoken_answer=automatic)
    return row
