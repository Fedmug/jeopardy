"""Compare speech engines, OCR and fusion on a common schedule. No publishing."""

import argparse
from html import escape
import json
from pathlib import Path
import re
from statistics import mean
from .orders import board_labels, before_order
from .typography import format_text
from .captions import consensus, sample
from .dataset import WORK, DATA
from .draft import candidate, clean, similarity, caption, resolve_authors
from .giga import transcribe_giga
from .lexicon import Lexicon, build
from .speech import write, identify
from .vision import FPS, ocr as easy_readings


def load(path):
    return json.loads(path.read_bytes())


def readings(e, frames):
    if "caption" not in e:
        return []
    a, b = e["caption"]
    return [
        frames[str(t)]
        for t in dict.fromkeys(round(a + (b - a) * f) for f in (0.25, 0.5, 0.75))
    ]


def adjudicate(row, item, other):
    # Retain incorrect attempts, even when the host then supplies the answer.
    answer = row["answer"].get("text", "")
    dialogue = item["dialogue"]
    if not answer and other and not row.get("players_answers"):
        answer = other["answer"].get("text", "")
    if not answer:
        match = re.search(
            r"(?:^|\bнет[., ]+)(?:[— ]*это (?:был[аио]? )?|[^.!?]{0,22}называ(?:лся|ется) )([^,.!?]{2,45})[,.!?]",
            dialogue,
            re.I,
        )
        if match:
            answer = match[1]
        else:
            short = re.match(
                r"^([^,.!?]{2,38})[.!? ]+ *(?:дальше|вы правы|принято|играйте|давайте посмотрим)\b",
                dialogue,
                re.I,
            )
            if short:
                answer = short[1]
    if clean(answer) in {"давайте посмотрим", "а"}:
        return ""
    return format_text(answer, spoken_answer=True)


def speech_bounds(event, words, reading):
    """GigaAM often assigns pauses to the preceding word instead of leaving gaps."""
    if not reading:
        return None
    first = event["first"] / FPS
    stop = event["stop"] / FPS
    tokens = reading.split()
    area = [
        w
        for w in words
        if first - (8 if event["kind"] == "final" else 1.5)
        <= (w["start"] + w["end"]) / 2
        < stop - 0.2
    ]
    match = next(
        (
            k
            for k in range(len(area))
            if [w["text"] for w in area[k : k + len(tokens)]] == tokens
        ),
        None,
    )
    if match is None:
        return None
    group = area[match : match + len(tokens)]
    if len(group) < 5:
        return None
    start = 0
    if (
        re.fullmatch(r"[1-9]\d{2,3}[.?!,]?", tokens[0])
        and int(clean(tokens[0])) <= 1500
    ):
        start = 1
    if event["kind"] == "auction":
        for j in range(min(len(group), 5)):
            if (
                tokens[j].endswith(".")
                and group[j]["end"] < event["last"] / FPS
                and j < 3
            ):
                start = j + 1
    directives = {"назовите", "скажите", "уточните", "укажите", "ответьте"}
    end = len(group)
    for k in range(start + 4, len(group)):
        prev = group[k - 1]
        tail = clean(" ".join(tokens[k : k + 8]))
        pause = group[k]["start"] - min(prev["end"], prev["start"] + 0.68)
        if clean(tokens[k]) in directives:
            continue
        attempt = re.match(
            r"(?:ой может быть |ну |пусть будет |может быть |я думаю |скорее всего |возможно |я надеюсь |я вижу |не знаю |кажется )",
            tail,
        )
        verdict = re.search(r"\b(?:верно|правильно|браво|нет|точно)\b", tail)
        left = len(group) - k
        near_verdict = (
            verdict
            and left <= 7
            and not re.search(r"[.!?].+[.!?]", " ".join(tokens[k : k + 4]))
        )
        short_tail = left <= 3 and not group[-1]["text"].endswith("?") and pause > 0.4
        sentence = prev["text"].endswith((".", "?", "!", ":"))
        long_pause = (
            pause > 0.9 and verdict and left <= 5 and not prev["text"].isdigit()
        )
        # A short imperative ("Назовите город") often has no punctuation
        # before the player starts answering.
        prompt = clean(tokens[k - 2]) in directives or clean(tokens[k - 2]) in {
            "этом",
            "этой",
            "этих",
        }
        if (
            prompt
            and pause >= 0.5
            and left <= 5
            and (verdict or tokens[k][:1].isupper() or event["kind"] == "auction")
        ):
            end = k
            break
        if attempt or (sentence and (near_verdict or short_tail)) or long_pause:
            end = k
            break
    if not start and end == len(group):
        return None
    a = max(0, first - (8 if event["kind"] == "final" else 3), group[start]["start"])
    b = min(stop, group[end - 1]["end"], group[end - 1]["start"] + 1.5)
    return dict(start=a, end=b) if a < b <= a + 45 else None


def predict(plan, day, ocr, frames, engines, trace=None):
    # No access to reference texts, manual voice timings or forced alignment.
    cases = []
    labels = board_labels(plan, ocr)
    raw_engines = engines
    for i, e in enumerate(plan["events"], 1):
        engines = {
            key: before_order(words, plan["events"], i, labels)
            for key, words in raw_engines.items()
        }
        variants = readings(e, frames)
        easy = caption(e, ocr)
        if easy:
            variants.append(dict(text=easy, score=0.9))
        outputs = {}
        for name, words in engines.items():
            outputs[name] = candidate(e, words, plan, ocr, day, i)
        _, raw = outputs["giga"]
        best = consensus(variants, raw["asr"], reference=easy)
        updated = ocr
        if best:
            updated = {**ocr, str(sum(e["caption"]) // 2): best}
        bounds = None if best else speech_bounds(e, engines["giga"], raw["asr"])
        row, item = candidate(e, engines["giga"], plan, updated, day, i, bounds)
        cue = None
        if trace is not None:
            from .reading_cues import detect

            cue = detect(e, engines["giga"], item["asr"], bool(best or easy), trace)
            if cue and (cue["shortened"] or cue.get("extended")):
                row, item = candidate(e, engines["giga"], plan, updated, day, i, cue)
        other = outputs.get("whisper", (None, None))[0]
        if other and best:
            other, second = candidate(e, engines["whisper"], plan, updated, day, i)
            outputs["whisper_ocr"] = (other, second)
        elif other:
            outputs["whisper_ocr"] = outputs["whisper"]
        answer = adjudicate(row, item, other)
        if other and "players_answers" not in row and other.get("players_answers"):
            row["players_answers"] = other["players_answers"]
        row["answer"] = dict(text=answer) if answer else {}
        outputs["combined"] = (row, item)
        cases.append(
            dict(
                index=i,
                screen=bool(variants),
                reading_cue=cue,
                variants=variants,
                models={
                    k: dict(row=r, reading=t["asr"], dialogue=t["dialogue"])
                    for k, (r, t) in outputs.items()
                },
            )
        )
    if cases:
        for model in cases[0]["models"]:
            resolve_authors(
                plan["events"], [case["models"][model]["row"] for case in cases]
            )
    return cases


VARIANTS = {
    clean(answer): {clean(x) for x in variants}
    for answer, variants in load(
        Path(__file__).with_name("answer_variants.json")
    ).items()
}

# Reviewed stakes in the broadcast, absent from the curated price field.
CAT_STAKES = {"2264": {5: 500, 28: 500, 30: 1000, 65: 1500, 78: 1500}}


def answer_status(ref, text):
    value = clean(text)
    expected = clean(ref["answer"]["text"])
    if not value:
        return "Нет ответа"
    if value == expected:
        return "Точно"
    if value in VARIANTS.get(expected, ()) or any(
        p["correct"] and clean(p["answer"]) == value
        for p in ref.get("players_answers", [])
    ):
        return "По смыслу"
    return "Расхождение"


def timecode(seconds):
    minutes, tenths = divmod(round(seconds * 10), 600)
    return f"{minutes:02}:{tenths//10:02}.{tenths%10}"


def event_label(game, ref, event, voice):
    index = ref["index"]
    if ref["round"] == "final":
        price = "Финал · индивидуальные ставки"
    elif ref.get("price") is not None:
        price = (
            "Аукцион · номинал " if ref.get("tag") == "auction" else "Стоимость "
        ) + str(ref["price"])
    elif ref.get("tag") == "cat" and index in CAT_STAKES.get(game, {}):
        price = f"Кот в мешке · ставка из эфира {CAT_STAKES[game][index]}"
    else:
        price = "Стоимость неизвестна"
    duration = f'{timecode(event["first"]/FPS)}–{timecode(event["stop"]/FPS)}'
    reading = (
        f' · Чтение {timecode(voice["start"])}–{timecode(voice["end"])}'
        if voice
        else ""
    )
    return f'<p class="timing">{price} · Видео {duration}{reading}</p>'


def wrong_attempts(case, ref):
    groups = []
    for label, row in [("Разметка", ref)] + [
        (METHODS[k], m["row"]) for k, m in case["models"].items()
    ]:
        wrong = [
            escape(p["answer"])
            for p in row.get("players_answers", [])
            if not p["correct"] and p["answer"].strip()
        ]
        if wrong:
            groups.append(f'<li><b>{label}</b> · {" → ".join(wrong)}</li>')
    if not groups:
        return ""
    return (
        '<details class="attempts"><summary>Неверные ответы игроков</summary><ul>'
        + "".join(groups)
        + "</ul></details>"
    )


def score_table(result):
    lines = [
        "<table><thead><tr><th>Метод</th><th>Вопросы<br>точно</th><th>Ответы<br>точно</th><th>Дополнительно<br>по смыслу</th><th>Ответы<br>всего зачтено</th></tr></thead><tbody>"
    ]
    for key in sorted(result, key=lambda k: k != "combined"):
        scores = result[key]
        n = scores["all"]["count"]
        lines.append(
            f'<tr><th>{METHODS[key]}</th><td>{scores["questions_exact"]}/{n}</td><td>{scores["answers_exact"]}/{n}</td><td>+{scores["answers_equivalent"]}</td><td>{scores["answers_accepted"]}/{n}</td></tr>'
        )
    lines.append(
        """</tbody></table>
<p>Точное совпадение допускает различия регистра, пробелов и пунктуации. Буквы «е» и «ё», «и» и «й» различаются.
Дополнительно засчитаны проверенные варианты смысла и принятые в разметке ответы игроков.
Пропуски входят в общее число вопросов.</p>
<p>Время указано в минутах и секундах от начала записи. «Видео» включает выбор вопроса и обсуждение до следующего выбора или конца записи. «Чтение» показывает границы MP3.</p>"""
    )
    return "".join(lines)


def metrics(cases, refs):
    if len(cases) != len(refs) or not cases:
        raise ValueError("Reference length mismatch")
    result = {}
    for name in cases[0]["models"]:
        totals = dict(
            questions_exact=0,
            answers_exact=0,
            answers_equivalent=0,
            players_exact=0,
            answers_present=0,
            dialogue_contains=0,
        )
        scores = []
        for case, ref in zip(cases, refs, strict=True):
            prediction = case["models"][name]
            row = prediction["row"]
            if (row["index"], row["round"], row["air_date"]) != (
                ref["index"],
                ref["round"],
                ref["air_date"],
            ):
                raise ValueError("Reference order mismatch")
            text = row["question"].get("text", "")
            answer = clean(row["answer"].get("text", ""))
            target = clean(ref["answer"]["text"])
            totals["questions_exact"] += clean(text) == clean(ref["question"]["text"])
            status = answer_status(ref, answer)
            totals["answers_exact"] += status == "Точно"
            totals["answers_equivalent"] += status == "По смыслу"
            totals["answers_present"] += bool(answer)
            totals["dialogue_contains"] += (
                f" {target} " in f" {clean(prediction['dialogue'])} "
            )
            totals["players_exact"] += row.get("players_answers", []) == ref.get(
                "players_answers", []
            )
            scores.append(similarity(text, ref["question"]["text"]))
        for key, flag in [("all", None), ("screen", True), ("speech", False)]:
            group = [
                s for c, s in zip(cases, scores) if flag is None or c["screen"] == flag
            ]
            if group:
                totals[key] = dict(count=len(group), similarity=round(mean(group), 4))
        totals["answers_accepted"] = (
            totals["answers_exact"] + totals["answers_equivalent"]
        )
        result[name] = totals
    return result


METHODS = {
    "combined": "Сводный результат",
    "giga": "GigaAM v4",
    "whisper": "Whisper small",
    "whisper_ocr": "Whisper small с уточнённым текстом экрана",
}


def text_pair(row):
    q = row["question"].get("text") or "Не распознан"
    a = row["answer"].get("text") or "Не определён"
    return f"<dl><dt>Вопрос</dt><dd>{escape(q)}</dd><dt>Ответ</dt><dd>{escape(a)}</dd></dl>"


def transcript(name, model):
    engine = "Whisper" if name.startswith("whisper") else "GigaAM"
    reading = escape(model["reading"] or "Нет данных")
    dialogue = escape(model["dialogue"] or "Нет данных")
    return (
        f"<details><summary>Расшифровка речи · {engine}</summary>"
        f"<dl><dt>Чтение вопроса</dt><dd>{reading}</dd>"
        f"<dt>Диалог после вопроса</dt><dd>{dialogue}</dd></dl></details>"
    )


def page(work, rows, refs, result=None):
    result = result or metrics(rows, refs)
    events = load(work / "schedule.json")["events"]
    voices = {}
    for filename in ("media.json", "review.json"):
        if (work / filename).exists():
            voices = {
                x["index"]: x if filename == "media.json" else x.get("voice")
                for x in load(work / filename)
            }
            break
    methods = rows[0]["models"]
    title = f"Сравнение с ручной разметкой · выпуск {escape(work.name)}"
    html = [f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
body{{max-width:1100px;margin:auto;padding:1rem;font:17px/1.5 system-ui;color:#172c40}}
h1{{font-size:1.6rem}}h2{{font-size:1.22rem}}h3{{font-size:1rem;margin:0}}
table{{width:100%;border-collapse:collapse;display:block;overflow:auto}}th,td{{padding:.65rem;text-align:center;border-bottom:1px solid #cad6de}}th:first-child{{text-align:left}}tbody tr:first-child{{background:#eaf2ff;font-weight:bold}}
.timing{{font-variant-numeric:tabular-nums}}.attempts{{background:#fff4e0}}.status{{font-weight:600}}.miss{{color:#a32c15}}
article{{border-top:2px solid #cad6de;margin-top:2rem}}
.pair{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:1rem}}
section,details{{border-radius:8px;padding:1rem;background:#f1f4f8;overflow-wrap:anywhere}}
.manual{{background:#e6f5ee;border-top:4px solid #237255}}
.auto{{background:#eaf2ff;border-top:4px solid #3065aa}}
dt{{font-size:.83rem;color:#45596b;font-weight:600}}dd{{margin:0 0 .7rem}}
dd:last-child{{font-weight:600}}details dd:last-child{{font-weight:400}}
details{{margin-top:.6rem}}summary{{cursor:pointer;font-weight:600}}
section details,details details{{background:#ffffffa6;padding:.6rem}}
figure{{display:inline-block;margin:.6rem .6rem 0 0}}img{{max-width:min(260px,100%)}}
audio{{max-width:100%;vertical-align:middle}}figcaption,small{{color:#42596a}}
</style><h1>{title}</h1>{score_table(result)}
<p>Зелёная колонка показывает ручную разметку из <code>questions.json</code>.
Синяя показывает автоматический вариант для проверки.</p>
<p><b>Сводный результат (combined)</b> использует текст с экрана, если удалось
его прочитать. Программа сравнивает варианты PaddleOCR с нескольких кадров,
учитывает EasyOCR при наличии и сверяет их с речью. Без экранного текста
она использует GigaAM и уточняет границы вопроса по паузам и репликам.</p>
<p>Ответ программа извлекает из диалога GigaAM по репликам игроков и ведущего.
"""]
    if "whisper" in methods:
        html.append(
            "Если GigaAM не выделил попыток игрока, программа также проверяет ответ Whisper. "
        )
    html.append(
        "Словарные подсказки выводятся отдельно. Gemini в расчёте не участвует.</p>"
    )
    if "whisper_ocr" in methods:
        html.append(
            "<p>В базовых вариантах GigaAM и Whisper при наличии текста EasyOCR вопрос берётся с экрана. В варианте whisper_ocr используется тот же уточнённый экранный текст, что и в combined.</p>"
        )
    misses = []
    for case, ref in zip(rows, refs, strict=True):
        answer = case["models"]["combined"]["row"]["answer"].get("text", "")
        if answer_status(ref, answer) == "Расхождение":
            i = case["index"]
            misses.append(
                f'<li><a href="#q{i}">№ {i}</a> · {escape(answer)} → {escape(ref["answer"]["text"])}</li>'
            )
    if misses:
        html.append(
            f'<details class="errors"><summary>Ошибки распознавания ответа · сводный результат ({len(misses)})</summary><p>Распознано → ручная разметка. Пропуски исключены из списка.</p><ul>{"".join(misses)}</ul></details>'
        )
    for c, r, event in zip(rows, refs, events, strict=True):
        combined = c["models"]["combined"]
        status = answer_status(r, combined["row"]["answer"].get("text", ""))
        color = "miss" if status in ("Расхождение", "Нет ответа") else ""
        question_ok = clean(r["question"]["text"]) == clean(
            combined["row"]["question"].get("text", "")
        )
        html.append(
            f'<article id="q{c["index"]}"><h2>№ {c["index"]} · {escape(r["topic"])}</h2>'
            + event_label(work.name, r, event, voices.get(c["index"]))
            + f'<p class="status">Вопрос · {"Точно" if question_ok else "Расхождение"} &nbsp; <span class="{color}">Ответ · {status}</span></p>'
            f'<div class="pair"><section class="manual"><h3>Ручная разметка</h3>{text_pair(r)}</section>'
            f'<section class="auto"><h3>Распознавание · Сводный результат (combined)</h3>'
            f'{text_pair(combined["row"])}{transcript("combined",combined)}</section></div>'
        )
        html.append(wrong_attempts(c, r))
        voice = work / "enriched" / f'{work.name}_{c["index"]}_voice.mp3'
        if voice.is_file():
            html.append(
                f'<p>Чтение в эфире · <audio controls preload="none" src="enriched/{escape(voice.name)}"></audio></p>'
            )
        for part, label in (("question", "К вопросу"), ("answer", "К ответу")):
            for file in r[part].get("content", []):
                if (
                    file.lower().endswith((".jpg", ".jpeg", ".png"))
                    and (work / "enriched" / file).is_file()
                ):
                    html.append(
                        f'<figure><img loading="lazy" alt="{label}" src="enriched/{escape(file)}"><figcaption>{label}</figcaption></figure>'
                    )
        for name, m in c["models"].items():
            if name == "combined":
                continue
            label = escape(METHODS.get(name, name))
            verdict = answer_status(r, m["row"]["answer"].get("text", ""))
            answer = escape(m["row"]["answer"].get("text") or "Не определён")
            html.append(
                f'<details class="method"><summary>Распознавание · {label} ({escape(name)}) · Ответ — {answer} ({verdict})</summary>{text_pair(m["row"])}{transcript(name,m)}</details>'
            )
        html.append(
            "<p><small>Подсказки словаря · "
            + escape(", ".join(c["hints"]) or "—")
            + "</small></p></article>"
        )
    (work / "comparison.html").write_text("\n".join(html) + "</html>")


def run(work, lexicon, device="cpu", threads=2):
    job = load(work / "job.json")
    game = job["game"]
    source = Path(job["source"])
    if not identify(source).items() <= job.items():
        raise ValueError("Recording changed")
    plan = load(work / "schedule.json")
    layout = plan.get("layout", "ntv26" if len(plan.get("rounds", [])) == 3 else None)
    if layout not in ("ntv22", "ntv26"):
        raise ValueError("Unrecognized layout")
    ocr = (
        easy_readings(source, work, plan)
        if layout == "ntv26" and (work / "ocr.json").exists()
        else {}
    )
    engines = {}
    if (work / "words.json").exists():
        if not identify(source).items() <= load(work / "source.json").items():
            raise ValueError("Stale Whisper cache")
        engines["whisper"] = load(work / "words.json")
    engines["giga"] = transcribe_giga(source, work, threads, device)
    if ocr and layout == "ntv26":
        from .topics import round_titles

        ocr = round_titles(source, work, plan, ocr, engines["giga"])
    frames = sample(source, work, plan, layout)
    from .reading_cues import envelope, store
    from .speaker_track import attach

    attach(work, plan, engines["giga"], build=True)
    cases = predict(plan, job["day"], ocr, frames, engines, envelope(source))
    store(
        work,
        plan,
        {str(c["index"]): c["reading_cue"] for c in cases if c["reading_cue"]},
    )
    dictionary = Lexicon(lexicon, job["day"])
    for case in cases:
        row = case["models"]["combined"]["row"]
        case["hints"] = dictionary.hints(row["answer"].get("text", ""))
        case["similar"] = dictionary.similar(row["question"].get("text", ""))
    dictionary.db.close()
    write(work / "predictions.json", cases)
    write(work / "combined.json", [c["models"]["combined"]["row"] for c in cases])
    ref = DATA / str(game) / "questions.json"
    if ref.exists():
        refs = load(ref)
        result = metrics(cases, refs)
        write(work / "comparison.json", result)
        page(work, cases, refs, result)
        print(game, result)
    return ocr


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=int, nargs="+")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    root = WORK / "video"
    index = root / "lexicon.sqlite"
    if args.rebuild or not index.exists():
        build(DATA, index)
    for game in args.games:
        run(root / str(game), index, args.device, args.threads)
