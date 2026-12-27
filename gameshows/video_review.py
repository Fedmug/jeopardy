"""Local review page. All recordings, captions and audio remain on disk."""

from html import escape

LABELS = {
    "voice": "Границы аудио",
    "possible_answer_in_voice": "Возможно, слышен ответ",
    "topic": "Тема",
    "price": "Цена",
    "tag": "Тип вопроса",
    "round": "Раунд",
    "text": "Текст вопроса",
    "question": "Формулировка",
    "answer": "Ответ",
    "media": "Иллюстрации",
    "question_media": "Медиа вопроса",
    "answer_media": "Медиа ответа",
}


def render(work, game, day, rows, items):
    options = "".join(
        f'<option value="{k}">{v}</option>'
        for k, v in LABELS.items()
        if any(k in x["review"] for x in items)
    )
    parts = [
        f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Сверка выпуска {game}</title>
<style>
body{{margin:0 auto;padding:0 4%;max-width:980px;background:#f3f5fa;color:#172238;font:16px/1.5 system-ui}}
header{{position:sticky;top:0;background:#f3f5fa;padding:12px 0;z-index:1}}
article{{margin:0 0 16px;padding:18px;background:white;border-radius:12px;scroll-margin-top:145px}}
select,input{{font:inherit;border:1px solid #a7b5cf;border-radius:6px;padding:5px;max-width:45%}}
h1,h2{{font-size:19px;margin:0 0 10px}}p{{margin:.5em 0}}small{{color:#865119}}
audio{{width:100%;max-width:450px}}img{{width:100%;max-width:330px}}
figure{{margin:4px 14px 4px 0;display:inline-block;vertical-align:top}}
summary{{cursor:pointer;color:#244684}}details{{padding:7px 0}}
</style><header><h1>Своя игра · выпуск {game} · {escape(day)}</h1>
<input type="search" placeholder="Номер или текст" aria-label="Поиск">
<select aria-label="Что проверить"><option value="">Все вопросы</option>{options}</select>
<span id="count"></span></header>
<p>Черновик распознавания. Проверьте формулировки, ответы игроков и начало и конец каждого аудиофрагмента.</p>"""
    ]
    for row, item in zip(rows, items, strict=True):
        i = row["index"]
        flags = " ".join(item["review"])
        sec = int(item["start"])
        topic = escape(row.get("topic", "Тема не распознана"))
        parts.append(
            f"""<article id="q{i}" data-review="{flags}"><h2>№ {i} · {topic} · {row.get("price","—")} · {sec//60:02}:{sec%60:02}</h2>"""
        )
        parts.append(
            "<small>"
            + " · ".join(LABELS.get(k, k) for k in item["review"])
            + "</small>"
        )
        for part, label in [("question", "Вопрос"), ("answer", "Ответ")]:
            text = escape(row[part].get("text", "Требуется сверка"))
            parts.append(f"<p><b>{label}</b> {text}</p>")
            if part == "question" and "voice" in row[part]:
                parts.append(
                    f'<audio preload="none" controls src="draft/{row[part]["voice"]}"></audio>'
                )
            for name in row[part].get("content", []):
                if name.endswith(".mp3"):
                    parts.append(
                        f'<audio preload="none" controls src="draft/{name}"></audio>'
                    )
                    continue
                parts.append(
                    f'<figure><a href="draft/{name}"><img loading="lazy" src="draft/{name}" alt="{label}"></a></figure>'
                )
        ref = item.get("reference")
        if ref:
            parts.append(
                "<details><summary>Ручная запись</summary><p>"
                + escape(ref["question"])
                + "</p><p>"
                + escape(ref["answer"])
                + "</p>"
            )
            for name in ref["pictures"]:
                parts.append(
                    f'<img loading="lazy" alt="Исходная иллюстрация" src="enriched/{escape(name)}">'
                )
            parts.append("</details>")
        parts.append(
            "<details><summary>Распознанные реплики и временные отметки</summary>"
        )
        for key, label in [
            ("prelude", "Выбор темы"),
            ("asr", "Чтение"),
            ("dialogue", "После вопроса"),
        ]:
            parts.append(f"<p><b>{label}</b> {escape(item[key])}</p>")
        if "voice" in item:
            v = item["voice"]
            parts.append(f'<p>{v["start"]}–{v["end"]} с · {escape(v["reading"])}</p>')
        parts.append("</details></article>")
    parts.append("""<script>
const input=document.querySelector('input'), filter=document.querySelector('select');
function refresh(){
 let n=0;
 for(const el of document.querySelectorAll('article')){
 const q=input.value.trim().toLowerCase();
 const match=/^\\d+$/.test(q)?el.id==='q'+q:el.textContent.toLowerCase().includes(q);
 el.hidden=!match || (filter.value && !el.dataset.review.split(' ').includes(filter.value));
 if(!el.hidden)n++;
 }
 document.getElementById('count').textContent=' · '+n;
}
input.oninput=filter.onchange=refresh;refresh();
document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()}),true);
</script></html>""")
    (work / "review.html").write_text("".join(parts), encoding="utf-8")
