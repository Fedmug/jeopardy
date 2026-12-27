"""Find analogues in earlier episodes. Never provide a reference answer as evidence."""

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from rapidfuzz import process, fuzz
from .draft import clean


def _text(field):
    """Older archives store plain strings. Media-only clues may omit text."""
    return field if isinstance(field, str) else (field or {}).get("text") or ""


def build(root, path, excluded=(1928, 2264)):
    tmp = path.with_suffix(".building")
    if tmp.exists():
        tmp.unlink()
    db = sqlite3.connect(tmp)
    db.executescript("""
    CREATE VIRTUAL TABLE clues USING fts5(text,topic,answer UNINDEXED,game UNINDEXED,day UNINDEXED);
    CREATE TABLE terms(key TEXT, spelling TEXT,day TEXT,frequency INTEGER);
    """)
    terms = Counter()
    for file in sorted(root.glob("[0-9]*/questions.json")):
        if not file.parent.name.isdigit():
            continue
        game = int(file.parent.name)
        if game in excluded:
            continue
        for r in json.loads(file.read_bytes()):
            text = _text(r["question"])
            answer = _text(r["answer"])
            date = r["air_date"]
            db.execute(
                "INSERT INTO clues VALUES (?,?,?,?,?)",
                (clean(text), clean(r["topic"]), answer, game, date),
            )
            names = re.findall(r"\b[А-ЯЁ][а-яё-]{2,}(?: [А-ЯЁ][а-яё-]{2,})*", text)
            for name in [answer, r["topic"], *names]:
                if 3 <= len(name) <= 65:
                    terms[name, date] += 1
    db.executemany(
        "INSERT INTO terms VALUES (?,?,?,?)",
        ((clean(t), t, d, n) for (t, d), n in terms.items()),
    )
    db.commit()
    db.close()
    tmp.replace(path)


class Lexicon:
    def __init__(self, path, day):
        self.db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        self.day = day
        self.terms = {}
        for key, spelling in self.db.execute(
            "SELECT key, spelling FROM terms WHERE day < ? GROUP BY key, spelling ORDER BY sum(frequency) DESC",
            (day,),
        ):
            self.terms.setdefault(key, spelling)
        self.morph = None

    def similar(self, text):
        keys = list(dict.fromkeys(s for s in clean(text).split() if len(s) >= 5))[:18]
        if not keys:
            return []
        return [
            dict(game=g, question=q, answer=a)
            for g, q, a in self.db.execute(
                "SELECT game,text,answer FROM clues WHERE clues MATCH ? AND day < ? AND text != ? ORDER BY rank LIMIT 3",
                (" OR ".join(keys), self.day, clean(text)),
            )
        ]

    def hints(self, text):
        key = clean(text)
        if len(key) < 3:
            return []
        result = []
        if " " not in key:
            if self.morph is None:
                import pymorphy3

                self.morph = pymorphy3.MorphAnalyzer()
            for p in self.morph.parse(key)[:3]:
                form = p.normal_form
                if form != key and form in self.terms and p.tag.POS == "NOUN":
                    result.append(self.terms[form])
        matches = process.extract(
            key, self.terms.keys(), scorer=fuzz.ratio, score_cutoff=76, limit=4
        )
        result.extend(self.terms[t] for t, _, _ in matches if t != key)
        return list(dict.fromkeys(result))[:3]
