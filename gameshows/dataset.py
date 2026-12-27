"""Offline dataset maintenance. Run with python -m gameshows.dataset --help."""

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from .corpus import Episode, encode, media_name, media_stem, normalize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset_ru"
WORK = ROOT / ".work"
JSON = "questions.json"
FIXES = {
    f"RU-SI-2026-03-14-{n}.png": f"RU-SI-2026-03-14-{n}.{ext}"
    for n, ext in [(7, "jpeg"), (11, "jpg"), (19, "jpeg")]
}


def inventory(folder):
    return {p.name for p in folder.iterdir() if p.is_file() and p.name != JSON}


def inspect_rows(game, rows, files):
    """Structural failures are errors. Editorial decisions are review items."""
    Episode.validate_python(rows)
    issues = []

    def add(i, code, value, status="review"):
        issues.append(dict(game=game, index=i, issue=code, value=value, status=status))

    seen = defaultdict(list)
    topics = defaultdict(list)
    prices = defaultdict(Counter)
    texts = {}
    refs = {}
    for i, e in enumerate(rows, 1):
        q, a = e["question"], e["answer"]
        if e["index"] != i:
            add(i, "index", e["index"], "error")
        if e["round"] != "final" and e.get("tag") != "cat":
            key = e["round"], e["topic"]
            topics[key].append(i)
            if "price" in e:
                seen[key + (e["price"],)].append(i)
                prices[key[0]][e["price"]] += 1
            else:
                add(i, "missing_price", key)
        text = " ".join(q["text"].casefold().split())
        if text:
            if text in texts:
                add(i, "repeated_text", texts[text])
            texts[text] = i
        elif not (q.get("content") or q.get("voice")):
            add(i, "empty_question", "Нет текста и вложений вопроса")
        if re.search(
            r"<[^>]+>|Правильный ответ:|Ответ игрока:|Отвечает\s",
            q["text"] + " " + a["text"],
        ):
            add(i, "possible_markup_or_log", text)
        if any(not p["answer"].strip() for p in e.get("players_answers", [])):
            add(i, "empty_player_answer", e["players_answers"])
        if q.get("content_needs_review"):
            add(i, "media_role", q.get("content", []))
        media = q.get("content", []) + a.get("content", [])
        allowed = {media_stem(game, i, n): n for n in range(1, len(media) + 1)}
        for f in media:
            ordinal = allowed.pop(Path(f).stem, None)
            if ordinal is None or f != media_name(game, i, ordinal, f):
                add(i, "media_name", f, "error")
        if "voice" in q:
            if q["voice"] != f"{game}_{i}_voice.mp3":
                add(i, "voice_name", q["voice"], "error")
            media.append(q["voice"])
        for f in media:
            if f in refs:
                add(i, "repeated_media", f, "error")
            refs[f] = i
            if f not in files:
                add(i, "missing_media", f, "error")
    for f in sorted(files - refs.keys()):
        add(None, "unreferenced", f, "error")
    for key, idx in seen.items():
        if len(idx) > 1:
            add(idx[0], "duplicate_price", dict(key=key, indices=idx))
        rnd, topic, price = key
        counts = prices[rnd]
        if price <= 0 or (
            counts[price] == 1 and len(counts) > 5 and sum(counts.values()) >= 10
        ):
            add(idx[0], "unusual_price", key)
    for key, idx in topics.items():
        if len(idx) > 5:
            add(idx[0], "too_many", dict(key=key, indices=idx))
    return issues


def prepare(folder):
    """Plan all renames before changing any files. Preserve missing references."""
    game = folder.name
    if folder.is_symlink() or (folder / JSON).is_symlink():
        raise ValueError("Use a real episode directory and JSON file")
    raw = (folder / JSON).read_bytes()
    rows = json.loads(raw)
    files = inventory(folder)
    fixes = {}
    if game == "2264":
        for row in rows:
            for part in [row.get("question"), row.get("answer")]:
                if isinstance(part, dict):
                    for j, f in enumerate(part.get("content", [])):
                        if f in FIXES and f not in files and FIXES[f] in files:
                            part["content"][j] = FIXES[f]
                            fixes[f] = FIXES[f]
    names = normalize(rows, game)
    moves = {src: dst for src, dst in names.items() if src != dst}
    if set(moves.values()) & files:
        raise ValueError("Media name collision")
    planned = {moves.get(f, f) for f in files}
    issues = inspect_rows(game, rows, planned)
    return raw, rows, moves, fixes, issues


def migrate(folder, backup, apply):
    raw, rows, moves, fixes, issues = prepare(folder)
    for item in issues:
        if item["status"] == "error" and item["issue"] != "missing_media":
            raise ValueError(str(item))
    data = encode(rows)
    if raw == data and not moves:
        return False, issues
    if backup.exists():
        raise FileExistsError(f"Backup already exists: {backup}")
    if not apply:
        return True, issues
    backup.parent.mkdir(parents=True, exist_ok=True)
    if backup.parent.stat().st_dev != folder.stat().st_dev:
        raise ValueError("Use --work on the dataset filesystem")
    with TemporaryDirectory(dir=backup.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        for src in folder.iterdir():
            if src.name == JSON:
                continue
            if not src.is_file() or src.is_symlink():
                raise ValueError(f"Unexpected path: {src}")
            shutil.copy2(src, stage / moves.get(src.name, src.name))
        (stage / JSON).write_bytes(data)
        if (folder / JSON).read_bytes() != raw or inspect_rows(
            folder.name, json.loads((stage / JSON).read_bytes()), inventory(stage)
        ) != issues:
            raise ValueError("Source changed or staged validation failed")
        manifest = dict(
            renames=moves,
            reference_fixes=fixes,
            missing=sorted(moves.keys() - inventory(folder)),
        )
        (Path(tmp) / "manifest.json").write_bytes(encode(manifest))
        Path(tmp).rename(backup)
    # The complete original stays available even if interrupted between renames.
    try:
        folder.rename(backup / "original")
        (backup / "stage").rename(folder)
    except BaseException:
        if (backup / "original").exists() and not folder.exists():
            (backup / "original").rename(folder)
        if not (backup / "original").exists():
            archive_backup(backup, "aborted")
        raise
    return True, issues


def archive_backup(backup, status):
    backup.rename(backup.with_name(f"{backup.name}.{status}.{backup.stat().st_ino}"))


def rollback(folder, backup):
    """Keep post-migration edits in a separate directory when restoring."""
    original = backup / "original"
    if not original.is_dir():
        raise ValueError("Missing original")
    if folder.exists():
        folder.rename(backup / "migrated")
    try:
        original.rename(folder)
    except BaseException:
        if (backup / "migrated").exists() and not folder.exists():
            (backup / "migrated").rename(folder)
        raise
    archive_backup(backup, "restored")


def report(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_bytes(encode(items))
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["game", "index", "issue", "value", "status"]
        )
        writer.writeheader()
        for item in items:
            writer.writerow(
                {**item, "value": json.dumps(item["value"], ensure_ascii=False)}
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "validate", "migrate", "rollback"])
    parser.add_argument("--game", type=int)
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--work", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command != "migrate" and (args.apply or args.dry_run):
        parser.error("Use --apply/--dry-run only with migrate")
    if args.game is not None and (args.start is not None or args.end is not None):
        parser.error("Use --game or a range")
    if args.work is None:
        args.work = (
            WORK
            if args.root.resolve() == DATA.resolve()
            else args.root.with_name(f".{args.root.name}-work")
        )
    if args.work.resolve().is_relative_to(args.root.resolve()):
        parser.error("--work must be outside --root")
    backups = args.work / "backups"
    undo = args.command == "rollback"
    source = backups if undo else args.root
    if not source.is_dir():
        parser.error(f"Directory not found: {source}")
    games = sorted(
        (
            p.name
            for p in source.iterdir()
            if p.is_dir()
            and p.name.isdecimal()
            and (not undo or (p / "original").exists())
        ),
        key=int,
    )
    items = []
    count = changed = failed = 0
    for game in games:
        if args.game is not None and int(game) != args.game:
            continue
        if args.start is not None and int(game) < args.start:
            continue
        if args.end is not None and int(game) > args.end:
            continue
        folder = args.root / game
        count += 1
        try:
            if undo:
                rollback(folder, backups / game)
                changed += 1
            elif args.command == "migrate":
                modified, issues = migrate(folder, backups / game, args.apply)
                changed += modified
                items.extend(issues)
            elif args.command == "audit":
                raw, rows, moves, fixes, issues = prepare(folder)
                items.extend(issues)
                before = json.loads(raw)
                for i, e in enumerate(before, 1):
                    if "answer" not in e:
                        items.append(
                            dict(
                                game=game,
                                index=i,
                                issue="nested_answer",
                                value="answer",
                                status="fix",
                            )
                        )
                for src, dst in fixes.items():
                    items.append(
                        dict(
                            game=game,
                            index=None,
                            issue="extension",
                            value=[src, dst],
                            status="fix",
                        )
                    )
                for issue in issues:
                    if issue["issue"] == "missing_media":
                        issue["value"] = next(
                            (
                                src
                                for src, dst in moves.items()
                                if dst == issue["value"]
                            ),
                            issue["value"],
                        )
            else:
                items.extend(
                    inspect_rows(
                        game,
                        json.loads((folder / JSON).read_bytes()),
                        inventory(folder),
                    )
                )
        except ValidationError as exc:
            failed += 1
            for error in exc.errors(include_url=False, include_context=False):
                loc = error["loc"]
                position = loc[0] + 1 if loc and isinstance(loc[0], int) else None
                items.append(
                    dict(
                        game=game,
                        index=position,
                        issue="schema",
                        value=error,
                        status="error",
                    )
                )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            failed += 1
            print(game, exc, file=sys.stderr)
            items.append(
                dict(
                    game=game,
                    index=None,
                    issue="blocked",
                    value=str(exc),
                    status="error",
                )
            )
    if not count:
        parser.error("No matching episodes")
    label = args.command if args.command != "migrate" or args.apply else "dry-run"
    if args.game is not None:
        label += f"-{args.game}"
    elif args.start is not None or args.end is not None:
        label += f"-{args.start or 1}-{args.end or 'last'}"
    report(args.work / "reports" / label, items)
    print(
        f"{label}: {count=}, {changed=}, {failed=}", Counter(i["issue"] for i in items)
    )
    return int(
        bool(
            failed
            or (
                args.command == "validate"
                and any(i["status"] == "error" for i in items)
            )
        )
    )


if __name__ == "__main__":
    sys.exit(main())
