"""Local single-user annotation studio. python -m gameshows.editor"""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
from dotenv import dotenv_values
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route
from starlette.concurrency import run_in_threadpool
from pydantic import ValidationError

from . import dual, llama_server, sync, sync_store
from .corpus import TOPICS, Classification, Entry, Episode, media_name
from .archive import recording_date
from .dataset import DATA, WORK, inventory, inspect_rows
from .orders import boundary, clean_rows, round_labels, strip_order
from .draft import clip, resolve_authors, topic_name
from .typography import format_row
from .speech import identify, write
from .video import load
from .vision import FPS, auto_frame, trim_picture
from .reading_cues import cached as reading_cues

VIDEO = WORK / "video"
EDITS = WORK / "annotations"
STATIC = Path(__file__).with_name("editor_ui")
LOCK = threading.RLock()
TASKS = {}
DUAL_JOBS = {}
OPEN_LOCKS = None


def pending_marker(game):
    return Path(EDITS).parent / "sync" / "pending" / game


def mark_pending(game):
    sync_store.mark_pending(Path(EDITS).parent / "sync", game)


def open_game(game):
    if OPEN_LOCKS is None:
        return snapshot(game)

    import fcntl

    # Tabs can keep editing after another game is opened. Only process exit
    # guarantees all sessions are gone, so retain each successful open's fd.
    with LOCK:
        path = Path(EDITS).parent / "sync" / "locks" / game
        if path in OPEN_LOCKS:
            return snapshot(game)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a")
        try:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(
                    "Выпуск занят синхронизацией. Попробуйте позже."
                ) from exc
            result = snapshot(game)
        except BaseException:
            handle.close()
            raise
        OPEN_LOCKS[path] = handle
        return result


def files(row):
    for part in ("question", "answer"):
        yield from row[part].get("content", [])
    if voice := row["question"].get("voice"):
        yield voice


def asset(root, name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+\.(?:jpg|jpeg|png|mp3)", name, re.I):
        raise ValueError("Недопустимое имя вложения")
    path = root / name
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Нет файла {name}")
    return path


def calendar():
    return load(Path(__file__).with_name("episode_dates.json"))


def archive_files(archive, dates):
    """Match by broadcast date, using the number within the year on double dates."""
    by_date = {}
    counts = {}
    for game, day in sorted(dates.items(), key=lambda pair: int(pair[0])):
        year = day[:4]
        counts[year] = counts.get(year, 0) + 1
        by_date.setdefault(day, {})[counts[year]] = game
    result = {}
    for path in sorted(archive.rglob("*")):
        if path.suffix.lower() not in {".mp4", ".mkv", ".avi", ".mov", ".ts", ".webm"}:
            continue
        options = by_date.get(recording_date(path))
        if not options:
            continue
        if len(options) == 1:
            game = next(iter(options.values()))
        else:
            number = re.match(r"(\d+)_", path.name)
            game = options.get(int(number[1])) if number else None
        if game and path.is_file():
            result.setdefault(game, str(path.resolve()))
    return result


def catalog():
    """Build the dropdown without waking the external disk."""
    dates = calendar()
    games = {game: dict(day=day) for game, day in dates.items()}
    for game, path in archive_files(DATA.parent / "ArchiveNTV", dates).items():
        games[game]["source"] = path
    manifest = VIDEO / "season_2026.json"
    known = load(manifest) if manifest.exists() else []
    for path in VIDEO.glob("[0-9]*/job.json"):
        known.append(load(path))
    for job in known:
        source = Path(job["source"])
        game = str(job["game"])
        entry = games.setdefault(game, dict(day=job.get("day") or job.get("date")))
        if source.is_relative_to(DATA.parent) and source.is_file():
            entry["source"] = str(source)
    return games


def external_archive():
    drive = os.environ.get("SI_EXTERNAL_DRIVE") or dotenv_values(
        DATA.parent / ".env"
    ).get("SI_EXTERNAL_DRIVE")
    if not drive:
        raise ValueError(
            "Видео в проекте не найдено. Укажите SI_EXTERNAL_DRIVE в .env."
        )
    root = Path(drive).expanduser()
    if not root.is_dir():
        raise ValueError(
            f"Видео в проекте не найдено. Подключите внешний диск {root} и повторите поиск."
        )
    archive = root / "Jeopardy" / "ArchiveNTV"
    if not archive.is_dir():
        raise ValueError(
            f"Внешний диск доступен, но папка архива не найдена: {archive}"
        )
    return archive


def recording(game):
    job = catalog().get(game)
    if not job:
        raise ValueError("Нет выпуска в календаре")
    if job.get("source"):
        return job
    day = job["day"]
    archive = external_archive()
    source = archive_files(archive / day[:4], calendar()).get(game)
    if not source:
        raise ValueError(
            f"Видео выпуска № {game} от {day} не найдено ни в проекте, ни во внешнем архиве {archive}."
        )
    return dict(day=day, source=source, external=True)


def locate(game):
    if (
        dataset_file(game).is_file()
        or (EDITS / game / "state.json").is_file()
        or ready(game)
    ):
        return dict(status="ready")
    try:
        job = recording(game)
    except (ValueError, OSError) as exc:
        return dict(status="missing", info=str(exc))
    place = "Внешний диск" if job.get("external") else "Папка проекта"
    return dict(status="new", info=f"{place} · {Path(job['source']).name}")


def dataset_file(game):
    return DATA / game / "questions.json"


def text_session(game, root):
    """Open an existing episode immediately, with no invented video alignment."""
    rows = load(dataset_file(game))
    Episode.validate_python(rows)
    source = catalog().get(game, {}).get("source")
    video = identify(Path(source)) if source and Path(source).is_file() else {}
    if video:
        video["source_sha256"] = recording_digest(
            Path(source), video["size"], video["mtime"]
        )
    EDITS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=EDITS) as tmp:
        folder = Path(tmp) / game
        pool = folder / "assets"
        pool.mkdir(parents=True)
        items = []
        for i, row in enumerate(rows, 1):
            for name in files(row):
                shutil.copy2(asset(DATA / game, name), pool / name)
            items.append(
                dict(
                    origin=i,
                    row=row,
                    checked=False,
                    start=None,
                    stop=None,
                    voiceStart=None,
                    voiceEnd=None,
                )
            )
        write(
            folder / "meta.json",
            dict(
                **video,
                game=int(game),
                day=rows[0]["air_date"],
                layout="dataset",
                existing=True,
                duration=None,
            ),
        )
        write(folder / "initial.json", items)
        write(folder / "state.json", dict(revision=0, items=items))
        folder.rename(root)


def session_source(game, meta):
    if not meta.get("source"):
        return None
    original = Path(meta["source"])
    if original.is_file() and identify(original).items() <= meta.items():
        return original

    # Older synchronized sessions have no digest in meta.json. Keep the
    # verified binding outside the shared annotation, tied to that exact meta.
    digest = meta.get("source_sha256")
    binding = VIDEO / game / "recording.json"
    if not digest and binding.is_file():
        saved = load(binding)
        if saved["meta"] == meta:
            digest = saved["sha256"]
    if not digest:
        return None
    try:
        source = Path(recording(game)["source"])
        stat = source.stat()
        if (
            stat.st_size == meta["size"]
            and recording_digest(source, stat.st_size, stat.st_mtime_ns) == digest
        ):
            return source
    except (OSError, ValueError):
        pass
    return None


def source_for(game):
    meta_file = EDITS / game / "meta.json"
    meta = load(meta_file) if meta_file.is_file() else None
    job_file = VIDEO / game / "job.json"
    if meta and (meta["layout"] == "dataset" or not job_file.is_file()):
        source = session_source(game, meta)
        if source is None:
            raise ValueError("Не найдена исходная запись для этой разметки.")
        return source
    job = load(job_file)
    source = Path(job["source"])
    identity = identify(source).items()
    if not identity <= job.items():
        raise ValueError("Запись изменилась. Проверьте источник.")
    if meta and not identity <= meta.items() and session_source(game, meta) != source:
        raise ValueError("Выпуск привязан к другой записи")
    return source


def ready(game):
    folder = VIDEO / game
    return (folder / "combined.json").is_file() and (
        (folder / "draft/questions.json").is_file() or (folder / "media.json").is_file()
    )


def video_duration(source):
    return float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(source),
            ]
        )
    )


def create_session(game):
    work = VIDEO / game
    root = EDITS / game
    if root.exists():
        return
    if dataset_file(game).is_file():
        return text_session(game, root)
    if not ready(game):
        raise ValueError("Сначала подготовьте выпуск")
    source = source_for(game)
    job = load(work / "job.json")
    draft = work / "draft"
    schedule = load(work / "schedule.json")
    predictions = load(work / "predictions.json")
    suggestions = {}
    if (work / "suggestions.json").exists():
        saved = load(work / "suggestions.json")
        if saved["schedule"] == schedule:
            suggestions = saved["results"]
    from .dialogue import apply_suggestion

    auto = load(work / "combined.json")
    raw = (
        load(draft / "questions.json") if (draft / "questions.json").exists() else None
    )
    review = (
        load(work / "review.json")
        if (work / "review.json").exists()
        else load(work / "media.json")
    )
    EDITS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=EDITS) as tmp:
        folder = Path(tmp) / game
        baseline = folder / "automatic"
        pool = folder / "assets"
        baseline.mkdir(parents=True)
        pool.mkdir()
        items = []
        evidence = []
        for i, (row, event, record, pred) in enumerate(
            zip(auto, schedule["events"], review, predictions, strict=True), 1
        ):
            if not row["index"] == record["index"] == pred["index"] == i:
                raise ValueError("Нарушен порядок вопросов")
            if raw:
                if raw[i - 1]["index"] != i:
                    raise ValueError("Проверьте порядок медиа")
                for side in ("question", "answer"):
                    for key in ("content", "voice"):
                        if key in raw[i - 1][side]:
                            row[side][key] = raw[i - 1][side][key]
                for name in files(row):
                    shutil.copy2(asset(draft, name), baseline / name)
            suggestion = suggestions.get(str(i))
            apply_suggestion(row, suggestion)
            edited = deepcopy(row)
            for name in files(edited):
                shutil.copy2(asset(baseline, name), pool / name)
            start, stop = event["first"] / FPS, event["stop"] / FPS
            voice = record.get(
                "voice", record if "pictures" in record and "end" in record else {}
            )
            items.append(
                dict(
                    origin=i,
                    row=edited,
                    start=start,
                    stop=stop,
                    checked=False,
                    voiceStart=voice.get("start", start),
                    voiceEnd=voice.get("end", min(start + 10, stop)),
                )
            )
            evidence.append(
                dict(
                    start=start,
                    stop=stop,
                    suggestion=suggestion,
                    dialogue=pred["models"]["combined"]["dialogue"],
                    reading=pred["models"]["combined"]["reading"],
                    hints=pred.get("hints", []),
                    flags=record.get("review", []),
                )
            )
        write(baseline / "questions.json", auto)
        shutil.copy2(work / "schedule.json", baseline / "schedule.json")
        for name in ("review.json", "media.json", "timings.json"):
            if (work / name).is_file():
                shutil.copy2(work / name, baseline / name)
        write(baseline / "evidence.json", evidence)
        shutil.copy2(work / "predictions.json", baseline / "predictions.json")
        duration = video_duration(source)
        write(
            folder / "meta.json",
            dict(
                **job,
                source_sha256=recording_digest(source, job["size"], job["mtime"]),
                duration=duration,
                existing=False,
                layout=schedule.get("layout", "ntv26"),
            ),
        )
        write(folder / "initial.json", items)
        write(folder / "state.json", dict(revision=0, items=items))
        folder.rename(root)


def dataset_version(game):
    """Detect changes to both the transcript and its attachments since opening."""
    folder = DATA / game
    if not dataset_file(game).is_file():
        return None
    if folder.is_symlink():
        raise ValueError("Нельзя заменять ссылку на выпуск")
    stamp = hashlib.sha256()
    for path in sorted(folder.iterdir()):
        info = path.lstat()
        stamp.update(
            repr(
                (
                    path.name,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                )
            ).encode()
        )
    return stamp.hexdigest()


def apply_pending_topics(root):
    """Import an offline pass once, on opening a previously prepared video."""
    pending = root / "pending-topics.json"
    if not pending.is_file():
        return
    proposals = load(pending)
    state = load(root / "state.json")
    initial = load(root / "initial.json")
    changed = False
    for item in state["items"]:
        origin = item["origin"]
        proposal = proposals.get(str(origin))
        if not origin or not proposal:
            continue
        row = item["row"]
        original = initial[origin - 1]["row"]
        if not row.get("topics") and not original.get("topics"):
            Classification.model_validate({"topics": proposal["topics"]})
            row["topics"] = proposal["topics"]
            changed = True
        if proposal.get("topic") and row.get("topic") == original.get("topic"):
            row["topic"] = proposal["topic"]
            changed = True
    if changed:
        state["revision"] += 1
        write(root / "state.json", state)
        mark_pending(root.name)
    pending.rename(root / "applied-topics.json")


def snapshot(game):
    with LOCK:
        create_session(game)
        root = EDITS / game
        meta = load(root / "meta.json")
        if meta["layout"] == "dataset":
            initial = load(root / "initial.json")
            has_video = session_source(game, meta) is not None
            return dict(
                **load(root / "state.json"),
                taxonomy=TOPICS,
                syncPending=pending_marker(game).is_file(),
                datasetVersion=dataset_version(game),
                initial=initial,
                day=meta["day"],
                duration=None,
                existing=True,
                layout="dataset",
                hasVideo=has_video,
                automatic=[item["row"] for item in initial],
                evidence=[],
            )
        if (VIDEO / game / "job.json").is_file():
            source_for(game)
            has_video = True
        else:
            has_video = session_source(game, meta) is not None
        apply_pending_topics(root)
        from .recognition import warnings

        initial = load(root / "initial.json")
        evidence = load(root / "automatic/evidence.json")
        for original, record in zip(initial, evidence, strict=True):
            record["warnings"] = warnings(original["row"], record)
        work = VIDEO / game
        refreshed = {}
        schedule = load(root / "automatic/schedule.json")
        cues = reading_cues(work, schedule)
        for i, e in enumerate(evidence, 1):
            e["readingCue"] = cues.get(str(i))
        matches = (work / "schedule.json").exists() and load(
            work / "schedule.json"
        ) == schedule
        scored_words = []
        if (
            matches
            and (work / "predictions.json").exists()
            and (work / "round-titles.json").exists()
            and (work / "v4_rnnt/words.json").exists()
        ):
            # Re-split even legacy games with no cached dialogue windows.
            from .dialogue import inputs

            cases, scored_words = inputs(work)
        elif matches and (work / "segments.json").exists():
            cases = load(work / "segments.json")
        else:
            cases = []
        if cases:
            titles = round_labels(work)
            for e, case in zip(evidence, cases, strict=True):
                e["window"] = case["window"]
                if (
                    scored_words
                    and case["window"].get("turns")
                    and e.get("suggestion", {})
                    and e["suggestion"].get("evidence")
                ):
                    from .speaker_track import annotate

                    annotate(e["suggestion"], scored_words, case["kind"] == "final")
                if case["window"].get("selection"):
                    e["dialogue"] = case["window"]["dialogue"]["text"]
                    if e.get("suggestion"):
                        event = schedule["events"][case["index"]]
                        topics = titles.get(event["round"], [])
                        suggestion = e["suggestion"]
                        for key in ("answer", "comment"):
                            if suggestion.get(key):
                                suggestion[key] = strip_order(
                                    suggestion[key],
                                    topics,
                                    event["round"],
                                    (
                                        event.get("price")
                                        if event.get("kind") == "normal"
                                        else None
                                    ),
                                )
        if matches and (work / "predictions.json").exists():
            refreshed = {
                c["index"]: c["models"]["combined"]["row"]["question"].get("text")
                for c in load(work / "predictions.json")
            }
        for e, case in zip(
            evidence, load(root / "automatic/predictions.json"), strict=True
        ):
            combined = case["models"]["combined"]["row"]["question"].get("text")
            e["alternatives"] = {}
            latest = refreshed.get(case["index"])
            if latest and latest != combined:
                label = (
                    "Повторное OCR"
                    if case.get("screen")
                    else "Повторное распознавание речи"
                )
                e["alternatives"][label] = latest
            for label, name in [("Whisper", "whisper"), ("GigaAM", "giga")]:
                if name in case["models"]:
                    text = case["models"][name]["row"]["question"].get("text")
                    if text and text != combined:
                        e["alternatives"][label] = text
        return dict(
            **load(root / "state.json"),
            taxonomy=TOPICS,
            syncPending=pending_marker(game).is_file(),
            datasetVersion=dataset_version(game),
            initial=initial,
            day=meta["day"],
            duration=meta["duration"],
            hasVideo=has_video,
            layout=meta["layout"],
            existing=meta["existing"],
            automatic=load(root / "automatic/questions.json"),
            evidence=evidence,
            dual=dual_status(game) if has_video else None,
        )


def validate_item(item, index, meta, root):
    row = item["row"]
    if "comment" in row and not row["comment"].strip():
        del row["comment"]
    question = row["question"]
    if not question.get("text", "").strip():
        question["text"] = ""
    row["air_date"] = meta["day"]
    row["index"] = index
    if meta["layout"] == "dataset":
        if item["start"] is not None or item["stop"] is not None:
            raise ValueError("Нет разметки времени")
    elif not 0 <= item["start"] < item["stop"] <= meta["duration"] + 0.5:
        raise ValueError(f"№ {index} · проверьте начало и конец в видео")
    for name in files(row):
        asset(root / "assets", name)
    if not item["checked"]:
        Classification.model_validate(
            {k: row[k] for k in Classification.model_fields if k in row}
        )
    if item["checked"]:
        if meta["layout"] == "dataset":
            Entry.model_validate(row)
            return
        if "price" in row and row["price"] <= 0:
            raise ValueError(f"№ {index} · стоимость должна быть положительной")
        if any(not a["answer"].strip() for a in row.get("players_answers", [])):
            raise ValueError(f"№ {index} · заполните или удалите пустую попытку")
        if (
            not all(row.get(field) for field in ("topic", "round"))
            or not row["answer"].get("text", "").strip()
        ):
            raise ValueError(f"№ {index} · заполните тему и ответ")
        if row["round"] != "final" and row.get("tag") != "cat" and not row.get("price"):
            raise ValueError(f"№ {index} · укажите стоимость")
        Entry.model_validate(row)


def save(game, data):
    root = EDITS / game
    with LOCK:
        state = load(root / "state.json")
        if state["revision"] != data["revision"]:
            raise ValueError(
                "Версия изменилась в другой вкладке. Скопируйте несохранённый текст и перезагрузите страницу."
            )
        meta = load(root / "meta.json")
        items = data["items"]
        if not items:
            raise ValueError("Нельзя удалить все вопросы")
        origins = [x["origin"] for x in items if x["origin"] is not None]
        limit = len(load(root / "initial.json"))
        if len(set(origins)) != len(origins) or any(
            not 1 <= i <= limit for i in origins
        ):
            raise ValueError("Повтор номера")
        for i, item in enumerate(items, 1):
            validate_item(item, i, meta, root)
        rev = state["revision"] + 1
        write(root / "state.json", dict(revision=rev, items=items))
        mark_pending(game)
        return dict(revision=rev)


def save_classification(game, revision, index, expected=None):
    """Update only the selected record in a published episode."""
    with LOCK:
        root = EDITS / game
        state = load(root / "state.json")
        if state["revision"] != revision or not 1 <= index <= len(state["items"]):
            raise ValueError("Обновите выпуск перед записью разметки")
        row = state["items"][index - 1]["row"]
        path = dataset_file(game)
        if expected is not None and expected != dataset_version(game):
            raise ValueError("Датасет изменился. Обновите страницу перед записью.")
        before = path.read_bytes()
        rows = json.loads(before)
        if index > len(rows):
            raise ValueError("Такого вопроса нет в датасете")
        target = rows[index - 1]

        def identity(record):
            return (
                record["index"],
                record["air_date"],
                record["round"],
                record["topic"],
                record["question"].get("text", "").strip().rstrip("."),
                record["answer"].get("text", "").strip().casefold().rstrip("."),
            )

        if identity(row) != identity(target):
            raise ValueError(
                "Вопрос или ответ отличается от датасета. Сверьте выпуск и порядок вопросов."
            )
        target["is_reliable"] = row.get("is_reliable", True)
        if row.get("topics"):
            target["topics"] = row["topics"]
        else:
            target.pop("topics", None)
        Episode.validate_python(rows)
        backup = (
            root
            / "classification-backups"
            / (str(revision) + "-" + uuid4().hex + ".json")
        )
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(before)
        if path.read_bytes() != before:
            raise ValueError("Файл датасета изменился. Обновите выпуск.")
        write(path, rows)
        mark_pending(game)
        return dict(index=index, datasetVersion=dataset_version(game))


def publish_version(game, version, expected):
    target = DATA / game
    backup = None

    def check_unchanged():
        if target.is_symlink() or expected != dataset_version(game):
            raise ValueError("Датасет изменился во время выгрузки.")

    if target.is_symlink():
        raise ValueError("Нельзя заменять ссылку на выпуск")
    if target.exists():
        if not expected:
            raise ValueError("Выпуск уже есть в dataset_ru. Подтвердите обновление.")
        if expected != dataset_version(game):
            raise ValueError("Датасет изменился. Обновите страницу перед записью.")
        backup = EDITS / game / "published-backups" / f"{version.name}-{uuid4().hex}"
        backup.parent.mkdir(parents=True, exist_ok=True)
    elif expected is not None:
        raise ValueError("Выпуск удалён из датасета. Обновите страницу.")
    with TemporaryDirectory(dir=DATA) as tmp:
        staged = Path(tmp) / game
        shutil.copytree(version / "edited", staged)
        rows = load(staged / "questions.json")
        issues = inspect_rows(game, rows, inventory(staged))
        if any(issue["status"] == "error" for issue in issues):
            raise ValueError("Ошибка проверки выгрузки. Проверьте файлы выпуска.")
        if backup:
            check_unchanged()
            # EDITS may be on another device. Only expose a complete backup.
            with TemporaryDirectory(dir=backup.parent) as tmp_backup:
                copied = Path(tmp_backup) / game
                shutil.copytree(target, copied, symlinks=True)
                check_unchanged()
                copied.rename(backup)
            # Keep the original outside automatic cleanup if restoration fails.
            original = DATA / f".{game}-{uuid4().hex}"
            check_unchanged()
            target.rename(original)
        elif target.exists() or target.is_symlink():
            raise ValueError("Датасет изменился во время выгрузки.")
        try:
            staged.rename(target)
        except BaseException:
            if backup and not target.exists() and not target.is_symlink():
                original.rename(target)
            raise
        if backup:
            shutil.rmtree(original)
    return os.path.relpath(backup, DATA.parent) if backup else None


def export(game, revision, publish=False, expected=None):
    root = EDITS / game
    with LOCK:
        state = load(root / "state.json")
        if state["revision"] != revision:
            raise ValueError("Обновите страницу перед выгрузкой")
        if not all(item["checked"] for item in state["items"]):
            raise ValueError("Сначала проверьте все вопросы")
        version = root / "exports" / str(revision)
        if not version.exists():
            version.parent.mkdir(exist_ok=True)
            with TemporaryDirectory(dir=version.parent) as tmp:
                folder = Path(tmp) / "edited"
                folder.mkdir()
                rows = []
                pairs = []
                for i, item in enumerate(state["items"], 1):
                    row = item["row"]
                    row.setdefault("is_reliable", True)
                    n = 0
                    names = {}
                    for side in ("question", "answer"):
                        content = row[side].get("content", [])
                        for j, old in enumerate(content):
                            n += 1
                            content[j] = media_name(game, i, n, old)
                            names[content[j]] = old
                    if old := row["question"].get("voice"):
                        name = f"{game}_{i}_voice.mp3"
                        row["question"]["voice"] = name
                        names[name] = old
                    for new, old in names.items():
                        shutil.copy2(asset(root / "assets", old), folder / new)
                    rows.append(row)
                    pairs.append(
                        dict(
                            automatic=item["origin"],
                            edited=i,
                            start=item["start"],
                            stop=item["stop"],
                            media=names,
                        )
                    )
                issues = inspect_rows(game, rows, inventory(folder))
                if any(x["status"] == "error" for x in issues):
                    raise ValueError(str(issues[:3]))
                write(folder / "questions.json", rows)
                write(Path(tmp) / "pairs.json", pairs)
                shutil.copy2(root / "state.json", Path(tmp) / "state.json")
                write(Path(tmp) / "issues.json", issues)
                Path(tmp).rename(version)
        backup = publish_version(game, version, expected) if publish else None
        mark_pending(game)
        return dict(
            backup=backup,
            datasetVersion=dataset_version(game),
            path=str(
                (DATA / game if publish else version / "edited").relative_to(
                    DATA.parent
                )
            ),
            issues=load(version / "issues.json"),
        )


def frame_crop(path, layout):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Не удалось прочитать кадр {path.name}")
    return auto_frame(image, layout)


def save_frame(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise ValueError("Не удалось записать кадр")


def legacy_frames(game, names, *, apply=False):
    """Preview old quick captures without writing; apply to new assets only."""
    root = EDITS / game
    layout = load(root / "meta.json")["layout"]
    results = {}
    for name in set(names):
        if not re.fullmatch(r"[a-f0-9]{32}\.jpg", name):
            continue
        path = asset(root / "assets", name)
        info = path.with_suffix(".json")
        if not info.is_file() or info.is_symlink():
            continue
        meta = load(info)
        if (
            meta.get("kind") != "frame"
            or "autoCrop" in meta
            or meta.get("crop") != [0, 0, 1, 1]
        ):
            continue
        result = frame_crop(path, layout)
        if result is None:
            continue
        image, crop = result
        if apply:
            new = path.with_name(uuid4().hex + ".jpg")
            save_frame(new, image)
            write(
                new.with_suffix(".json"),
                dict(meta, crop=crop, autoCrop=True, original=name),
            )
            results[name] = new.name
        else:
            scale = min(1, 300 / image.shape[1], 160 / image.shape[0])
            thumb = cv2.resize(
                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            ok, buf = cv2.imencode(".jpg", thumb)
            if ok:
                results[name] = base64.b64encode(buf).decode("ascii")
    return results


def capture(game, data):
    root = EDITS / game
    source = source_for(game)
    meta = load(root / "meta.json")
    start = float(data["start"])
    duration = meta["duration"]
    if duration is None and data["kind"] == "frame":
        duration = video_duration(source)
    if duration is None or not 0 <= start < duration:
        raise ValueError("Проверьте время")
    name = uuid4().hex
    if data["kind"] == "frame":
        x, y, w, h = map(float, data["crop"])
        if not (
            0 <= x < x + w <= 1.000001
            and 0 <= y < y + h <= 1.000001
            and min(w, h) > 0.02
        ):
            raise ValueError("Проверьте область кадра")
        output = root / "assets" / (name + ".jpg")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "2",
                "-ss",
                str(start),
                "-i",
                str(source),
                "-frames:v",
                "1",
                "-vf",
                f"crop=iw*{w}:ih*{h}:iw*{x}:ih*{y}",
                "-q:v",
                "2",
                str(output),
            ],
            check=True,
        )
        if data.get("autoCrop") and (x, y, w, h) == (0, 0, 1, 1):
            result = frame_crop(output, meta["layout"])
            if result is not None:
                image, (x, y, w, h) = result
                save_frame(output, image)
        elif data.get("trim"):
            left, top, width, height = trim_picture(output)
            x, y, w, h = x + w * left, y + h * top, w * width, h * height
    else:
        end = float(data["end"])
        if not start < end <= min(start + 45, meta["duration"] + 0.1):
            raise ValueError("Длина аудио должна быть от 0 до 45 секунд")
        output = root / "assets" / (name + ".mp3")
        clip(source, output, start, end)
    if not output.exists() or not output.stat().st_size:
        raise ValueError("Не удалось извлечь фрагмент")
    write(
        output.with_suffix(".json"),
        dict(
            kind=data["kind"],
            start=start,
            **(
                dict(crop=[x, y, w, h], autoCrop=bool(data.get("autoCrop")))
                if data["kind"] == "frame"
                else dict(end=end)
            ),
        ),
    )
    return dict(name=output.name)


def player(game):
    source = source_for(game)
    if not (VIDEO / game / "job.json").is_file():
        if source.suffix.lower() == ".mp4":
            return source
        stat = source.stat()
        digest = recording_digest(source, stat.st_size, stat.st_mtime_ns)
        target = VIDEO / game / f"player-{digest}.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        return remux(source, target)
    if dataset_file(game).is_file():
        cached = VIDEO / game / "player.mp4"
        return cached if cached.exists() else source
    if source.suffix.lower() == ".mp4":
        return source
    target = VIDEO / game / "player.mp4"
    return remux(source, target)


def remux(source, target):
    """Use the same MP4 conversion for local and server playback."""
    if not target.exists():
        with LOCK:
            if not target.exists():
                tmp = target.with_suffix(".pending.mp4")
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(source),
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-movflags",
                        "+faststart",
                        str(tmp),
                    ],
                    check=True,
                )
                tmp.replace(target)
    return target


def original_source(game):
    # The preparation worker may not have written job.json yet.
    task = TASKS.get(game)
    if task and task.poll() is None and not (VIDEO / game / "job.json").exists():
        return Path(recording(game)["source"])
    return source_for(game)


@lru_cache(maxsize=128)
def recording_digest(path, size, mtime):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def video_info(game):
    path = original_source(game)
    stat = path.stat()
    return dict(
        sha256=recording_digest(path, stat.st_size, stat.st_mtime_ns),
        size=stat.st_size,
        suffix=path.suffix.lower(),
        day=calendar()[game],
    )


def original(request):
    if request.headers.get("x-editor") != "1":
        return JSONResponse({}, status_code=403)
    try:
        game = str(request.path_params["game"])
        return FileResponse(original_source(game))
    except (ValueError, KeyError, OSError):
        return JSONResponse({}, status_code=404)


def dual_status(game, *, start=False):
    root = EDITS / game
    work = VIDEO / game
    engine = dual.tools()
    if not engine or not (root / "automatic/evidence.json").is_file():
        return None
    with LOCK:
        job = DUAL_JOBS.get(game)
        if job and job["status"] == "busy":
            return job
        try:
            source = source_for(game)
            intervals = dual.windows(load(root / "automatic/schedule.json"))
            results = dual.results(work, root, source, intervals, engine)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return dict(status="error", info=str(exc))
        if results is not None:
            count = sum(len(r["edits"]) for r in results.values())
            return dict(status="ready", info=f"Расхождений: {count}", results=results)
        if not start:
            return job or dict(status="available", info="Второе распознавание речи")
        if any(p.poll() is None for p in TASKS.values()) or any(
            j["status"] == "busy" for j in DUAL_JOBS.values()
        ):
            raise ValueError("Дождитесь окончания обработки другого выпуска")

        def progress(done, total):
            DUAL_JOBS[game] = dict(status="busy", info=f"Whisper · {done} из {total}")

        def run():
            try:
                dual.transcribe(work, source, intervals, engine, progress)
            except Exception as exc:
                dual.log.exception("Ошибка сверки выпуска %s", game)
                with LOCK:
                    DUAL_JOBS[game] = dict(
                        status="error", info=f"Ошибка Whisper: {exc}"
                    )
            else:
                with LOCK:
                    DUAL_JOBS.pop(game, None)

        progress(0, len(intervals))
        try:
            threading.Thread(target=run, name=f"whisper-{game}", daemon=True).start()
        except RuntimeError:
            DUAL_JOBS.pop(game, None)
            raise ValueError("Не удалось запустить сверку")
        return DUAL_JOBS[game]


def prepare(game):
    from .video import process
    from .benchmark import run
    from .lexicon import build
    from .draft import produce

    if dataset_file(game).exists() or (EDITS / game).exists():
        return
    job = recording(game)
    work = VIDEO / game
    source = Path(job["source"])
    process(source, work, int(game), job["day"], visual_only=True)
    idx = VIDEO / "lexicon.sqlite"
    if not idx.exists():
        build(DATA, idx)
    readings = run(work, idx)
    if not (work / "draft/questions.json").exists():
        produce(
            source,
            work,
            int(game),
            job["day"],
            load(work / "schedule.json"),
            readings,
            load(work / "v4_rnnt/words.json"),
            load(work / "pics.json"),
            cues=reading_cues(work, load(work / "schedule.json")),
        )
    from .classify import classify_video
    from .dialogue import prepare as prepare_dialogues

    prepare_dialogues(work)
    classify_video(work, with_dialogue=True)
    player(game)
    if engine := dual.tools():

        def progress(done, total):
            write(
                work / "dialogue-progress.json",
                dict(stage="whisper", index=done, total=total),
            )

        try:
            dual.transcribe(
                work,
                source,
                dual.windows(load(work / "schedule.json")),
                engine,
                progress,
            )
        except Exception:
            # An optional second opinion must never block opening a usable draft.
            dual.log.exception("Whisper не завершил сверку, повторите из редактора")


def start(game):
    with LOCK:
        if dataset_file(game).exists() or ready(game) or (EDITS / game).exists():
            raise ValueError("Выберите необработанную запись")
        recording(game)  # Recheck in case the drive was unplugged after selection.
        if any(p.poll() is None for p in TASKS.values()) or any(
            j["status"] == "busy" for j in DUAL_JOBS.values()
        ):
            raise ValueError("Дождитесь обработки текущей игры")
        work = VIDEO / game
        work.mkdir(parents=True, exist_ok=True)
        with (work / "prepare.log").open("w") as log:
            TASKS[game] = subprocess.Popen(
                [sys.executable, "-u", "-m", "gameshows.editor", "--prepare", game],
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=DATA.parent,
            )
    return dict(started=True)


def games():
    result = []
    for game, job in catalog().items():
        task = TASKS.get(game)
        dataset = dataset_file(game).is_file()
        local = bool(job.get("source") and Path(job["source"]).is_file())
        status = (
            "ready"
            if dataset or (EDITS / game / "state.json").exists() or ready(game)
            else "new" if local else "missing"
        )
        info = ""
        if task:
            if task.poll() is None:
                status = "busy"
                info = "Обработка кадров и речи"
                if (VIDEO / game / "v4_rnnt").exists():
                    info = f'Фрагментов речи · {len(list((VIDEO/game/"v4_rnnt").glob("[0-9]*.json")))}'
                progress = VIDEO / game / "dialogue-progress.json"
                if (
                    progress.exists()
                    and progress.stat().st_mtime_ns
                    >= (VIDEO / game / "segments.json").stat().st_mtime_ns
                ):
                    step = load(progress)
                    stage = {
                        "topics": "Смысловые темы",
                        "whisper": "Сверка Whisper",
                    }.get(step.get("stage"), "Разбор диалогов")
                    info = f"{stage} · {step['index']} из {step['total']}"
            elif task.returncode and status != "ready":
                status = "failed"
                lines = (
                    (VIDEO / game / "prepare.log")
                    .read_text(errors="replace")
                    .splitlines()
                )
                info = lines[-1] if lines else "Ошибка обработки"
        result.append(
            dict(
                game=game,
                day=job["day"],
                status=status,
                info=info,
                dataset=dataset,
                syncPending=pending_marker(game).is_file(),
                video=local,
            )
        )
    return sorted(result, key=lambda v: (v["status"] != "ready", -int(v["game"])))


def dispatch(game, action, data):
    if action == "games":
        return games()
    if not game.isdecimal():
        raise ValueError("Нет выпуска")
    if action in ("dual-start", "dual-status"):
        return dual_status(game, start=action == "dual-start")
    if action == "sync-status":
        return dict(
            syncRunning=sync.running(game), syncPending=pending_marker(game).is_file()
        )
    if action == "video-info":
        return video_info(game)
    if action == "locate":
        return locate(game)
    if action == "open":
        if game in TASKS and TASKS[game].poll() is None:
            raise ValueError("Обработка ещё идёт")
        return open_game(game)
    if action == "analyse":
        from .dialogue import analyse, segment, model_path

        if not (llama_server.port() or model_path().is_file()):
            raise ValueError("Укажите SI_MODEL или SI_LLAMA_PORT.")
        work = VIDEO / game
        source_for(game)
        if not (work / "v4_rnnt/words.json").is_file():
            raise ValueError("Для повторного разбора нужна локальная расшифровка речи.")
        words = load(work / "v4_rnnt/words.json")
        meta = load(EDITS / game / "meta.json")
        segment_start, stop = data["start"], data["stop"]
        if not 0 <= segment_start < stop <= meta["duration"] + 0.5:
            raise ValueError("Проверьте границы вопроса")
        row = data["row"]
        question = row["question"].get("text", "")
        voice = data.get("voice")
        if voice is not None and (
            len(voice) != 2 or not segment_start <= voice[0] < voice[1] <= stop
        ):
            raise ValueError("Проверьте границы чтения")
        from .speaker_track import attach

        schedule = load(EDITS / game / "automatic/schedule.json")
        events = schedule["events"]
        tracked = attach(work, schedule, words)
        idx = next(
            (i for i, e in enumerate(events, 1) if abs(e["stop"] / FPS - stop) < 0.25),
            0,
        )
        cut = boundary(words, events, idx, round_labels(work))
        window = segment(words, segment_start, stop, question, voice, cut=cut)
        case = dict(
            question=question,
            topic=row.get("topic", ""),
            day=meta["day"],
            kind="final" if row.get("round") == "final" else row.get("tag", "normal"),
            window=window,
        )
        try:
            suggestion = analyse(
                work, case, words, mode=data.get("mode", "B"), refresh=True
            )
            if (
                suggestion.get("comment")
                and not tracked
                and (work / "predictions.json").exists()
                and (work / "round-titles.json").exists()
            ):
                from .dialogue import inputs
                from .voices import profile, check_comment

                voices = profile(work, inputs(work)[0])
                if voices:
                    check_comment(*voices, suggestion)
            return dict(window=window, suggestion=suggestion)
        except (ImportError, RuntimeError) as exc:
            raise ValueError(f"Ошибка локальной модели: {exc}") from exc
    if action == "crop-frames":
        return legacy_frames(game, data["names"], apply=True)
    if action == "format":
        previews = legacy_frames(
            game, (name for item in data["items"] for name in files(item["row"]))
        )
        # Preview only. Match by original event even after a manual reorder.
        schedule = EDITS / game / "automatic/schedule.json"
        if not schedule.exists():
            return dict(
                previews=previews,
                rows=clean_rows([format_row(item["row"]) for item in data["items"]]),
            )
        events = load(schedule)["events"]
        rows = [format_row(item["row"], recognized=True) for item in data["items"]]
        matched = [
            events[item["origin"] - 1] if item.get("origin") else {}
            for item in data["items"]
        ]
        titles = VIDEO / game / "round-titles.json"
        if titles.is_file():
            by_round = load(titles)
            for event, row in zip(matched, rows):
                labels = by_round.get(str(event.get("round")), [])
                slot = event.get("row")
                if slot is None or slot >= len(labels) or event.get("kind") == "cat":
                    continue
                label = labels[slot]
                if row.get("topic") == topic_name(label["board"]) and label["title"]:
                    corrected = label["title"]
                    normalized = topic_name(corrected)
                    row["topic"] = (
                        corrected
                        if corrected.lower() == normalized.lower()
                        else normalized
                    )
        resolve_authors(matched, rows, placeholders_only=True)
        return dict(
            rows=clean_rows(rows, round_labels(VIDEO / game)), previews=previews
        )
    if action == "save":
        return save(game, data)
    if action == "capture":
        return capture(game, data)
    if action == "classify":
        return save_classification(
            game, data["revision"], data["index"], data.get("datasetVersion")
        )
    if action == "export":
        return export(
            game,
            data["revision"],
            data.get("publish", False),
            data.get("datasetVersion"),
        )
    if action == "prepare":
        return start(game)
    raise ValueError("Нет операции")


async def api(request):
    if request.headers.get("x-editor") != "1":
        return JSONResponse({}, status_code=403)
    try:
        game = request.path_params["game"]
        action = request.path_params["action"]
        data = await request.json()
        result = await run_in_threadpool(dispatch, game, action, data)
        if (
            action == "export"
            and data.get("publish")
            and request.headers.get("x-local-playback") != "1"
        ):
            result["syncRunning"] = sync.after_publish(DATA.parent, game, "push")
        if action == "open":
            result["syncRunning"] = sync.running(game)
        if (
            action == "open"
            and request.headers.get("x-local-playback") == "1"
            and result.get("hasVideo", True)
        ):
            result["videoInfo"] = await run_in_threadpool(
                video_info, request.path_params["game"]
            )
        return JSONResponse(result)
    except ValidationError as exc:
        msg = exc.errors()[0]
        return JSONResponse(
            dict(error=f"Проверьте поле {msg['loc']} · {msg['msg']}"), status_code=422
        )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        return JSONResponse(dict(error=str(exc)), status_code=400)


def video(request):
    return FileResponse(player(str(request.path_params["game"])))


def media(request):
    p = request.path_params
    if p["folder"] not in ("assets", "automatic"):
        return JSONResponse({}, 404)
    try:
        return FileResponse(
            asset(EDITS / str(p["game"]) / p["folder"], p["name"]),
            headers={"Cache-Control": "no-cache"},
        )
    except ValueError:
        return JSONResponse({}, 404)


def static(request):
    name = request.path_params.get("name", "index.html")
    if name not in ("index.html", "style.css", "app.js"):
        return JSONResponse({}, 404)
    return FileResponse(STATIC / name, headers={"Cache-Control": "no-store"})


app = Starlette(
    routes=[
        Route("/api/{game}/{action}", api, methods=["POST"]),
        Route("/video/{game:int}", video),
        Route("/original/{game:int}", original),
        Route("/media/{game:int}/{folder}/{name}", media),
        Route("/", static),
        Route("/{name}", static),
    ],
    middleware=[
        Middleware(
            TrustedHostMiddleware,
            allowed_hosts=["127.0.0.1", "localhost", "testserver"],
        )
    ],
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--prepare", type=int)
    args = parser.parse_args()
    if args.prepare:
        prepare(str(args.prepare))
    else:
        import uvicorn

        OPEN_LOCKS = {}
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
