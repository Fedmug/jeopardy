"""Filesystem operations shared by the laptop and the SSH peer (stdlib only)."""

import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def mark_pending(sync, game):
    pending = sync / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    with (sync / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (pending / game).touch()


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.parents = [self.root / "dataset_ru", self.root / ".work/annotations"]
        self.sync = self.root / ".work/sync"
        if not all(p.is_dir() for p in self.parents):
            raise ValueError(f"Нет каталогов разметки: {root}")

    def write(self, name, data):
        self.sync.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=self.sync, delete=False) as f:
            json.dump(data, f)
        os.replace(f.name, self.sync / name)

    def read(self, name):
        path = self.sync / name
        return json.loads(path.read_bytes()) if path.exists() else {}

    def paths(self, game):
        if not re.fullmatch("[0-9]+", game):
            raise ValueError(game)
        return [p / game for p in self.parents]

    @staticmethod
    def digest(folder, cache=None):
        if folder.is_symlink():
            raise ValueError(f"Ссылка вместо каталога: {folder}")
        if not folder.exists():
            return None
        if not folder.is_dir():
            raise ValueError(folder)
        # The cache only accelerates discovery. Transfer and installation always
        # use fresh hashes, including every attachment and revision file.
        digest = hashlib.sha256()
        for path in sorted(folder.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Ссылка внутри выпуска: {path}")
            if path.is_dir():
                continue
            if not path.is_file():
                raise ValueError(path)
            key = str(path)
            stamp = path.stat()
            version = [
                stamp.st_ino,
                stamp.st_size,
                stamp.st_mtime_ns,
                stamp.st_ctime_ns,
            ]
            if cache is not None and cache.get(key, [])[:4] == version:
                value = cache[key][4]
            else:
                with path.open("rb") as f:
                    value = hashlib.file_digest(f, "sha256").hexdigest()
                if path.stat().st_ctime_ns != stamp.st_ctime_ns:
                    raise ValueError(f"Файл изменился: {path}")
                if cache is not None:
                    cache[key] = [*version, value]
            digest.update(
                os.fsencode(path.relative_to(folder)) + b"\0" + value.encode()
            )
        return digest.hexdigest()

    def check(self, game, expected):
        if [self.digest(p) for p in self.paths(game)] != expected:
            raise ValueError(f"{game}: данные изменились во время сверки")

    def inventory(self, game=None):
        if game is not None:
            hashes = [self.digest(p) for p in self.paths(game)]
            pending = (self.sync / "pending" / game).is_file()
            return {game: hashes}, [game] if pending else []
        cache = self.read("cache.json")
        games = {
            p.name
            for parent in self.parents
            for p in parent.iterdir()
            if re.fullmatch("[0-9]+", p.name)
        }
        result = {g: [self.digest(p, cache) for p in self.paths(g)] for g in games}
        self.write("cache.json", cache)
        return result, [
            p.name for p in (self.sync / "pending").glob("*") if p.name.isdecimal()
        ]

    def mark(self, game):
        self.paths(game)
        mark_pending(self.sync, game)

    def lock(self, game):
        self.paths(game)
        locks = self.sync / "locks"
        locks.mkdir(parents=True, exist_ok=True)
        f = (locks / game).open("a")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            raise ValueError(f"{game}: выпуск открыт, остановите редактор") from None
        return f

    def acknowledge(self, game, expected):
        # The sending editor may stay open. Never clear a newer save that
        # arrived while we were checking the transferred revision.
        self.paths(game)
        marker = self.sync / "pending" / game

        def generation():
            try:
                return marker.stat().st_ctime_ns
            except FileNotFoundError:
                return None

        token = generation()
        self.check(game, expected)
        with (self.sync / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if token == generation():
                marker.unlink(missing_ok=True)

    def stage(self, game, index, digest):
        folder = self.paths(game)[index]
        # .work can be on a different filesystem from dataset_ru.
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Некорректная контрольная сумма")
        return folder.parent / ".sync" / "incoming" / game / digest

    def prepare(self, game, before, after):
        with self.lock(game):
            self.check(game, before)
            targets = []
            for i, (old, new) in enumerate(zip(before, after, strict=True)):
                if old == new:
                    continue
                if not new:
                    raise ValueError("Удаление выпуска запрещено")
                stage = self.stage(game, i, new)
                if (
                    stage.resolve()
                    != self.parents[i].resolve() / ".sync/incoming" / game / new
                ):
                    raise ValueError(stage)
                stage.mkdir(parents=True, exist_ok=True)
                targets.append((i, str(stage)))
            return targets

    def install(self, game, before, after):
        with self.lock(game):
            changes = []
            for i, dest in enumerate(self.paths(game)):
                if before[i] == after[i]:
                    continue
                stage = self.stage(game, i, after[i])
                required = ("questions.json", "state.json")[i]
                if not after[i] or self.digest(stage) != after[i]:
                    raise ValueError(f"{game}: ошибка проверки копии")
                json.loads((stage / required).read_bytes())
                saved = None
                if before[i]:
                    archive = dest.parent / ".sync/backups" / game
                    archive.mkdir(parents=True, exist_ok=True)
                    saved = Path(tempfile.mkdtemp(dir=archive)) / "original"
                changes.append((dest, stage, saved))
            self.check(game, before)
            # RENAME_EXCHANGE keeps the previous directory available for rollback.
            rename = ctypes.CDLL(None, use_errno=True).renameat2
            installed = []
            try:
                for dest, stage, saved in changes:
                    exists = saved is not None
                    if exists:
                        stage.rename(saved)
                        stage = saved
                    if rename(
                        -100,
                        os.fsencode(stage),
                        -100,
                        os.fsencode(dest),
                        2 if exists else 1,
                    ):
                        raise OSError(ctypes.get_errno(), str(dest))
                    installed.append((dest, stage, exists))
                self.check(game, after)
            except BaseException:
                for dest, stage, exists in reversed(installed):
                    if rename(
                        -100,
                        os.fsencode(dest),
                        -100,
                        os.fsencode(stage),
                        2 if exists else 1,
                    ):
                        raise OSError(ctypes.get_errno(), str(stage))
                raise
