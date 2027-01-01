"""One laptop coordinates two-way episode sync over an existing SSH connection."""

import argparse
import fcntl
import json
import logging
import threading
from pathlib import Path
import re
import shlex
import subprocess
import sys

from . import sync_store
from .sync_store import Store

ROOT = Path(__file__).resolve().parents[1]
EMPTY = [None, None]


class Peer:
    def __init__(self, host, root, socket=None, port=None):
        if not re.fullmatch(r"[\w][\w.@-]*", host) or not re.fullmatch(
            r"/[\w./-]+", root
        ):
            raise ValueError("Проверьте host и root в peer.json")
        self.host = host
        self.root = root
        self.ssh = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
        ]
        if port is not None:
            if type(port) is not int or not 1 <= port <= 65535:
                raise ValueError("Проверьте порт SSH в peer.json")
            self.ssh.extend(["-p", str(port)])
        if socket:
            self.ssh.extend(
                ["-S", str(Path(socket).expanduser()), "-o", "ProxyCommand=false"]
            )

    def call(self, method, *args):
        # Run the same filesystem checks even before the server code is updated.
        script = (
            Path(sync_store.__file__).read_text()
            + "\nimport sys\nprint(json.dumps(Store(sys.argv[1])."
            + method
            + "(*json.load(sys.stdin))))"
        )
        command = shlex.join(["python3", "-c", script, self.root])
        result = subprocess.run(
            [*self.ssh, self.host, command],
            input=json.dumps(args),
            text=True,
            stdout=subprocess.PIPE,
            timeout=1800,
        )
        if result.returncode:
            raise RuntimeError(f"SSH: {self.host}, {method}, код {result.returncode}")
        return json.loads(result.stdout)

    def transfer(self, local, game, targets, push, before):
        for i, stage in targets:
            local_path = local.paths(game)[i]
            remote_path = Path(self.root) / local_path.relative_to(local.root)
            src, dst = (
                (str(local_path), f"{self.host}:{stage}")
                if push
                else (f"{self.host}:{remote_path}", stage)
            )
            # Reuse unchanged media on the receiving disk without hard links.
            existing = remote_path if push else local_path
            basis = [f"--copy-dest={existing}"] if before[i] else []
            result = subprocess.run(
                [
                    "rsync",
                    "-rtc",
                    "--partial",
                    "--timeout=180",
                    *basis,
                    "-e",
                    shlex.join(self.ssh),
                    src + "/",
                    dst + "/",
                ],
                timeout=7200,
            )
            if result.returncode:
                raise RuntimeError(f"{game}: rsync, код {result.returncode}")


def direction(base, local, remote):
    if local == remote:
        return (
            "equal" if not any(a and not b for a, b in zip(base, local)) else "conflict"
        )
    if any(a and (not b or not c) for a, b, c in zip(base, local, remote)):
        return "conflict"
    if remote == base:
        return "push"
    if local == base:
        return "pull"
    return "conflict"


def synchronize(store, peer, baseline, local, pending, *, game=None, source=None):
    remote, waiting = peer.call("inventory", game)
    conflicts = 0
    changed = 0
    games = set(baseline) | set(local) | set(remote) | set(pending) | set(waiting)
    for g in [game] if game else sorted(games, key=int):
        a, b = local.get(g, EMPTY), remote.get(g, EMPTY)
        action = direction(baseline.get(g, EMPTY), a, b)
        if source and action not in (source, "equal"):
            print(
                f"{g}: конфликт при публикации, обе версии сохранены", file=sys.stderr
            )
            return 1
        if action == "conflict" or a == b == EMPTY:
            if g in local and g not in pending:
                store.mark(g)
            print(f"{g}: конфликт, обе версии сохранены без изменений")
            conflicts += 1
            continue
        if action == "equal" and g not in pending and g not in waiting:
            baseline[g] = a
            continue
        push = action == "push"
        result = a if push else b
        try:
            if action != "equal":
                print(f"{g}: " + ("на сервер" if push else "на ноутбук"), flush=True)
                before = b if push else a
                targets = (
                    peer.call("prepare", g, b, a) if push else store.prepare(g, a, b)
                )
                peer.transfer(store, g, targets, push, before)
                if push:
                    store.check(g, a)
                    peer.call("install", g, before, result)
                else:
                    peer.call("check", g, b)
                    store.install(g, before, result)
                changed += 1
            # Never forget queued work until both copies have been verified.
            peer.call("acknowledge", g, result)
            store.acknowledge(g, result)
            baseline[g] = result
            store.write("baseline.json", baseline)
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"{g}: {exc}. Синхронизация не подтверждена.", file=sys.stderr)
            conflicts += 1
    store.write("baseline.json", baseline)
    print(f"Передано: {changed}. Не завершено: {conflicts}.")
    return int(bool(conflicts))


def sync_publication(root, game, source):
    store = Store(root)
    # Wait behind other publications and manual syncs, then read fresh hashes.
    with (store.sync / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        peer = Peer(**store.read("peer.json"))
        return synchronize(
            store,
            peer,
            store.read("baseline.json"),
            *store.inventory(game),
            game=game,
            source=source,
        )


_active = {}
_guard = threading.Lock()
log = logging.getLogger("uvicorn.error")


def running(game):
    with _guard:
        return game in _active


def after_publish(root, game, source):
    if not (root / ".work/sync/peer.json").is_file():
        return False

    def finish():
        with _guard:
            _active[game] -= 1
            if not _active[game]:
                del _active[game]

    def worker():
        try:
            if sync_publication(root, game, source):
                log.warning("Выпуск %s остаётся в очереди синхронизации", game)
        except Exception:
            log.exception("Выпуск %s опубликован, но не синхронизирован", game)
        finally:
            finish()

    with _guard:
        _active[game] = _active.get(game, 0) + 1
    try:
        threading.Thread(target=worker, daemon=True, name=f"sync-{game}").start()
    except RuntimeError:
        finish()
        log.exception("Не удалось запустить синхронизацию %s", game)
        return False
    return True


def run(store, command):
    store.sync.mkdir(parents=True, exist_ok=True)
    with (store.sync / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        baseline = store.read("baseline.json")
        local, pending = store.inventory()
        if baseline:
            for game in set(local) | set(baseline):
                if local.get(game) != baseline.get(game) and game not in pending:
                    store.mark(game)
                    pending.append(game)
        print(
            "Ожидают синхронизации:",
            ", ".join(sorted(pending, key=int)) or "нет",
            flush=True,
        )
        if not baseline:
            print(
                "Общая версия ещё не установлена. Различающиеся копии не будут заменены."
            )
        if command == "status":
            return 0
        config = store.read("peer.json")
        if not config:
            raise ValueError("Настройте .work/sync/peer.json по README.md")
        return synchronize(store, Peer(**config), baseline, local, pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["sync", "status"], nargs="?", default="sync"
    )
    args = parser.parse_args()
    try:
        return run(Store(ROOT), args.command)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Синхронизация не завершена: {exc}. Очередь сохранена.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
