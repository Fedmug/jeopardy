"""Laptop entry point for a server editor forwarded to localhost:18766."""

import json
import logging
import re
import shutil
import threading
from pathlib import Path

import requests
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

from . import editor, sync
from .archive import recording_date

UPSTREAM = "http://127.0.0.1:18766"
CACHE = editor.WORK / "server-video"
log = logging.getLogger("uvicorn.error")


def request(method, path, **kwargs):
    # Never forward the user's proxy settings, cookies or credentials.
    with requests.Session() as client:
        client.trust_env = False
        return client.request(
            method, UPSTREAM + path, timeout=(4, 180), allow_redirects=False, **kwargs
        )


def candidates(game, info):
    job = editor.VIDEO / game / "job.json"
    if job.exists():
        yield Path(editor.load(job)["source"])
    for root in (
        editor.DATA.parent / "ArchiveNTV",
        editor.DATA.parent / "ArchiveNTV_duplicates",
    ):
        for file in (root / info["day"][:4]).rglob("*"):
            if recording_date(file) == info["day"]:
                yield file
    try:
        external = editor.external_archive()
    except (ValueError, OSError):
        return
    for file in (external / info["day"][:4]).rglob("*"):
        if recording_date(file) == info["day"]:
            yield file


def download(game, info, partial):
    size = info["size"]
    offset = partial.stat().st_size if partial.exists() else 0
    if offset and offset >= size:
        offset = 0
    if shutil.disk_usage(partial.parent).free < size - offset + 1024**3:
        raise OSError("Слишком мало места для видео")
    headers = {"X-Editor": "1", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with request("GET", f"/original/{game}", headers=headers, stream=True) as r:
        if r.status_code == 200:
            offset = 0
        elif r.status_code != 206 or r.headers.get("Content-Range") != (
            f"bytes {offset}-{size - 1}/{size}"
        ):
            raise ValueError(f"Неверный диапазон видео, HTTP {r.status_code}")
        if int(r.headers["Content-Length"]) != size - offset:
            raise ValueError("Размер серверной записи изменился")
        with partial.open("ab" if offset else "wb") as out:
            for block in r.iter_content(512 * 1024):
                out.write(block)


def matches(path, info):
    if not path.is_file():
        return False
    stat = path.stat()
    return (
        stat.st_size == info["size"]
        and editor.recording_digest(path, stat.st_size, stat.st_mtime_ns)
        == info["sha256"]
    )


def local_player(game, info, fetch):
    digest, suffix = info["sha256"], info["suffix"]
    if not re.fullmatch("[a-f0-9]{64}", digest) or not re.fullmatch(
        r"\.[a-z0-9]{2,5}", suffix
    ):
        raise ValueError("Неверные параметры записи")
    folder = CACHE / game
    target = folder / (digest + ".mp4")
    if target.is_file() and (suffix != ".mp4" or matches(target, info)):
        return target
    source = next((p for p in candidates(game, info) if matches(p, info)), None)
    if source and suffix == ".mp4":
        return source
    partial = target.with_suffix(".part")
    if not source and not fetch:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    if not source:
        if not matches(partial, info):
            download(game, info, partial)
        if not matches(partial, info):
            partial.unlink()
            raise ValueError("Контрольная сумма загрузки не совпала")
        if suffix == ".mp4":
            partial.replace(target)
            return target
        source = partial
    editor.remux(source, target)
    partial.unlink(missing_ok=True)
    return target


class Playback:
    def __init__(self):
        self.lock = threading.Lock()
        self.pending = set()
        self.ready = {}
        self.open_digest = {}

    def start(self, game):
        with self.lock:
            if game in self.pending:
                return
            self.pending.add(game)
        threading.Thread(target=self.prefetch, args=(game,), daemon=True).start()

    def prefetch(self, game):
        try:
            result = request(
                "POST", f"/api/{game}/video-info", headers={"X-Editor": "1"}, json={}
            )
            result.raise_for_status()
            info = result.json()
            path = local_player(game, info, True)
            with self.lock:
                if self.open_digest.get(game) == info["sha256"]:
                    self.ready[game] = path
            log.info("Видео %s готово на ноутбуке: %s", game, path)
        except Exception:
            log.exception(
                "Не удалось сохранить видео %s. Доступен серверный плеер", game
            )
        finally:
            with self.lock:
                self.pending.discard(game)

    def opened(self, game, info):
        with self.lock:
            self.ready.pop(game, None)
            self.open_digest[game] = info["sha256"] if info else None
            if not info or game in self.pending:
                return
        try:
            path = local_player(game, info, False)
            if path:
                self.ready[game] = path
            elif (CACHE / game / (info["sha256"] + ".part")).exists():
                self.start(game)
        except Exception:
            log.exception("Не удалось открыть локальную запись %s", game)


playback = Playback()


def forward(game, action, body):
    try:
        r = request(
            "POST",
            f"/api/{game}/{action}",
            data=body,
            headers={
                "Content-Type": "application/json",
                "X-Editor": "1",
                "X-Local-Playback": "1",
            },
        )
        if r.ok and action == "prepare" and r.json().get("started"):
            playback.start(game)
        if r.ok and action == "export" and json.loads(body).get("publish"):
            return JSONResponse(
                dict(
                    r.json(),
                    syncRunning=sync.after_publish(editor.DATA.parent, game, "pull"),
                )
            )
        if r.ok and action in ("open", "sync-status"):
            result = r.json()
            if action == "open":
                playback.opened(game, result.get("videoInfo"))
            return JSONResponse(dict(result, syncRunning=sync.running(game)))
        return Response(
            r.content, r.status_code, media_type=r.headers.get("Content-Type")
        )
    except requests.RequestException:
        return JSONResponse(
            {"error": "Нет связи с серверным редактором. Проверьте SSH-туннель."},
            status_code=502,
        )


async def api(req):
    if req.headers.get("x-editor") != "1":
        return JSONResponse({}, status_code=403)
    game = str(req.path_params["game"])
    return await run_in_threadpool(
        forward, game, req.path_params["action"], await req.body()
    )


def media(req):
    return RedirectResponse(UPSTREAM + req.url.path)


def video(req):
    path = playback.ready.get(str(req.path_params["game"]))
    if path and path.is_file():
        return FileResponse(
            path, media_type="video/mp4", headers={"Cache-Control": "no-store"}
        )
    return media(req)


app = Starlette(
    routes=[
        Route("/api/{game:int}/{action}", api, methods=["POST"]),
        Route("/video/{game:int}", video),
        Route("/media/{game:int}/{folder}/{name}", media),
        Route("/", editor.static),
        Route("/{name}", editor.static),
    ],
    middleware=[
        Middleware(
            TrustedHostMiddleware,
            allowed_hosts=["127.0.0.1", "localhost", "testserver"],
        )
    ],
)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=18765, access_log=False)
