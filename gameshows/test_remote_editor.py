import hashlib
from pathlib import Path
import shutil
import socket
import subprocess
import threading
from unittest.mock import Mock

import pytest
import requests
from starlette.testclient import TestClient

from . import editor, remote_editor as remote


@pytest.fixture
def recording(tmp_path, monkeypatch):
    monkeypatch.setattr(editor, "DATA", tmp_path / "dataset_ru")
    monkeypatch.setattr(editor, "VIDEO", tmp_path / "video")
    monkeypatch.setattr(editor, "EDITS", tmp_path / "edits")
    monkeypatch.setattr(editor, "calendar", lambda: {"42": "2025-01-19"})
    monkeypatch.setenv("SI_EXTERNAL_DRIVE", str(tmp_path / "external"))
    monkeypatch.setattr(remote, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(remote, "playback", remote.Playback())
    source = tmp_path / "server.mp4"
    source.write_bytes(b"abcdef")
    monkeypatch.setattr(editor, "source_for", lambda game: source)
    return editor.video_info("42")


@pytest.fixture
def sockets():
    try:
        a, b = socket.socketpair()
        with a, b:
            a.send(b"1")
    except PermissionError:
        pytest.skip("TestClient requires a writable socket pair")


def test_original_requires_editor_and_supports_ranges(recording, sockets):
    with TestClient(editor.app) as server:
        assert server.get("/original/42").status_code == 403
        response = server.get(
            "/original/42", headers={"X-Editor": "1", "Range": "bytes=2-"}
        )
        assert response.status_code == 206
        assert response.content == b"cdef"
        assert recording["sha256"] == hashlib.sha256(b"abcdef").hexdigest()


def test_matching_local_copy_only(tmp_path, recording, monkeypatch):
    monkeypatch.setattr(
        remote, "request", lambda *a, **kw: pytest.fail("unexpected transfer")
    )
    archive = tmp_path / "ArchiveNTV/2025"
    archive.mkdir(parents=True)
    other = archive / "2_19_01_2025_other.mp4"
    other.write_bytes(b"ABCDEF")
    assert remote.local_player("42", recording, False) is None
    match = tmp_path / "ArchiveNTV_duplicates/2025/2_19_01_2025_original.mp4"
    match.parent.mkdir(parents=True)
    match.write_bytes(b"abcdef")
    assert remote.local_player("42", recording, True) == match
    assert other.read_bytes() == b"ABCDEF"
    remote.playback.opened("42", recording)
    assert remote.playback.status("42")["source"] == "local"
    external = tmp_path / "external/Jeopardy/ArchiveNTV/2025" / match.name
    external.parent.mkdir(parents=True)
    match.rename(external)
    remote.playback.opened("42", recording)
    assert remote.playback.status("42")["source"] == "external"


def test_publish_triggers_once_on_laptop(recording, monkeypatch, sockets):
    calls = []

    def publish(game, revision, publish, expected):
        if revision != 1:
            raise ValueError("stale")
        return dict(path="42")

    def start(root, game, source):
        calls.append((game, source))
        return True

    monkeypatch.setattr(editor, "export", publish)
    monkeypatch.setattr(editor.sync, "after_publish", start)
    with TestClient(editor.app) as upstream, TestClient(remote.app) as proxy:

        def forward(method, path, **kw):
            response = upstream.request(
                method, path, headers=kw["headers"], content=kw["data"]
            )
            result = requests.Response()
            result.status_code = response.status_code
            result.headers.update(response.headers)
            result._content = response.content
            return result

        monkeypatch.setattr(remote, "request", forward)
        for client, source in [(upstream, "push"), (proxy, "pull")]:
            calls.clear()

            def post(revision, publish):
                return client.post(
                    "/api/42/export",
                    headers={"X-Editor": "1"},
                    json=dict(revision=revision, publish=publish),
                )

            assert post(1, False).is_success
            assert post(0, True).is_error
            assert not calls
            assert post(1, True).json()["syncRunning"]
            assert calls == [("42", source)]


def test_sync_status_stays_local_until_pull_finishes(monkeypatch, sockets):
    running = {"42"}
    monkeypatch.setattr(remote.sync, "running", running.__contains__)
    upstream = Mock(return_value=Mock(ok=True))
    upstream.return_value.json.return_value = dict(syncPending=False, syncRunning=False)
    monkeypatch.setattr(remote, "request", upstream)
    with TestClient(remote.app, headers={"X-Editor": "1"}) as client:
        assert client.post("/api/42/sync-status", json={}).json() == dict(
            syncPending=True, syncRunning=True
        )
        upstream.assert_not_called()
        client.post("/api/43/sync-status", json={})
        running.clear()
        assert client.post("/api/42/sync-status", json={}).json() == dict(
            syncPending=False, syncRunning=False
        )
    assert [call.args[1] for call in upstream.call_args_list] == [
        "/api/43/sync-status",
        "/api/42/sync-status",
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="requires Node.js")
def test_reconnect_refreshes_pending_without_republishing():
    app = Path(__file__).with_name("editor_ui").joinpath("app.js").read_text()
    functions = (
        app[app.index("const syncChecks") : app.index("function chooseYear")]
        + app[
            app.index("const connectionLabels") : app.index(
                'if (location.port === "18765") monitorConnection()'
            )
        ]
    )
    script = (
        """
    const assert = require('node:assert/strict');
    const game = '42', jobs = [{game}], location = {port: '18765'}, loading = false;
    const elements = {connection: {dataset: {}, setAttribute() {}}, game: {options: []}, syncPending: {}};
    const $ = id => elements[id];
    const setTimeout = fn => fn, clearTimeout = () => {};
    let online = true;
    const fetch = async () => ({ok: online, json: async () => ({status: 'online'})});
    const calls = [];
    let result;
    const api = async (...args) => {
      calls.push(args);
      if (!online) throw Error('disconnected');
      return result;
    };
    """
        + functions
        + """
    (async () => {
      await monitorConnection();
      showSyncPending(true, true);
      online = false;
      await syncChecks.get(game)();
      assert.equal(elements.syncPending.textContent, 'Sync wait');
      await monitorConnection();
      assert.equal(elements.connection.dataset.state, 'checking');
      await monitorConnection();
      assert.equal(elements.connection.dataset.state, 'offline');
      const retry = syncChecks.get(game);
      online = true;
      await monitorConnection();
      assert.notEqual(syncChecks.get(game), retry);
      result = {syncPending: false, syncRunning: false};
      await syncChecks.get(game)();
      assert.equal(elements.syncPending.hidden, true);
      assert.equal(syncChecks.size, 0);
      assert.deepEqual(calls, [['sync-status', {}, game], ['sync-status', {}, game]]);

      showSyncPending(true, true);
      const stale = syncChecks.get(game)();
      showSyncPending(true, false);
      await stale;
      assert.equal(elements.syncPending.hidden, false);
      await monitorConnection();
      assert.equal(syncChecks.size, 0);
    })().catch(error => { console.error(error); process.exitCode = 1; });
    """
    )
    subprocess.run(["node", "-e", script], check=True, timeout=10)


def test_proxy_download_and_resume(recording, monkeypatch, sockets):
    folder = remote.CACHE / "42"
    folder.mkdir(parents=True)
    part = folder / (recording["sha256"] + ".part")
    part.write_bytes(b"abc")
    done = threading.Event()
    started = threading.Event()
    calls = []
    monkeypatch.setattr(editor, "start", lambda game: {"started": True})
    monkeypatch.setattr(editor, "snapshot", lambda game: {"items": []})
    with (
        TestClient(editor.app) as upstream,
        TestClient(remote.app, follow_redirects=False) as client,
    ):

        def request(method, path, **kw):
            if method == "GET":
                calls.append(kw["headers"]["Range"])
                started.set()
                assert done.wait(5)
            kw.pop("stream", None)
            if "data" in kw:
                kw["content"] = kw.pop("data")
            resp = upstream.request(method, path, **kw)
            result = requests.Response()
            result.status_code = resp.status_code
            result.headers.update(resp.headers)
            result._content = resp.content
            result._content_consumed = True
            return result

        monkeypatch.setattr(remote, "request", request)
        headers = {"X-Editor": "1"}
        assert client.post("/api/42/prepare", json={}, headers=headers).json()[
            "started"
        ]
        assert started.wait(5)
        assert (
            client.post("/api/42/open", json={}, headers=headers).json()["videoInfo"]
            == recording
        )
        assert client.get("/video/42").status_code == 307
        assert client.post("/api/42/video-status", headers=headers).json() == dict(
            source="server", active=True, percent=50, error=None
        )
        assert client.post("/api/42/video-download", headers=headers).json()["active"]
        assert part.read_bytes() == b"abc"
        done.set()
        for _ in range(100):
            if not remote.playback.pending:
                break
            threading.Event().wait(0.02)
        assert not remote.playback.pending
        assert not part.exists()
        assert client.get("/video/42", headers={"Range": "bytes=1-2"}).content == b"bc"
        assert client.get("/video/42").content == b"abcdef"
        assert calls == ["bytes=3-"]
        assert client.post("/api/42/video-status", headers=headers).json() == dict(
            source="cache", active=False, error=None
        )


def test_download_on_demand_and_retry(recording, monkeypatch, sockets):
    headers = {"X-Editor": "1"}
    calls = []

    def request(method, path, **kwargs):
        assert path == "/api/42/video-info"
        response = requests.Response()
        response.status_code = 200
        monkeypatch.setattr(response, "json", lambda: recording)
        return response

    def download(game, info, partial):
        calls.append(game)
        partial.write_bytes(b"broken" if len(calls) == 1 else b"abcdef")

    monkeypatch.setattr(remote, "request", request)
    monkeypatch.setattr(remote, "download", download)
    with TestClient(remote.app) as client:
        url = "/api/42/video-download"
        assert client.post(url).status_code == 403
        assert client.post(url, headers=headers).status_code == 409
        remote.playback.opened("42", recording)
        assert not calls
        for attempt in range(2):
            assert client.post(url, headers=headers).is_success
            for _ in range(100):
                state = client.post("/api/42/video-status", headers=headers).json()
                if not state["active"]:
                    break
                threading.Event().wait(0.01)
            assert not state["active"]
            if not attempt:
                assert state["error"] and state["source"] == "server"
        assert state["source"] == "cache" and not state["error"]
        assert client.get("/video/42").content == b"abcdef"
        assert calls == ["42", "42"]


def test_bad_digest_not_published(recording, monkeypatch):
    monkeypatch.setattr(
        remote, "download", lambda game, info, path: path.write_bytes(b"broken")
    )
    with pytest.raises(ValueError, match="сумма"):
        remote.local_player("42", recording, True)
    assert not list(remote.CACHE.rglob("*.mp4"))
