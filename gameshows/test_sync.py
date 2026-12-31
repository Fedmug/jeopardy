import fcntl
import shutil
from pathlib import Path

import pytest

from . import sync


def make(root):
    for name in ("dataset_ru", ".work/annotations"):
        (root / name).mkdir(parents=True)
    s = sync.Store(root)
    for path, name in zip(s.paths("42"), ("questions.json", "state.json")):
        path.mkdir()
        (path / name).write_text("[1]")
    return s


@pytest.fixture
def pair(tmp_path, monkeypatch):
    laptop, server = make(tmp_path / "laptop"), make(tmp_path / "server")
    laptop.write("peer.json", dict(host="test", root=str(server.root)))
    # Execute the actual peer and rsync commands against a second temporary tree.
    shell = tmp_path / "ssh"
    shell.write_text('#!/bin/sh\nshift\nexec sh -c "$*"\n')
    shell.chmod(0o700)
    original = sync.Peer.__init__

    def connect(self, **kwargs):
        original(self, **kwargs)
        self.ssh = [str(shell)]

    monkeypatch.setattr(sync.Peer, "__init__", connect)
    assert sync.run(laptop, "sync") == 0
    return laptop, server


def test_offline_then_retry(pair, monkeypatch):
    a, b = pair
    d = a.paths("42")[1]
    (d / "state.json").write_text("[2]")
    (d / "image.jpg").write_bytes(b"photo")
    pending = a.sync / "pending/42"
    with monkeypatch.context() as m:

        def offline(*args):
            raise RuntimeError("offline")

        m.setattr(sync.Peer, "call", offline)
        with pytest.raises(RuntimeError, match="offline"):
            sync.run(a, "sync")
        assert sync.run(a, "status") == 0 and pending.exists()
    if not shutil.which("rsync"):
        pytest.skip("rsync unavailable")
    assert sync.run(sync.Store(a.root), "sync") == 0
    assert a.inventory() == b.inventory() and not pending.exists()
    backup = next((b.parents[1] / ".sync/backups/42").glob("*/original/state.json"))
    assert backup.read_text() == "[1]"
    (b.paths("42")[0] / "questions.json").write_text("[3]")
    b.mark("42")
    assert sync.run(a, "sync") == 0
    assert a.inventory() == b.inventory() and not b.inventory()[1]


def test_conflict_and_open_game(pair):
    a, b = pair
    (a.paths("42")[0] / "questions.json").write_text("[2]")
    (b.paths("42")[1] / "state.json").write_text("[3]")
    assert sync.run(a, "sync") == 1 and a.inventory()[1] == ["42"]
    assert (b.paths("42")[0] / "questions.json").read_text() == "[1]"
    (b.paths("42")[1] / "state.json").write_text("[1]")
    with b.lock("42") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        assert sync.run(a, "sync") == 1
        assert a.inventory()[1] == ["42"]


def test_interrupted_copy_and_concurrent_edit(pair, monkeypatch):
    a, b = pair
    (a.paths("42")[1] / "state.json").write_text("[2]")

    def partial(self, local, game, targets, push, before):
        (Path(targets[0][1]) / "state.json").write_text("[0]")

    monkeypatch.setattr(sync.Peer, "transfer", partial)
    assert sync.run(a, "sync") == 1
    assert (b.paths("42")[1] / "state.json").read_text() == "[1]"
    assert a.inventory()[1] == ["42"]
    expected = a.inventory()[0]["42"]
    with pytest.raises(ValueError):
        a.acknowledge("42", b.inventory()[0]["42"])
    assert a.inventory()[1] == ["42"]
    a.acknowledge("42", expected)
    assert not a.inventory()[1]


def test_new_draft_and_deletion(pair):
    if not shutil.which("rsync"):
        pytest.skip("rsync unavailable")
    a, b = pair
    d = b.paths("43")[1]
    d.mkdir()
    (d / "state.json").write_text("[1]")
    assert sync.run(a, "sync") == 0 and a.inventory() == b.inventory()
    d.rename(d.with_name("hidden"))
    assert sync.run(a, "sync") == 1 and a.paths("43")[1].exists()
