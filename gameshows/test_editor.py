import errno
import socket

import pytest
from starlette.testclient import TestClient

from . import editor as ed


@pytest.fixture
def sample(tmp_path, monkeypatch):
    for key in ("EDITS", "DATA", "VIDEO"):
        monkeypatch.setattr(ed, key, tmp_path / key)
    ed.DATA.mkdir()
    folder = ed.VIDEO / "42"
    draft = folder / "draft"
    draft.mkdir(parents=True)
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"video")
    ed.write(
        folder / "job.json",
        dict(**ed.identify(source), game=42, day="2026-01-22", fps=5),
    )
    ed.write(
        folder / "schedule.json",
        dict(events=[dict(first=0, stop=100), dict(first=100, stop=200)]),
    )
    rows = [
        dict(
            index=i,
            topic="Тема",
            air_date="2026-01-22",
            price=i * 100,
            round=1,
            question=dict(text=f"Вопрос {i}"),
            answer=dict(text="Ответ"),
        )
        for i in [1, 2]
    ]
    ed.write(folder / "combined.json", rows)
    ed.write(
        folder / "predictions.json",
        [
            dict(
                index=r["index"],
                models={"combined": dict(dialogue="Реплики", reading="Чтение", row=r)},
            )
            for r in rows
        ],
    )
    ed.write(folder / "review.json", [dict(index=i) for i in [1, 2]])
    rows[0]["question"].update(content=["42_1.jpg"], voice="42_1_voice.mp3")
    for f in ed.files(rows[0]):
        (draft / f).write_bytes(f.encode())
    ed.write(draft / "questions.json", rows)
    monkeypatch.setattr(ed.subprocess, "check_output", lambda *a, **kw: b"40")
    return ed.snapshot("42")


def test_sync_pending_tracks_local_changes(sample, monkeypatch):
    monkeypatch.setattr(ed, "catalog", lambda: {"42": dict(day="2026-01-22")})
    marker = ed.EDITS.parent / "sync/pending/42"
    assert not sample["syncPending"] and not ed.games()[0]["syncPending"]
    with pytest.raises(ValueError):
        ed.save("42", dict(sample, revision=1))
    with pytest.raises(ValueError):
        ed.export("42", 0)
    assert not marker.exists()
    for item in sample["items"]:
        item["checked"] = True
    ed.save("42", sample)
    assert marker.is_file() and ed.games()[0]["syncPending"]
    assert ed.snapshot("42")["syncPending"]
    marker.unlink()
    assert not ed.snapshot("42")["syncPending"]
    ed.export("42", 1)
    assert marker.is_file()
    marker.unlink()
    ed.export("42", 1, True)
    assert marker.is_file()


def test_server_locks_before_snapshot_and_retains_lock(sample, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    folder = ed.EDITS.parent / "sync/locks"
    assert not folder.exists()
    folder.mkdir(parents=True)
    locks = {}
    monkeypatch.setattr(ed, "OPEN_LOCKS", locks)
    with (folder / "42").open("a") as installer:

        def exclusive():
            fcntl.flock(installer, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def snapshot(game):
            with pytest.raises(BlockingIOError):
                exclusive()
            return sample

        monkeypatch.setattr(ed, "snapshot", snapshot)
        exclusive()
        with pytest.raises(ValueError, match="синхронизацией"):
            ed.dispatch("42", "open", {})
        fcntl.flock(installer, fcntl.LOCK_UN)
        try:
            for _ in range(2):
                assert ed.dispatch("42", "open", {}) is sample
            fcntl.flock(installer, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(installer, fcntl.LOCK_UN)
            with pytest.raises(BlockingIOError):
                exclusive()
        finally:
            for handle in locks.values():
                handle.close()
        exclusive()


@pytest.mark.parametrize("dataset", [False, True])
def test_full_frame_attachment(sample, monkeypatch, dataset):
    root = ed.EDITS / "42"
    if dataset:
        meta = ed.load(root / "meta.json")
        ed.write(root / "meta.json", dict(meta, layout="dataset", duration=None))
        for item in sample["items"]:
            item.update(start=None, stop=None)

    def extract(args, check):
        assert check and args[args.index("-ss") + 1] == "12.34"
        assert args[args.index("-vf") + 1] == "crop=iw*1.0:ih*1.0:iw*0.0:ih*0.0"
        ed.Path(args[-1]).write_bytes(b"frame")

    monkeypatch.setattr(ed.subprocess, "run", extract)
    request = dict(kind="frame", start=12.34, crop=[0, 0, 1, 1], trim=False)
    name = ed.dispatch("42", "capture", request)["name"]
    assert ed.load((root / "assets" / name).with_suffix(".json"))["start"] == 12.34
    sample["items"][0]["row"]["question"]["content"].append(name)
    ed.save("42", sample)
    row = ed.snapshot("42")["items"][0]["row"]
    assert row["question"]["content"] == ["42_1.jpg", name]
    assert "content" not in row["answer"]
    with pytest.raises(ValueError, match="время"):
        ed.capture("42", dict(request, start=40))


def test_manual_slide_and_legacy_preview(sample, monkeypatch):
    import cv2
    import numpy as np

    assets = ed.EDITS / "42/assets"
    image = np.zeros((180, 320, 3), np.uint8)
    image[14:164, 24:294] = 220
    monkeypatch.setattr(
        ed.subprocess, "run", lambda args, check: cv2.imwrite(args[-1], image)
    )
    request = dict(kind="frame", crop=[0, 0, 1, 1], start=1)
    new = ed.capture("42", dict(request, autoCrop=True))["name"]
    assert cv2.imread(str(assets / new)).shape[:2] == (155, 282)
    full = ed.capture("42", request)["name"]
    assert cv2.imread(str(assets / full)).shape == image.shape
    old = ed.capture("42", request)["name"]
    source = (assets / old).read_bytes()
    ed.write((assets / old).with_suffix(".json"), request)
    sample["items"][0]["row"]["answer"]["content"] = [new, full, old]
    before = set(assets.iterdir())
    preview = ed.dispatch("42", "format", sample)["previews"]
    assert list(preview) == [old] and set(assets.iterdir()) == before
    changes = ed.dispatch("42", "crop-frames", dict(names=[old, full]))
    assert list(changes) == [old] and changes[old] != old
    assert (assets / changes[old]).read_bytes() == (assets / new).read_bytes()
    assert (assets / old).read_bytes() == source
    assert ed.snapshot("42")["revision"] == 0


def test_edit_resume_and_reindex(sample):
    items = sample["items"]
    items.reverse()
    row = items[1]["row"]
    row["answer"]["content"] = row["question"].pop("content")
    row["question"]["text"] = "Новая версия"
    row["players_answers"] = [
        dict(answer="Ошибка", correct=False),
        dict(answer="Ответ", correct=True),
    ]
    for item in items:
        item["checked"] = True
    assert ed.save("42", sample) == {"revision": 1}
    with pytest.raises(ValueError, match="вкладке"):
        ed.save("42", sample)
    updated = ed.snapshot("42")
    assert updated["automatic"][0]["question"]["text"] == "Вопрос 1"
    assert updated["items"][1]["row"]["question"]["text"] == "Новая версия"
    ed.export("42", 1)
    assert not (ed.DATA / "42").exists()
    version = ed.EDITS / "42/exports/1"
    assert [r["automatic"] for r in ed.load(version / "pairs.json")] == [2, 1]
    rows = ed.load(version / "edited/questions.json")
    assert rows[1]["answer"]["content"] == ["42_2.jpg"]
    assert rows[1]["question"]["voice"] == "42_2_voice.mp3"
    assert rows[1]["players_answers"] == row["players_answers"]
    ed.export("42", 1, True)
    assert (ed.DATA / "42/42_2.jpg").read_bytes() == b"42_1.jpg"
    with pytest.raises(ValueError, match="уже есть"):
        ed.export("42", 1, True)


def test_incomplete_and_unsafe(sample):
    sample["items"][0]["row"]["answer"] = {}
    ed.save("42", sample)
    with pytest.raises(ValueError):
        ed.export("42", 1)
    sample["revision"] = 1
    sample["items"][0]["checked"] = True
    with pytest.raises(ValueError, match="заполните"):
        ed.save("42", sample)
    sample["items"][0]["row"]["question"]["voice"] = "../x.mp3"
    with pytest.raises(ValueError, match="имя"):
        ed.save("42", sample)
    assert ed.snapshot("42")["revision"] == 1


def test_range_and_protection(sample):
    try:
        a, b = socket.socketpair()
        with a, b:
            a.send(b"1")
    except PermissionError:
        pytest.skip("TestClient requires a writable socket pair")
    with TestClient(ed.app) as c:
        assert c.post("/api/42/save", json=sample).status_code == 403
        response = c.get("/video/42", headers={"Range": "bytes=1-2"})
        assert response.status_code == 206 and response.content == b"id"
        assert c.get("/media/42/assets/42_1.jpg").content == b"42_1.jpg"
        assert c.get("/media/42/assets/state.json").status_code == 404
        assert c.get("/").status_code == 200
        assert (
            c.post("/api/42/open", headers={"x-editor": "1"}, json={}).json()[
                "revision"
            ]
            == 0
        )


@pytest.mark.parametrize("legacy", [False, True])
def test_transferred_session_without_video_job(sample, tmp_path, monkeypatch, legacy):
    root = ed.EDITS / "42"
    meta = ed.load(root / "meta.json")
    digest = meta["source_sha256"]
    work = ed.VIDEO / "42"
    work.rename(tmp_path / "old-work")
    moved = tmp_path / "server.mp4"
    (tmp_path / "movie.mp4").rename(moved)
    monkeypatch.setattr(ed, "calendar", lambda: {"42": meta["day"]})
    monkeypatch.setattr(ed, "recording", lambda game: dict(source=str(moved)))
    if legacy:
        del meta["source_sha256"]
        ed.write(root / "meta.json", meta)
        assert not ed.snapshot("42")["hasVideo"]
        work.mkdir()
        ed.write(work / "recording.json", dict(meta=meta, sha256=digest))
    state = (root / "state.json").read_bytes()
    reopened = ed.snapshot("42")
    assert reopened["hasVideo"] and reopened["items"] == sample["items"]
    assert ed.player("42") == moved
    assert ed.video_info("42")["sha256"] == digest
    assert not (work / "job.json").exists()
    wrong = tmp_path / "wrong.mp4"
    wrong.write_bytes(b"other")
    monkeypatch.setattr(ed, "recording", lambda game: dict(source=str(wrong)))
    assert not ed.snapshot("42")["hasVideo"]
    with pytest.raises(ValueError, match="исходная запись"):
        ed.source_for("42")
    assert (root / "state.json").read_bytes() == state


def test_refreshed_caption_preserves_edits_and_baseline(sample):
    work = ed.VIDEO / "42"
    sample["items"][0]["row"]["question"]["text"] = "Ручная правка"
    ed.save("42", sample)
    cases = ed.load(work / "predictions.json")
    cases[0]["screen"] = True
    cases[0]["models"]["combined"]["row"]["question"]["text"] = "Твёрдый"
    ed.write(work / "predictions.json", cases)
    result = ed.snapshot("42")
    assert "Твёрдый" in result["evidence"][0]["alternatives"].values()
    assert result["items"][0]["row"]["question"]["text"] == "Ручная правка"
    assert result["automatic"][0]["question"]["text"] == "Вопрос 1"
    ed.write(work / "schedule.json", {"events": []})
    assert not ed.snapshot("42")["evidence"][0]["alternatives"]


def test_comment_and_format_preview(sample):
    from copy import deepcopy

    item = sample["items"][0]
    item["row"]["comment"] = "Пояснение ведущего"
    item["row"]["question"]["text"] = 'это фильм"Титаник",а не книга.'
    item["row"]["players_answers"] = [dict(answer="возможно", correct=True)]
    sample["items"][1]["row"]["comment"] = "  "
    preview = ed.dispatch("42", "format", deepcopy(sample))["rows"]
    assert preview[0]["question"]["text"] == "Это фильм «Титаник», а не книга"
    assert preview[0]["players_answers"][0]["answer"] == "Возможно"
    assert ed.snapshot("42")["revision"] == 0
    for item, row in zip(sample["items"], preview):
        item.update(row=row, checked=True)
    ed.save("42", sample)
    ed.export("42", 1)
    rows = ed.load(ed.EDITS / "42/exports/1/edited/questions.json")
    assert rows[0]["comment"] == "Пояснение ведущего"
    assert "comment" not in rows[1]


def test_repeat_analysis_is_preview_only(sample, monkeypatch):
    from . import dialogue

    root = ed.EDITS / "42"
    work = ed.VIDEO / "42"
    (work / "v4_rnnt").mkdir()
    ed.write(work / "v4_rnnt" / "words.json", [dict(text="Дуб", start=11, end=12)])
    monkeypatch.setattr(dialogue, "model_path", lambda: work / "job.json")
    monkeypatch.setattr(
        dialogue,
        "infer",
        lambda *args: dialogue.Result(answer="Дуб", attempts=[], comment=""),
    )
    before = (root / "state.json").read_bytes()
    result = ed.dispatch("42", "analyse", sample["items"][0])
    assert result["suggestion"]["answer"] == "Дуб"
    assert result["suggestion"]["evidence"][0]["start"] == 11
    assert (root / "state.json").read_bytes() == before


def test_new_session_applies_suggestions_once(sample, monkeypatch, tmp_path):
    work = ed.VIDEO / "42"
    monkeypatch.setattr(ed, "EDITS", tmp_path / "fresh")
    suggestion = dict(
        answer="Сосна",
        comment="Хвойное дерево",
        players_answers=[dict(answer="Дуб", correct=False)],
        evidence=[],
        hypotheses=[],
        doubts=[],
    )
    ed.write(
        work / "suggestions.json",
        dict(schedule=ed.load(work / "schedule.json"), results={"1": suggestion}),
    )
    current = ed.snapshot("42")
    row = current["items"][0]["row"]
    assert row["answer"]["text"] == "Сосна" and row["comment"] == "Хвойное дерево"
    assert row["players_answers"] == suggestion["players_answers"]
    assert row["question"]["voice"] == "42_1_voice.mp3"
    row["comment"] = "Моя правка"
    ed.save("42", current)
    assert ed.snapshot("42")["items"][0]["row"]["comment"] == "Моя правка"


def test_transcript_without_video_has_priority(tmp_path, monkeypatch):
    for name in ("EDITS", "VIDEO", "DATA"):
        monkeypatch.setattr(ed, name, tmp_path / name)
    folder = ed.DATA / "341"
    folder.mkdir(parents=True)
    rows = [
        dict(
            index=1,
            air_date="2001-09-16",
            round=1,
            topic="Мир",
            price=100,
            question=dict(text="Вопрос", content=["341_1.jpg"]),
            answer=dict(text="Ответ"),
        )
    ]
    ed.write(folder / "questions.json", rows)
    (folder / "341_1.jpg").write_bytes(b"fixture")
    monkeypatch.setattr(ed, "source_for", lambda *_: pytest.fail("video processing"))
    ed.prepare("341")
    session = ed.snapshot("341")
    assert session["layout"] == "dataset" and not session["hasVideo"]
    assert session["items"][0]["row"] == rows[0]
    assert session["items"][0]["start"] is None
    assert not ed.VIDEO.exists()
    session["items"][0]["row"]["comment"] = "Пояснение"
    session["items"][0]["checked"] = True
    ed.save("341", session)
    reopened = ed.snapshot("341")
    assert reopened["syncPending"]
    assert reopened["items"][0]["row"]["comment"] == "Пояснение"
    assert ed.load(folder / "questions.json") == rows
    assert ed.export("341", 1)["path"]
    with pytest.raises(ValueError):
        ed.start("341")


def test_calendar_and_recording_formats():
    from .archive import recording_date
    from pathlib import Path

    dates = ed.load(Path(ed.__file__).with_name("episode_dates.json"))
    assert set(map(int, dates)) == set(range(341, 2328))
    assert dates["342"] == recording_date(Path("1.2_23_09_2001_game.mp4"))
    assert recording_date(Path("1.1__22_08_2004_name.mp4")) == "2004-08-22"


def test_classification_and_reliability(sample):
    for item in sample["items"]:
        item["checked"] = True
    ed.save("42", sample)
    ed.export("42", 1, True)
    file = ed.dataset_file("42")
    original = ed.load(file)
    assert original[0]["is_reliable"] is True
    updated = ed.snapshot("42")
    assert "Сказки" in updated["taxonomy"]["Литература"]
    topics = [
        dict(topic="Литература", subtopic="Сказки"),
        dict(topic="История", subtopic="Датские короли"),
        dict(topic="География"),
    ]
    updated["items"][0]["row"].update(
        topics=topics, is_reliable=False, comment="Черновик"
    )
    ed.save("42", updated)
    marker = ed.EDITS.parent / "sync/pending/42"
    marker.unlink()
    with pytest.raises(ValueError):
        ed.save_classification("42", 1, 1)
    assert not marker.exists()
    ed.save_classification("42", 2, 1)
    assert marker.is_file()
    assert ed.load(file) == [
        dict(original[0], topics=topics, is_reliable=False),
        original[1],
    ]
    ed.export("42", 2)
    row = ed.load(ed.EDITS / "42/exports/2/edited/questions.json")[0]
    assert row["topics"] == topics and row["is_reliable"] is False
    assert row["topic"] == "Тема"
    updated = ed.snapshot("42")
    updated["items"].reverse()
    ed.save("42", updated)
    with pytest.raises(ValueError, match="отличается"):
        ed.save_classification("42", 3, 1)


@pytest.fixture
def separate_devices(monkeypatch):
    rename = ed.os.rename

    def same_device(src, dst, **kwargs):
        if ed.Path(src).is_relative_to(ed.DATA) != ed.Path(dst).is_relative_to(ed.DATA):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return rename(src, dst, **kwargs)

    monkeypatch.setattr(ed.os, "rename", same_device)


def test_update_published_episode(sample, separate_devices):
    for item in sample["items"]:
        item["checked"] = True
    ed.save("42", sample)
    published = ed.export("42", 1, True)
    old = ed.dataset_file("42").read_bytes()
    updated = ed.snapshot("42")
    expected = updated["datasetVersion"]
    assert expected == published["datasetVersion"]
    updated["items"][0]["row"]["question"]["text"] = "Новый текст"
    ed.save("42", updated)
    with pytest.raises(ValueError, match="изменился"):
        ed.export("42", 2, True, "stale")
    assert old == ed.dataset_file("42").read_bytes()
    result = ed.export("42", 2, True, expected)
    backup = ed.DATA.parent / result["backup"]
    assert backup.parent == ed.EDITS / "42" / "published-backups"
    assert (backup / "questions.json").read_bytes() == old
    assert (backup / "42_1.jpg").exists()
    assert ed.load(ed.dataset_file("42"))[0]["question"]["text"] == "Новый текст"
    assert result["datasetVersion"] != expected
    with pytest.raises(ValueError, match="изменился"):
        ed.export("42", 2, True, expected)


def test_publish_invalid_stage_keeps_original(sample):
    for item in sample["items"]:
        item["checked"] = True
    ed.save("42", sample)
    old = ed.export("42", 1, True)
    root = ed.EDITS / "42"
    (root / "exports" / "1" / "edited" / "42_1.jpg").unlink()
    with pytest.raises(ValueError, match="Ошибка проверки"):
        ed.export("42", 1, True, old["datasetVersion"])
    assert ed.dataset_version("42") == old["datasetVersion"]
    assert not list((root / "published-backups").glob("*"))


@pytest.mark.parametrize("failure", ["copy", "changed"])
def test_publish_backup_interrupted(sample, monkeypatch, failure):
    for item in sample["items"]:
        item["checked"] = True
    ed.save("42", sample)
    old = ed.export("42", 1, True)
    target = ed.DATA / "42"
    photo = target / "42_1.jpg"
    before = photo.read_bytes()
    copytree = ed.shutil.copytree

    def interrupt(src, dst, *args, **kwargs):
        result = copytree(src, dst, *args, **kwargs)
        if src == target:
            if failure == "copy":
                raise OSError("backup failure")
            photo.write_bytes(b"external edit")
        return result

    monkeypatch.setattr(ed.shutil, "copytree", interrupt)
    error = OSError if failure == "copy" else ValueError
    with pytest.raises(error, match="backup failure|изменился"):
        ed.export("42", 1, True, old["datasetVersion"])
    assert photo.read_bytes() == (before if failure == "copy" else b"external edit")
    assert not list((ed.EDITS / "42" / "published-backups").iterdir())
    assert list(ed.DATA.iterdir()) == [target]


def test_publish_rollback(sample, monkeypatch, separate_devices):
    for item in sample["items"]:
        item["checked"] = True
    ed.save("42", sample)
    old = ed.export("42", 1, True)
    target = ed.DATA / "42"
    before = ed.dataset_file("42").read_bytes()
    rename = ed.Path.rename

    def fail_stage(self, dest):
        if dest == target and self.parent.parent == ed.DATA:
            raise OSError("stage failure")
        return rename(self, dest)

    monkeypatch.setattr(ed.Path, "rename", fail_stage)
    with pytest.raises(OSError, match="stage failure"):
        ed.export("42", 1, True, old["datasetVersion"])
    assert before == ed.dataset_file("42").read_bytes()
    assert (target / "42_1.jpg").exists()
    assert ed.dataset_version("42") == old["datasetVersion"]
    assert list(ed.DATA.iterdir()) == [target]


@pytest.mark.parametrize("text", ["", "   ", None])
def test_picture_without_question_text(sample, text):
    for item in sample["items"]:
        item["checked"] = True
    question = sample["items"][0]["row"]["question"]
    question.pop("voice")
    if text is None:
        question.pop("text")
    else:
        question["text"] = text
    ed.save("42", sample)
    expected = {"text": "", "content": ["42_1.jpg"]}
    assert ed.snapshot("42")["items"][0]["row"]["question"] == expected
    result = ed.export("42", 1, True)
    assert not result["issues"]
    assert ed.load(ed.dataset_file("42"))[0]["question"] == expected


def test_external_lookup_after_local_and_transcript(tmp_path, monkeypatch):
    for key in ("EDITS", "DATA", "VIDEO"):
        monkeypatch.setattr(ed, key, tmp_path / key)
    monkeypatch.delenv("SI_EXTERNAL_DRIVE", raising=False)
    drive = tmp_path / "Seagate Backup Plus Drive"
    (tmp_path / ".env").write_text(f'SI_EXTERNAL_DRIVE="{drive}"\n')
    external = drive / "Jeopardy/ArchiveNTV/2025"
    local = tmp_path / "ArchiveNTV/2025"
    local.mkdir(parents=True)
    local_file = local / "11_22_02_2025_first.mp4"
    local_file.touch()
    assert ed.recording("2178")["source"] == str(local_file)
    assert "Подключите" in ed.locate("2179")["info"]
    external.mkdir(parents=True)
    (external / local_file.name).touch()
    assert ed.recording("2178")["source"] == str(local_file)
    assert ed.locate("2179")["status"] == "missing"
    second = external / "12_22_02_2025_second.mkv"
    second.touch()
    assert ed.recording("2179")["source"] == str(second)
    assert "Внешний диск" in ed.dispatch("2179", "locate", {})["info"]
    drive.rename(tmp_path / "offline")
    with pytest.raises(ValueError, match="Подключите"):
        ed.start("2179")
    ed.dataset_file("2179").parent.mkdir(parents=True)
    ed.dataset_file("2179").touch()
    monkeypatch.setattr(
        ed, "external_archive", lambda: pytest.fail("unexpected drive access")
    )
    assert ed.locate("2179")["status"] == "ready"
    assert ed.locate("2178")["status"] == "new"
    assert ed.games()


def test_prepare_external_recording(tmp_path, monkeypatch):
    from . import video

    for key in ("EDITS", "DATA", "VIDEO"):
        monkeypatch.setattr(ed, key, tmp_path / key)
    monkeypatch.setenv("SI_EXTERNAL_DRIVE", str(tmp_path / "external"))
    path = tmp_path / "external/Jeopardy/ArchiveNTV/2025/season/80_21_12_2025_test.mp4"
    path.parent.mkdir(parents=True)
    path.touch()

    class Selected(Exception):
        pass

    def check(source, work, game, day, visual_only):
        assert (source, game, day, visual_only) == (path, 2247, "2025-12-21", True)
        raise Selected

    monkeypatch.setattr(video, "process", check)
    with pytest.raises(Selected):
        ed.prepare("2247")


def test_dual_pass_existing_game(sample, monkeypatch):
    import threading
    import time

    root = ed.EDITS / "42"
    state = (root / "state.json").read_bytes()
    monkeypatch.setenv("SI_WHISPER_DIR", "off")
    assert ed.snapshot("42")["dual"] is None
    monkeypatch.setattr(
        ed.dual, "tools", lambda: (root / "meta.json", root / "initial.json")
    )
    assert ed.snapshot("42")["dual"]["status"] == "available"
    ready = threading.Event()

    def batch(*args):
        assert ready.wait(3)
        return [[dict(text="Вопрос", offsets={"from": 0, "to": 1000})], []]

    monkeypatch.setattr(ed.dual, "batch", batch)
    assert ed.dispatch("42", "dual-start", {})["status"] == "busy"
    assert ed.dispatch("42", "dual-start", {})["status"] == "busy"
    ready.set()
    for _ in range(100):
        result = ed.dispatch("42", "dual-status", {})
        if result["status"] != "busy":
            break
        time.sleep(0.02)
    assert (
        result["status"] == "ready" and result["results"]["1"]["transcript"] == "Вопрос"
    )
    assert ed.snapshot("42")["dual"] == result
    assert (root / "state.json").read_bytes() == state


def test_prepare_button(monkeypatch):
    calls = []

    def launch(game):
        calls.append(game)
        return {"started": True}

    monkeypatch.setattr(ed, "start", launch)
    assert ed.dispatch("2168", "prepare", {}) == {"started": True}
    assert calls == ["2168"]


def test_pending_video_topics_apply_once(sample):
    root = ed.EDITS / "42"
    first, second = sample["items"]
    first["row"].update(topic="Правка", topics=[dict(topic="Наука")])
    sample["items"].reverse()
    ed.save("42", sample)
    change = dict(topic="...ай...", topics=[dict(topic="Язык")])
    ed.write(root / "pending-topics.json", {"1": change, "2": change})
    (ed.EDITS.parent / "sync/pending/42").unlink()
    loaded = ed.snapshot("42")
    assert loaded["syncPending"]
    changed, manual = loaded["items"]
    assert manual["row"]["topic"] == "Правка"
    assert manual["row"]["topics"] == [dict(topic="Наука")]
    assert changed["row"]["topics"] == change["topics"]
    assert changed["row"]["topic"] == "...ай..."
    del changed["row"]["topics"]
    ed.save("42", loaded)
    assert "topics" not in ed.snapshot("42")["items"][0]["row"]


def test_recognition_report_uses_origin(sample):
    from .recognition import audit, warnings

    root = ed.EDITS / "42"
    sample["items"].reverse()
    item = sample["items"][0]
    item["row"]["question"]["text"] = "Другой текст"
    item["checked"] = True
    ed.save("42", sample)
    changed, unchanged = audit(root)
    assert changed["origin"] == 2 and changed["question"]["original"] == "Вопрос 2"
    assert "question" not in unchanged
    for tag in ("cat", "auction", "final"):
        row = dict(question={"text": "Текст"}, answer={"text": "Ответ"})
        row.update({"round": "final"} if tag == "final" else {"tag": tag})
        assert warnings(row, {})


def test_format_all_text_fields(sample):
    from copy import deepcopy

    original = sample["items"][0]["row"]
    original.update(
        comment='одно - "два",три. Тема за 200',
        players_answers=[dict(answer='игрок - "да"', correct=True)],
    )
    original["question"]["text"] = 'книга "три".'
    original["answer"]["text"] = 'писатель - "он"'
    formatted = ed.dispatch("42", "format", deepcopy(sample))["rows"][0]
    assert formatted["question"]["text"] == "Книга «три»"
    assert formatted["answer"]["text"] == "Писатель — «он»"
    assert formatted["players_answers"][0]["answer"] == "Игрок — «да»"
    assert formatted["comment"] == "Одно — «два», три."
    assert original["comment"].endswith("за 200")
