import json
from unittest.mock import Mock

import pytest
from starlette.testclient import TestClient

from . import editor_tunnel as ssh, remote_editor


@pytest.fixture
def tunnel(tmp_path, monkeypatch):
    config = tmp_path / "peer.json"
    config.write_text(json.dumps(dict(host="studio", socket=str(tmp_path / "master"))))
    monkeypatch.setattr(ssh, "listening", lambda: False)
    monkeypatch.setattr(ssh, "available", lambda: True)
    monkeypatch.setattr(ssh.subprocess, "Popen", Mock())
    monkeypatch.setattr(ssh.subprocess, "run", Mock(return_value=Mock(returncode=0)))
    return ssh.Tunnel(config)


def test_existing_forward_is_left_alone(tunnel, monkeypatch):
    monkeypatch.setattr(ssh, "listening", lambda: True)
    tunnel.update()
    assert tunnel.status == "online" and not tunnel.added
    monkeypatch.setattr(
        ssh, "available", Mock(side_effect=[False, True, False, False, True])
    )
    for expected in ("checking", "online", "checking", "unavailable", "online"):
        tunnel.update()
        assert tunnel.status == expected
    ssh.subprocess.Popen.assert_not_called()
    ssh.subprocess.run.assert_not_called()


def test_forward_through_master_and_cleanup(tunnel, monkeypatch):
    monkeypatch.setattr(ssh.Path, "is_socket", lambda p: True)
    tunnel.update()
    assert tunnel.added and tunnel.status == "online"
    tunnel.thread = Mock()
    tunnel.__exit__()
    commands = [c.args[0] for c in ssh.subprocess.run.call_args_list]
    assert [c[c.index("-O") + 1] for c in commands] == ["check", "forward", "cancel"]
    assert all(ssh.FORWARD in cmd for cmd in commands[1:])
    ssh.subprocess.Popen.assert_not_called()


def test_closed_socket_does_not_dial_peer_host(tunnel):
    tunnel.update()
    assert tunnel.status == "manual"
    ssh.subprocess.Popen.assert_not_called()
    ssh.subprocess.run.assert_not_called()


@pytest.mark.parametrize("terminal", [True, False])
def test_login_reconnect_and_stop_on_failed_auth(tunnel, monkeypatch, terminal):
    monkeypatch.setattr(ssh.sys, "stdin", Mock(isatty=lambda: terminal))
    tunnel.login = "current-server"
    child = ssh.subprocess.Popen.return_value
    child.poll.return_value = None
    tunnel.update()
    tunnel.update()
    assert tunnel.status == "connecting" and ssh.subprocess.Popen.call_count == 1
    args = ssh.subprocess.Popen.call_args.args[0]
    assert ("BatchMode=yes" in args) is not terminal
    assert args[-1] == "current-server" and ssh.FORWARD in args
    assert (
        ssh.subprocess.Popen.call_args.kwargs["env"]["SSH_ASKPASS_REQUIRE"] == "never"
    )
    monkeypatch.setattr(ssh, "listening", lambda: True)
    tunnel.update()
    assert tunnel.status == "online"
    monkeypatch.setattr(ssh, "listening", lambda: False)
    child.poll.return_value = 255
    tunnel.update()
    assert ssh.subprocess.Popen.call_count == 2
    tunnel.update()
    tunnel.update()
    assert tunnel.status == "failed" and ssh.subprocess.Popen.call_count == 2


def test_explicit_login_and_port(tunnel, tmp_path):
    from .sync import Peer

    config = tmp_path / "peer.json"
    peer = dict(host="user@studio", port=2304, socket=str(tunnel.path), root="/project")
    config.write_text(json.dumps(peer))
    ssh.Tunnel(config).update()
    args = ssh.subprocess.Popen.call_args.args[0]
    assert args[-1] == peer["host"]
    for command in (args, Peer(**peer).ssh):
        assert command[command.index("-p") + 1] == "2304"
        assert command[command.index("-S") + 1] == peer["socket"]
    assert {"-MN", "-T", "-a", "-x", "-L", ssh.FORWARD} <= set(args)
    config.write_text(json.dumps(dict(peer, port=0)))
    with pytest.raises(ValueError, match="порт"):
        ssh.Tunnel(config)


def test_connection_status_does_not_start_ssh(tunnel, monkeypatch):
    monkeypatch.setattr(remote_editor, "tunnel", tunnel)
    with TestClient(remote_editor.app) as client:
        assert client.get("/connection").json() == {"status": "connecting"}
    ssh.subprocess.Popen.assert_not_called()
