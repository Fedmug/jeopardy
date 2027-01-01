"""Manage the editor forward, leaving externally owned SSH sessions alone."""

import json
import logging
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading

import requests

UPSTREAM = "http://127.0.0.1:18766"
FORWARD = "127.0.0.1:18766:127.0.0.1:8765"
log = logging.getLogger("uvicorn.error")


def listening():
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", 18766)) == 0


def available():
    try:
        with requests.Session() as client:
            client.trust_env = False
            response = client.get(UPSTREAM + "/", timeout=3, allow_redirects=False)
            return response.status_code == 200 and 'id="publish"' in response.text
    except requests.RequestException:
        return False


class Tunnel:
    def __init__(self, config, login=None):
        peer = json.loads(config.read_bytes()) if config.exists() else {}
        self.host = peer.get("host")
        # Legacy peer files only identify the destination of a multiplexed
        # connection. An explicit port opts in to creating a new master.
        self.port = peer.get("port") if not login else None
        if self.port is not None and (
            type(self.port) is not int or not 1 <= self.port <= 65535
        ):
            raise ValueError("Проверьте порт SSH в peer.json")
        self.login = login or (self.host if self.port else None)
        for host in (self.host, self.login):
            if host and not re.fullmatch(r"[\w][\w.@-]*", host):
                raise ValueError("Проверьте имя SSH-хоста")
        self.path = Path(peer["socket"]).expanduser() if peer.get("socket") else None
        self.child = None
        self.added = False
        self.connected = False
        self.failed = False
        self.stop = threading.Event()
        self.status = "connecting"

    def control(self, action):
        args = ["ssh", "-S", str(self.path), "-o", "ProxyCommand=false", "-O", action]
        if action != "check":
            args += ["-L", FORWARD]
        return (
            subprocess.run(
                [*args, self.host],
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).returncode
            == 0
        )

    def connect(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        args = [
            "ssh",
            "-MN",
            "-T",
            "-a",
            "-x",
            "-S",
            str(self.path),
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ControlPersist=no",
            "-o",
            "ForkAfterAuthentication=no",
        ]
        if self.port:
            args += ["-p", str(self.port)]
        if not sys.stdin.isatty():
            args += ["-o", "BatchMode=yes"]
        else:
            print(
                "Подключение по SSH. Если OpenSSH запросит пароль, введите его здесь.",
                flush=True,
            )
        # OpenSSH reads from the controlling terminal, never from the web API.
        self.child = subprocess.Popen(
            [*args, "-L", FORWARD, self.login],
            env=dict(os.environ, SSH_ASKPASS_REQUIRE="never"),
        )

    def check_editor(self):
        if available():
            self.status = "online"
        elif self.status == "online":
            self.status = "checking"
        else:
            self.status = "unavailable"

    def update(self):
        if self.child and self.child.poll() is not None:
            self.child = None
            # Do not loop on rejected credentials. A dropped live session gets
            # one new login attempt, not a password prompt on every health check.
            self.failed = not self.connected
            self.connected = False
        if listening():
            self.connected = True
            self.failed = False
            self.check_editor()
            return
        if not self.host or not self.path:
            self.status = "manual"
            return
        if self.path.is_socket() and self.control("check"):
            if self.control("forward"):
                self.added = True
                self.check_editor()
            else:
                self.status = "unavailable"
            return
        self.added = False
        if not self.login:
            self.status = "manual"
            return
        if self.failed:
            self.status = "failed"
            return
        if not self.child:
            self.connected = False
            self.connect()
        self.status = "connecting"

    def monitor(self):
        while not self.stop.is_set():
            try:
                self.update()
            except (OSError, subprocess.TimeoutExpired):
                log.exception("Не удалось проверить SSH-туннель")
                self.status = "failed"
                self.failed = True
            self.stop.wait(1 if self.status in ("connecting", "checking") else 5)

    def __enter__(self):
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        if self.child and self.child.poll() is None:
            self.child.terminate()
            self.child.wait(timeout=5)
        elif self.added:
            self.control("cancel")
