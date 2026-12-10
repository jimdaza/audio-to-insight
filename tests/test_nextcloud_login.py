"""Logging in to Nextcloud in the browser (Login Flow v2, owner's request,
2026-10-26): nobody creates an app password or copies a WebDAV address by
hand. scripts/nextcloud_login.sh against a stand-in Nextcloud on this
machine.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "nextcloud_login.sh"
PASSWORD = "a b$c'd\"e"  # an app password with every awkward character
USER_ID = "8F2A 11 x/y"  # DKFZ's IDs are long and not the name


class _Nextcloud(BaseHTTPRequestHandler):
    polls_until_granted = 2
    login_flow = True
    seen: ClassVar[list[str]] = []

    def log_message(self, *args):
        pass

    def _json(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        data = self.rfile.read(length).decode()
        base = f"http://127.0.0.1:{self.server.server_port}"
        if self.path == "/index.php/login/v2":
            if not self.login_flow:
                return self._json(404, {})
            return self._json(
                200,
                {
                    "poll": {"token": "T0KEN", "endpoint": f"{base}/login/v2/poll"},
                    "login": f"{base}/login/v2/flow/abc",
                },
            )
        if self.path == "/login/v2/poll":
            self.seen.append(data)
            if len(self.seen) < self.polls_until_granted:
                return self._json(404, {})
            return self._json(
                200,
                {"server": base, "loginName": "jdoe", "appPassword": PASSWORD},
            )
        return self._json(404, {})

    def do_GET(self):
        if self.path.startswith("/ocs/v1.php/cloud/user"):
            ok = self.headers.get("OCS-APIRequest") == "true"
            return self._json(200 if ok else 400, {"ocs": {"data": {"id": USER_ID}}})
        return self._json(404, {})


@pytest.fixture
def nextcloud():
    _Nextcloud.seen = []
    _Nextcloud.login_flow = True
    server = HTTPServer(("127.0.0.1", 0), _Nextcloud)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _login(server):
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", "/tmp"),
        "A2I_POLL_SECONDS": "0",
        "A2I_LOGIN_WAIT_SECONDS": "5",
        # Forwarded from the harness (conftest.py: no browser windows); the
        # rest of this env stays deliberately minimal.
        "AUDIO_TO_INSIGHT_NO_BROWSER": os.environ.get(
            "AUDIO_TO_INSIGHT_NO_BROWSER", "0"
        ),
    }
    return subprocess.run(
        ["bash", str(SCRIPT), server],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=60,
    )


def test_a_browser_login_gives_the_three_values(nextcloud):
    result = _login(nextcloud)
    assert result.returncode == 0, result.stderr
    assert "Grant access" in result.stderr
    assert _Nextcloud.seen[0] == "token=T0KEN"
    # setup.sh evals the output: the values come back exactly.
    shown = subprocess.run(
        [
            "bash",
            "-c",
            result.stdout + 'printf "%s\\n%s\\n%s" "$NC_USER" "$NC_PASS" "$NC_URL"',
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    assert shown == [
        "jdoe",
        PASSWORD,
        f"{nextcloud}/remote.php/dav/files/8F2A%2011%20x/y/",
    ]
    # The app password appears only in the assignments, never on stderr.
    assert PASSWORD not in result.stderr


def test_a_server_without_the_login_flow_says_so(nextcloud):
    _Nextcloud.login_flow = False
    result = _login(nextcloud)
    assert result.returncode == 3 and result.stdout == ""


def test_no_answer_says_to_check_the_network():
    result = _login("http://127.0.0.1:9")  # nothing listens there
    assert result.returncode == 1 and "VPN" in result.stderr


def test_a_login_never_granted_stops(nextcloud):
    _Nextcloud.polls_until_granted = 10**9
    try:
        result = _login(nextcloud)
    finally:
        _Nextcloud.polls_until_granted = 2
    assert result.returncode == 1 and "No login within" in result.stderr
