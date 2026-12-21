# SPDX-License-Identifier: Apache-2.0
"""Exercise the native SAPI engine against a local test double, without playback."""

import io
import os
import sys
import json
import wave
import threading
import subprocess
from pathlib import Path
from typing import ClassVar
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

JOB = "/v1/speak/jobs/" + "a" * 32
PHRASE = "The fallback voice is ready."


def fixture_wave() -> bytes:
    """Produce a nonzero PCM24 stereo signal with a predictable frame count."""
    stream = io.BytesIO()
    wav = wave.Wave_write(stream)
    try:
        wav.setparams((2, 3, 48000, 0, "NONE", "not compressed"))
        wav.writeframes((b"\x00\x00\x20" * 2) * 4800)
    finally:
        wav.close()
    return stream.getvalue()


class Fixture(BaseHTTPRequestHandler):
    """Serve the existing Celune job contract for a single bridge client."""

    mode = "ready"
    posts: ClassVar[list[str]] = []
    cancelled: ClassVar[list[str]] = []
    speeds: ClassVar[list[float]] = []
    user_agents: ClassVar[list[str]] = []

    def do_POST(self) -> None:
        """Accept a valid no-playback job or cancel the exact accepted job."""
        self.user_agents.append(self.headers.get("User-Agent", ""))
        if self.path == JOB + "/cancel":
            self.cancelled.append(self.path)
            self.send_response(204)
            self.end_headers()
            return
        assert self.path == "/v1/speak/async"
        length = int(self.headers["Content-Length"])
        job = json.loads(self.rfile.read(length))
        if "speed" in job:
            self.speeds.append(job.pop("speed"))
        assert job == {
            "content": PHRASE,
            "save": False,
            "response_format": "wav",
        }
        self.posts.append(self.mode)
        self.send_response(409 if self.mode == "busy" else 202)
        self.send_header("Location", JOB)
        self.end_headers()

    def do_GET(self) -> None:
        """Return a known signal or leave the request pending."""
        self.user_agents.append(self.headers.get("User-Agent", ""))
        if self.path == "/v1/version":
            data = (
                b'{"version":"Celune 5.4"}'
                if self.mode != "other"
                else b'{"version":"Other 1"}'
            )
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        assert self.path == JOB
        if self.mode == "pending":
            self.send_response(202)
            self.end_headers()
            return
        data = fixture_wave()
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _run_smoke(build: Path) -> None:
    """Check no-service fallback, native output, busy fallback, and cancellation."""
    exe = build / "CeluneSapiSmoke.exe"
    dll = build / "CeluneSapi.dll"
    env = os.environ.copy()
    Fixture.mode = "ready"
    Fixture.posts.clear()
    Fixture.cancelled.clear()
    Fixture.speeds.clear()
    Fixture.user_agents.clear()

    def run(*extra: str) -> dict[str, str]:
        output = subprocess.check_output(
            [str(exe), str(dll), *extra], text=True, timeout=16, env=env
        )
        print(output.strip())
        return dict(field.split("=", 1) for field in output.split())

    # Hold the test port closed to clients while measuring failure to connect.
    with HTTPServer(("127.0.0.1", 0), Fixture, bind_and_activate=False) as server:
        server.server_bind()
        env["CELUNE_SAPI_PORT"] = str(server.server_port)
        baseline = run()
        assert int(baseline["bytes"]) > 0
        assert run("--abort")["bytes"] == "0"
        server.server_activate()
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            active = run()
            assert (active["rate"], active["channels"], active["bits"]) == (
                "48000",
                "2",
                "16",
            )
            expected = 4800 * 2 * 2
            assert (
                int(active["bytes"]) == expected and active["hash"] != baseline["hash"]
            )
            for step in range(-10, 11):
                assert run(str(step))["hash"] == active["hash"]
            assert Fixture.speeds == [1.0] + [n / 100 for n in range(80, 121, 2)]
            assert run("-20")["hash"] == active["hash"]
            assert run("20")["hash"] == active["hash"]
            assert Fixture.speeds[-2:] == [0.8, 1.2]
            Fixture.mode = "other"
            assert run()["hash"] == baseline["hash"]
            Fixture.mode = "busy"
            assert run()["hash"] == baseline["hash"]
            Fixture.mode = "pending"
            assert run()["hash"] == baseline["hash"]
            assert Fixture.posts == ["ready"] * 24 + ["busy", "pending"]
            assert Fixture.cancelled == [JOB + "/cancel"]
            assert Fixture.user_agents
            assert set(Fixture.user_agents) == {"Celune-SAPI/1"}
        finally:
            server.shutdown()
            worker.join()


def main() -> None:
    """Run the SAPI smoke check from a built output directory."""
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python test_bridge.py <build directory>")
    _run_smoke(Path(sys.argv[1]).resolve())


def test_sapi_bridge_smoke() -> None:
    """Exercise the SAPI bridge when a Windows build directory is provided."""
    if sys.platform != "win32":
        pytest.skip("The SAPI bridge smoke test requires Windows.")
    build_directory = os.environ.get("CELUNE_SAPI_BUILD_DIR")
    if not build_directory:
        pytest.skip("Set CELUNE_SAPI_BUILD_DIR to the SAPI build output directory.")
    build = Path(build_directory).resolve()
    missing = [
        path.name
        for path in (build / "CeluneSapiSmoke.exe", build / "CeluneSapi.dll")
        if not path.is_file()
    ]
    if missing:
        pytest.fail(f"SAPI smoke build is missing: {', '.join(missing)}")
    _run_smoke(build)


if __name__ == "__main__":
    main()
