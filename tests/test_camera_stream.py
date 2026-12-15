import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from jetbot.camera_stream import FrameBroadcaster, ThreadedHTTPServer, make_handler_class, parse_arguments
from pc.run import MjpegStreamReader, resolve_jetbot_camera_url


class CameraStreamTests(unittest.TestCase):
    def test_resolve_jetbot_camera_url(self):
        self.assertIsNone(resolve_jetbot_camera_url(None, "10.14.63.130"))
        self.assertEqual(
            resolve_jetbot_camera_url("auto", "10.14.63.130"),
            "http://10.14.63.130:8080/stream.mjpg",
        )
        self.assertEqual(
            resolve_jetbot_camera_url("http://127.0.0.1:9000/stream.mjpg", "10.14.63.130"),
            "http://127.0.0.1:9000/stream.mjpg",
        )
        with self.assertRaises(ValueError):
            resolve_jetbot_camera_url("ftp://10.14.63.130/stream.mjpg", "10.14.63.130")

    def test_camera_stream_cli_defaults(self):
        args = parse_arguments([])
        self.assertEqual(args.host, "0.0.0.0")
        self.assertEqual(args.port, 8080)
        self.assertEqual(args.width, 320)
        self.assertEqual(args.height, 240)
        self.assertEqual(args.fps, 15)
        self.assertEqual(args.quality, 65)

    def test_end_to_end_mjpeg_stream_and_reader(self):
        fake_camera = SimpleNamespace(value=b"frame-1")

        def fake_encoder(frame):
            return b"\xff\xd8" + frame + b"\xff\xd9"

        broadcaster = FrameBroadcaster(fake_camera, fake_encoder, fps=50)
        broadcaster.start()
        server = ThreadedHTTPServer(("127.0.0.1", 0), make_handler_class(broadcaster))
        port = server.server_address[1]
        server_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        server_thread.start()

        reader = MjpegStreamReader("http://127.0.0.1:{0}/stream.mjpg".format(port), timeout=2.0, reconnect_delay=0.1)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open("http://127.0.0.1:{0}/health".format(port), timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.read(), b"ok\n")

            reader.start()
            deadline = time.monotonic() + 3.0
            frame = None
            status = None
            while time.monotonic() < deadline:
                frame, status = reader.get_frame()
                if frame is not None:
                    break
                time.sleep(0.02)
            self.assertEqual(status, "live")
            self.assertEqual(frame, b"\xff\xd8frame-1\xff\xd9")

            # Verify subsequent updated frame replaces the old one.
            fake_camera.value = b"frame-2"
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                frame, _ = reader.get_frame()
                if frame == b"\xff\xd8frame-2\xff\xd9":
                    break
                time.sleep(0.02)
            self.assertEqual(frame, b"\xff\xd8frame-2\xff\xd9")

            with opener.open("http://127.0.0.1:{0}/snapshot.jpg".format(port), timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.read(), b"\xff\xd8frame-2\xff\xd9")
        finally:
            reader.stop()
            broadcaster.stop()
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=2.0)

    def test_camera_stream_loads_official_jetbot_package_without_shadowing(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = Path(tmpdir) / "jetbot"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text(
                "class Camera:\n"
                "    @staticmethod\n"
                "    def instance(width=320, height=240, fps=15):\n"
                "        return (width, height, fps)\n",
                encoding="utf-8",
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = tmpdir
            script = (
                "import sys; sys.path.insert(0, {script_dir!r}); "
                "import camera_stream; "
                "assert camera_stream._load_jetbot_camera(320, 240, 15) == (320, 240, 15)"
            ).format(script_dir=str(repo_root / "jetbot"))
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)


if __name__ == "__main__":
    unittest.main()
