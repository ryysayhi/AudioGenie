"""CLI integration across actual loopback servers, using small deterministic model stand-ins."""

from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.media import ffmpeg, validate_wav, video_duration
from audiogenie.serve import make_server
from scripts import export_trace


@contextmanager
def serve(server):
    with server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


class Stub:
    def __init__(self):
        self.requests = []

    def generate(self, request, output):
        self.requests.append(request)
        duration = request["duration"]
        data = np.random.default_rng(7).normal(0, 0.05, round(duration * 16000))
        sf.write(output, data, 16000)

    def listen(self, audio, question):
        self.requests.append(question)
        assert validate_wav(audio) > 0
        if "Listen without" in question:
            result = {
                "sounds": [
                    dict(start=0, end=2, sound="rain"),
                    dict(start=0.4, end=0.6, sound="click"),
                ]
            }
        elif "Listen again to this WAV" in question:
            result = {
                "covered": [
                    dict(
                        index=i,
                        id=name,
                        start=a,
                        end=b,
                        confidence=0.9,
                        quality=0.9,
                        evidence=name,
                    )
                    for i, (name, a, b) in enumerate(
                        [("rain", 0, 2), ("click", 0.4, 0.6)]
                    )
                ],
                "rejected": {"wind": "No wind"},
            }
        else:
            result = {
                "observations": "wind",
                "scores": {"quality": 0.85, "alignment": 0.83, "aesthetics": 0.8},
            }
        return "Window starts at 0.000s. " + json.dumps(result)


class MockPlanner(BaseHTTPRequestHandler):
    def send(self, obj):
        content = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        assert self.path == "/v1/models"
        self.send({"data": [{"id": "Qwen3.5-9B"}]})

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert (
            body["model"] == "Qwen3.5-9B"
            and not body["chat_template_kwargs"]["enable_thinking"]
        )
        system, user = body["messages"]
        role = system["content"]
        if "audio planner" in role or "planning supervisor" in role:
            assert user["content"][1]["image_url"]["url"].startswith(
                "data:image/jpeg;base64,"
            )
            result = {
                "visual_caption": "Street",
                "events": [
                    dict(
                        id=name,
                        audio_type="sound_effect",
                        description=name,
                        start_time=a,
                        end_time=b,
                    )
                    for name, a, b in [
                        ("rain", 0, 2),
                        ("click", 0.4, 0.6),
                        ("wind", 0, 1),
                    ]
                ],
            }
        elif "Foley pass" in role or "audio supervisor" in role:
            raise AssertionError("Planner must not evaluate the audio")
        else:
            result = {"updates": []}
        self.send({"choices": [{"message": {"content": json.dumps(result)}}]})


class LocalStack(TestCase):
    def test_video_first_through_run_py(self):
        with ExitStack() as stack:
            folder = Path(stack.enter_context(TemporaryDirectory()))
            llm = stack.enter_context(
                serve(ThreadingHTTPServer(("127.0.0.1", 0), MockPlanner))
            )
            listener, generator = Stub(), Stub()
            hear = stack.enter_context(serve(make_server("listener", listener, 0)))
            generate = stack.enter_context(serve(make_server("MMAudio", generator, 0)))
            video = folder / "test video.mp4"
            ffmpeg(
                "-f",
                "lavfi",
                "-i",
                "color=black:s=96x96:r=24:d=2",
                "-threads",
                1,
                video,
            )
            env = dict(
                os.environ,
                LLM_BASE_URL=llm + "/v1",
                AG_MMAUDIO_URL=generate,
                AG_LISTENER_URL=hear,
                AG_JSON_MODE="auto",
            )
            env.pop("LLM_MODEL", None)
            env.pop("LLM_API_KEY", None)
            env.pop("LLM_PROVIDER", None)
            env.pop("AG_LISTENER_URLS", None)
            out = folder / "output"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve().parents[1] / "run.py"),
                "--video",
                str(video),
                "--outdir",
                str(out),
                "--text",
                "rain, click, wind",
            ]
            response = json.loads(subprocess.check_output(cmd, env=env, timeout=120))
            self.assertEqual(response["residual"], 1)
            self.assertEqual(len(generator.requests), 2)
            self.assertEqual(len(listener.requests), 3)
            self.assertEqual(generator.requests[0]["video"], str(video))
            self.assertNotIn("video", generator.requests[1])
            self.assertEqual(generator.requests[1]["prompt"], "wind")
            self.assertEqual(
                json.loads((out / "pending.jsonl").read_text())["id"], "wind"
            )
            self.assertEqual(
                len(json.loads((out / "stage3_mix_segments.json").read_text())), 2
            )
            self.assertEqual(video_duration(response["mixed"]["video"]), 2)
            html = folder / "trace.html"
            with (
                mock.patch.object(export_trace, "PROJECT", folder.resolve()),
                mock.patch.object(
                    sys, "argv", ["export_trace.py", str(out), "--output", str(html)]
                ),
            ):
                export_trace.main()
            report = html.read_text()
            self.assertIn('"auto_plan":true', report)
            self.assertIn('"case":"output"', report)
            self.assertIn('"master":', report)
            self.assertIn("wind", report)
