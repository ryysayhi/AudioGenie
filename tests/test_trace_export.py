"""Exercise the self-contained report without running encoders or model workers."""

import base64
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from scripts import export_trace


class TraceExport(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for name in ("thumb.jpg", "poster.jpg", "first.webm"):
            (self.root / name).write_bytes(b"preview")
        self.row = dict(
            case="ambient",
            outdir=str(self.root),
            video=str(self.root / "clip.mp4"),
            duration=10,
            event_counts={"sound_effect": 1},
            status="partial",
            plan=str(self.root / "plan.jsonl"),
        )
        Path(self.row["video"]).write_bytes(b"test video")
        self.event = dict(
            id="wind",
            audio_type="sound_effect",
            start_time=0,
            end_time=10,
            volume_db=-12,
            description="Wind and leaves",
        )
        for name in ("plan", "original"):
            (self.root / f"{name}.jsonl").write_text(json.dumps(self.event))
        self.files = []
        for i in range(5):
            wav = self.root / f"clip_{i}.wav"
            sf.write(wav, np.sin(np.arange(1600) * 0.1) * (i + 1) / 10, 8000)
            self.files.append(str(wav))
        self.layers = dict(
            applied=True,
            request={"data": "Wind and leaves"},
            response={"layers": ["Wind", "Leaves"]},
            layers=[
                dict(wav=wav, args={"prompt": prompt}, rms=0.1, gain_db=-i * 6)
                for i, (wav, prompt) in enumerate(zip(self.files, ["Wind", "Leaves"]))
            ],
        )
        self.nodes = [
            dict(type="initial", event=self.event),
            dict(
                type="generation",
                action="layers",
                model="MMAudio",
                layer_plan=self.layers,
                wav=self.files[2],
            ),
            dict(
                type="refinement",
                action="motion",
                model="MMAudio",
                parent=1,
                args=dict(
                    input=self.files[2],
                    direction="rise",
                    before_delta_db=1,
                    after_delta_db=15,
                ),
                wav=self.files[3],
            ),
        ]
        self.window = dict(
            start=5,
            end=10,
            accepted=[],
            opening_check=dict(
                id="wind",
                level_change_db=10,
                level_change="rising",
                accepted=False,
                window_interval=[0.2, 5],
            ),
            reviews=[
                dict(
                    opening_pass=True,
                    wav=self.files[4],
                    window_interval=[0.2, 5],
                    question="Listen",
                    answer="No match",
                )
            ],
        )

    def export(self):
        results = dict(wind=dict(nodes=self.nodes, node=1, accepted=False))
        (self.root / "stage3_output.json").write_text(json.dumps(dict(results=results)))
        (self.root / "v2a.json").write_text(json.dumps([self.window]))
        archive = export_trace.Archive()
        with (
            mock.patch.object(export_trace, "PROJECT", self.root),
            mock.patch.object(export_trace, "prepare", return_value=self.root),
            mock.patch.object(
                export_trace, "preview_encoder", return_value=("stub", "webm")
            ),
        ):
            data = export_trace.case_data(
                self.root / "summary.json", self.row, archive, self.root
            )
        path = self.root / "report.html"
        archive.render(dict(cases=[data], stats=None), path)
        html = path.read_text()
        payload = json.loads(re.search(r'id="data">(.*?)</script>', html).group(1))
        return html, payload

    def test_layers_opening_and_motion_are_playable_offline(self):
        self.layers["request"]["data"] = "</script><img>"
        html, payload = self.export()
        saved = payload["cases"][0]
        self.assertEqual(saved["s3"]["results"]["wind"]["nodes"], self.nodes)
        self.assertEqual(saved["wins"], [self.window])
        self.assertNotIn("</script><img>", html)
        for wav in self.files:
            key = payload["alias"][wav]
            self.assertEqual(payload["assets"][key]["mime"], "audio/wav")
            (body,) = re.findall(f'id="{key}">(.*?)</script>', html)
            self.assertEqual(base64.b64decode(body), Path(wav).read_bytes())

    def test_incomplete_layers_do_not_break_the_rest_of_the_report(self):
        missing, corrupt = self.files[:2]
        Path(missing).unlink()
        Path(corrupt).write_bytes(b"bad WAV")
        self.layers["layers"].extend([None, {}, {"wav": ["bad"]}])
        self.nodes[1].update(error="Synthesis failed")
        self.window["reviews"][0].pop("wav")
        _, payload = self.export()
        self.assertNotIn(missing, payload["alias"])
        self.assertNotIn(corrupt, payload["alias"])
        self.assertIn(self.files[3], payload["alias"])
        self.assertEqual(len(payload["assets"]), 5)

    def test_independent_ending_review_includes_the_exact_excerpt(self):
        self.window = dict(start=0, end=5, accepted=[])
        self.nodes[1]["evaluation"] = {"fade_check": {"wav": self.files[4]}}
        _, payload = self.export()
        self.assertIn(self.files[4], payload["alias"])

    def test_legacy_generation_needs_no_layer_plan_or_opening(self):
        self.nodes = [
            self.nodes[0],
            dict(
                type="generation",
                action="generate",
                model="MMAudio",
                wav=self.files[0],
            ),
        ]
        self.window = dict(start=0, end=5, accepted=[])
        _, payload = self.export()
        self.assertEqual(len(payload["assets"]), 4)
        self.assertIn(self.files[0], payload["alias"])
