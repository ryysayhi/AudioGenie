"""Recheck archived examples with real WAV fitting and a simulated audio listener."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.plan import write
from scripts import review_saved as saved


class ReviewSaved(TestCase):
    def setUp(self):
        tmp = saved.ROOT.parent / ".tmp"
        tmp.mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=tmp)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.case = self.root / "archive" / "sample"
        self.case.mkdir(parents=True)
        self.stdout = StringIO()
        self.stderr = StringIO()
        self.listener = mock.Mock(available={"listener": "http://127.0.0.1:8320"})
        self.listener.listen.side_effect = self.listen

    def wav(self, filename, duration):
        path = self.case / filename
        rate = 8000
        sf.write(path, 0.03 * np.sin(np.arange(round(duration * rate)) * 0.15), rate)
        return str(path)

    def listen(self, wav, question):
        if question.startswith("Listen without"):
            result = {"sounds": [{"start": 0, "end": 2, "sound": "Rain"}]}
        elif question.startswith("Listen again"):
            result = {
                "covered": [
                    dict(
                        id="rain",
                        index=0,
                        start=0,
                        end=2,
                        quality=0.9,
                        confidence=0.9,
                        evidence="Rain",
                    )
                ]
            }
        elif question.startswith("Transcribe"):
            result = {"transcript": "请用低沉男声"}
        else:
            result = dict(
                observations="Clear",
                scores=dict(quality=0.8, alignment=0.9, aesthetics=0.95),
            )
        return json.dumps(result)

    def fixture(self, kind, duration, seconds):
        target = dict(
            id="take",
            audio_type=kind,
            start_time=0,
            end_time=duration,
            description="test",
        )
        if kind == "speech":
            target.update(text="你好", instruction="请用低沉男声")
        rain = dict(
            id="rain",
            audio_type="sound_effect",
            start_time=2,
            end_time=4,
            description="Rain",
        )
        write(self.case / "original.jsonl", [rain, target])
        write(
            self.case / "v2a.json",
            [dict(start=2, end=4, wav=self.wav("rain.wav", 2), accepted=[])],
        )
        selected = self.wav("selected.wav", seconds)
        nodes = [
            dict(event=target),
            dict(type="generation", args={}, wav=str(self.case / "unused.wav")),
            dict(type="refinement", model="saved", parent=1, wav=selected),
        ]
        result = dict(
            node=2,
            nodes=nodes,
            wav=selected,
            scores=dict(quality=0.9, alignment=0.2, aesthetics=0.8),
        )
        write(self.case / "stage3_output.json", {"results": {"take": result}})

    def run_review(self, *options):
        with (
            mock.patch.object(saved, "ROOT", self.root),
            mock.patch.object(saved, "Services", return_value=self.listener) as connect,
            mock.patch.dict(os.environ, AG_LISTENER_URL="http://127.0.0.1:8320"),
            redirect_stdout(self.stdout),
            redirect_stderr(self.stderr),
        ):
            status = saved.main([*options, str(self.case)])
        connect.assert_called_once_with(["listener"])
        self.listener.render.assert_not_called()
        summary = Path(self.stdout.getvalue().splitlines()[-1])
        self.assertEqual(summary.parent.parent, self.root / "outputs")
        row = json.loads(summary.read_text())["cases"][0]
        report = (
            json.loads(Path(row["report"]).read_text()) if "report" in row else None
        )
        return status, row, report

    def test_archived_layers_are_resolved_relative_to_the_case(self):
        source = self.wav("bed.wav", 1)
        voice = self.wav("voices.wav", 1)
        layers = [dict(wav=source), dict(wav="voices.wav", verify_source=True)]
        node = dict(
            action="layers", layer_plan=dict(layers=layers, group_voice_layer=2)
        )
        plan = saved.saved_layers(self.case, node)
        self.assertEqual([x["wav"] for x in plan["layers"]], [source, voice])
        self.assertTrue(plan["layers"][1]["verify_source"])
        self.assertEqual(plan["group_voice_layer"], 2)
        self.assertEqual(layers[1]["wav"], "voices.wav")
        self.assertIsNone(saved.saved_layers(self.case, dict(node, action="generate")))

    def test_layers_cannot_reference_another_run_or_skip_the_manifest(self):
        self.fixture("sound_effect", 1, 1)
        data = self.case / "stage3_output.json"
        record = json.loads(data.read_text())
        node = record["results"]["take"]["nodes"][2]
        node["action"] = "layers"
        with self.assertRaises(ValueError):
            saved.saved_layers(self.case, node)
        other = self.case.parent / "other.wav"
        other.write_bytes((self.case / "selected.wav").read_bytes())
        node["layer_plan"] = dict(
            layers=[dict(wav="rain.wav"), dict(wav="../other.wav")]
        )
        write(data, record)
        with mock.patch.object(saved, "evaluate") as evaluate:
            status, row, report = self.run_review()
        evaluate.assert_not_called()
        self.assertEqual(status, 1)
        self.assertIn("../other.wav", report["takes"]["take"]["error"])
        self.assertEqual(row["new_pass"], 0)

    def test_v2a_only_needs_no_stage3_and_writes_residual_intervals(self):
        self.fixture("speech", 1, 1)
        (self.case / "stage3_output.json").unlink()
        old = {p: p.read_bytes() for p in self.case.rglob("*") if p.is_file()}
        self.listener.listen.side_effect = [
            json.dumps(dict(sounds=[dict(start=0, end=1, sound="Rain")])),
            self.listen(None, "Listen again"),
        ]
        with mock.patch.object(saved, "evaluate") as evaluate:
            status, row, report = self.run_review("--v2a-only")
        self.assertEqual(status, 0)
        evaluate.assert_not_called()
        self.assertEqual(self.listener.listen.call_count, 2)
        self.assertFalse(report["takes"])
        self.assertEqual(report["old_coverage"]["uncovered"], ["rain"])
        self.assertEqual(report["new_coverage"]["partially_covered"], ["rain"])
        self.assertEqual(report["new_coverage"], row["new_coverage"])
        self.assertIn("原结果", self.stdout.getvalue())
        self.assertIn("未覆盖 ['rain']", self.stdout.getvalue())
        self.assertIn("复听结果", self.stdout.getvalue())
        self.assertIn("部分覆盖 ['rain']", self.stdout.getvalue())
        pending = Path(row["pending"])
        self.assertEqual(pending, Path(row["report"]).with_name("pending.jsonl"))
        self.assertEqual(report["pending"], str(pending))
        events = saved.Plan.read(pending).events
        self.assertEqual(
            [(e.id, e.start_time, e.end_time) for e in events],
            [("rain", 3, 4), ("take", 0, 1)],
        )
        self.assertEqual(
            old, {p: p.read_bytes() for p in self.case.rglob("*") if p.is_file()}
        )

    def test_v2a_only_all_covered_writes_empty_pending_even_with_invalid_stage3(self):
        self.fixture("speech", 1, 1)
        original = self.case / "original.jsonl"
        original.write_text(original.read_text().splitlines()[0] + "\n")
        (self.case / "stage3_output.json").write_text("invalid JSON")
        status, row, report = self.run_review("--v2a-only")
        self.assertEqual(status, 0)
        self.assertEqual(report["new_coverage"]["fully_covered"], ["rain"])
        self.assertIn("完全覆盖 ['rain']", self.stdout.getvalue())
        self.assertEqual(Path(row["pending"]).read_bytes(), b"")

    def test_cross_window_recheck_runs_before_coverage_in_both_modes(self):
        event = dict(
            id="pass",
            audio_type="sound_effect",
            start_time=0.5,
            end_time=10,
            description="Motor approaching. At 00:05 it rushes past.",
        )
        write(self.case / "original.jsonl", [event])
        write(self.case / "stage3_output.json", {"results": {}})
        x = np.geomspace(0.01, 0.4, 40000) * np.sin(np.arange(40000) * 0.1)
        sf.write(self.case / "first.wav", x, 8000)
        self.wav("next.wav", 5)
        write(
            self.case / "v2a.json",
            [
                dict(start=0, end=5, wav="first.wav", accepted=[]),
                dict(start=5, end=10, wav="next.wav", accepted=[]),
            ],
        )
        original = {p: p.read_bytes() for p in self.case.rglob("*") if p.is_file()}

        def check(verdict):
            reply = dict(
                pair=0,
                verdict=verdict,
                confidence=0.92,
                evidence="Increasingly loud low hum",
            )
            return json.dumps(dict(checks=[reply]))

        sound = dict(start=0, end=5, kind="effect", sound="Mechanical whine")
        onset = dict(sound, end=4.5, sound="A growing rumble")
        proposal = dict(
            id="pass",
            index=0,
            end=5,
            quality=0.9,
            confidence=0.95,
            evidence="A thin ringing sound",
        )
        for options, verdict in [(("--v2a-only",), "same"), ((), "different")]:
            with self.subTest(options=options):
                replies = []
                for start, judgment in [(0.5, "different"), (0, "same")]:
                    replies += [
                        json.dumps(dict(sounds=[sound])),
                        json.dumps(dict(covered=[dict(proposal, start=start)])),
                        check(judgment),
                    ]
                replies += [
                    json.dumps(dict(level_change="rising", sounds=[onset])),
                    check(verdict),
                ]
                self.listener.listen.reset_mock()
                self.listener.listen.side_effect = replies
                status, row, report = self.run_review(*options)
                self.assertEqual(status, 0)
                self.assertEqual(self.listener.listen.call_count, 8)
                first, later = report["windows"]
                self.assertEqual(first["opening_check"]["accepted"], verdict == "same")
                self.assertEqual(len(later["accepted"]), 1)
                self.assertEqual(first["old"]["wav"], "first.wav")
                for review in first["reviews"][-2:]:
                    clip = Path(review["wav"])
                    self.assertEqual(clip.parent, Path(row["report"]).parent / "v2a")
                    self.assertEqual(review["window_interval"], [0.5, 5])
                    np.testing.assert_array_equal(
                        sf.read(clip)[0], sf.read(self.case / "first.wav")[0][4000:]
                    )
                if verdict == "same":
                    self.assertEqual(row["new_coverage"]["fully_covered"], ["pass"])
                    self.assertEqual(Path(row["pending"]).read_bytes(), b"")
                else:
                    self.assertEqual(row["new_coverage"]["partially_covered"], ["pass"])
                    self.assertFalse(first["accepted"])
                self.assertEqual(
                    original,
                    {p: p.read_bytes() for p in self.case.rglob("*") if p.is_file()},
                )

    def test_v2a_only_missing_or_empty_archive_fails_explicitly(self):
        for content in (None, "", "[]"):
            with self.subTest(content=content):
                if content is not None:
                    (self.case / "v2a.json").write_text(content)
                status, row, report = self.run_review("--v2a-only")
                self.assertEqual(status, 1)
                self.assertIn("v2a.json", row["errors"][0])
                self.assertIn(row["errors"][0], self.stderr.getvalue())
                self.assertIsNone(report)
        self.listener.listen.assert_not_called()

    def test_saved_window_and_selected_speech_only(self):
        self.fixture("speech", 1, 1.8)
        old = {p: p.read_bytes() for p in self.case.rglob("*") if p.is_file()}
        status, row, report = self.run_review()
        self.assertEqual(status, 0)
        self.assertEqual(row["old_coverage"]["uncovered"], ["rain"])
        self.assertEqual(row["new_coverage"]["fully_covered"], ["rain"])
        self.assertEqual(report["windows"][0]["accepted"][0]["start"], 2)
        take = report["takes"]["take"]
        self.assertEqual(take["old"]["issues"], ["alignment"])
        self.assertIn("spoken_instruction", take["new"]["issues"])
        self.assertEqual(take["fit"]["fit"], "tempo")
        self.assertLessEqual(take["fit"]["duration"], 1)
        self.assertTrue(
            Path(take["fit"]["wav"]).is_relative_to(Path(row["report"]).parent)
        )
        self.assertEqual(self.listener.listen.call_count, 4)
        self.assertEqual(
            old, {p: p.read_bytes() for p in self.case.rglob("*") if p.is_file()}
        )

    def test_split_wavs_stay_in_new_directory(self):
        self.fixture("sound_effect", 31, 31)
        status, row, report = self.run_review()
        self.assertEqual(status, 0)
        self.assertEqual(row["new_pass"], 1)
        take = report["takes"]["take"]
        self.assertEqual(len(take["new"]["parts"]), 2)
        for trace in take["reviews"]:
            wav = Path(trace["wav"])
            self.assertTrue(wav.is_relative_to(Path(row["report"]).parent))
            self.assertLessEqual(sf.info(wav).duration, 30)

    def test_failed_listener_retains_raw_replies(self):
        self.fixture("sound_effect", 1, 1)
        self.listener.listen.side_effect = None
        self.listener.listen.return_value = "bad reply"
        status, row, report = self.run_review()
        self.assertEqual(status, 1)
        self.assertEqual(len(row["errors"]), 2)
        self.assertEqual(report["takes"]["take"]["reviews"][0]["answer"], "bad reply")

    def test_remote_endpoint_rejected_before_connecting(self):
        with (
            mock.patch.dict(os.environ, AG_LISTENER_URL="https://example.org"),
            mock.patch.object(saved, "Services") as connect,
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit),
        ):
            saved.main([str(self.case)])
        connect.assert_not_called()
