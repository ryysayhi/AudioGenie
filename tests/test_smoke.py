"""Offline replay of an interrupted smoke test with a legacy listener."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.review import CRITIC
from audiogenie.sound_effect import LISTEN, video_request
from audiogenie.tools import EmptyAudioReview
from scripts import smoke


class SmokeReplay(TestCase):
    def setUp(self):
        tmp = Path(__file__).resolve().parents[2] / ".tmp"
        tmp.mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=tmp)
        self.addCleanup(folder.cleanup)
        self.old, self.new = Path(folder.name) / "old", Path(folder.name) / "new"
        self.old.mkdir()
        self.plan = {"model": "mock", "planner": {"caption": "test"}}
        for key, (model, request) in smoke.probe_requests().items():
            self.plan[key] = dict(model=model, request=request)
        (self.old / "smoke.json").write_text(json.dumps(self.plan))
        (self.old / "input.mp4").write_bytes(b"test video")
        for key in ("speech", "foley"):
            self.wav(self.old / f"{key}.wav")
        self.original = {p.name: p.read_bytes() for p in self.old.iterdir()}
        self.services = mock.Mock(
            available=dict.fromkeys(["listener", "MMAudio", "CosyVoice2"], "mock")
        )
        self.services.render.side_effect = lambda model, args, out: self.wav(out)
        self.services.listen.side_effect = self.listen

    @staticmethod
    def wav(path):
        sf.write(path, 0.1 * np.sin(np.arange(16000) * 0.2), 8000)
        return 2.0

    def listen(self, wav, question):
        if wav.stem == "speech":
            data = {"transcript": self.plan["speech"]["request"]["text"]}
        elif question.startswith(CRITIC):
            self.assertEqual(wav.stem, "foley")
            self.assertIn("One short test beep", question)
            data = dict(
                observations="a short beep",
                scores=dict(quality=0.9, alignment=0.9, aesthetics=0.9),
                action="accept",
            )
        else:
            self.assertIn(LISTEN, question)
            self.assertNotIn("test beep", question)
            data = {"sounds": [dict(kind="effect", start=0, end=0.2, sound="two taps")]}
        return "Window starts at 0.000s. assistant\n" + json.dumps(data)

    def replay(self):
        argv = ["smoke.py", "--resume", str(self.old), "--outdir", str(self.new)]
        with (
            mock.patch("sys.argv", argv),
            mock.patch.object(smoke, "Services", return_value=self.services),
            mock.patch.object(smoke, "PlannerLLM") as planner,
            mock.patch.object(smoke.media, "video_duration", return_value=2.0),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            smoke.main()
            planner.return_value.ask.assert_not_called()

    def test_legacy_recording_without_prompt_is_not_scored_against_new_inputs(self):
        for name, (model, request) in smoke.probe_requests().items():
            self.assertFalse(smoke.same_take(name, {}, model, request))

    def test_relisten_saved_wavs_and_render_only_missing_video(self):
        self.replay()
        self.services.render.assert_called_once()
        model, request, path = self.services.render.call_args.args
        self.assertEqual((model, path), ("MMAudio", self.new / "video.wav"))
        self.assertEqual(request["prompt"], "")
        self.assertEqual(request["negative_prompt"], "music, speech, singing")
        self.assertEqual(Path(request["video"]).read_bytes(), b"test video")
        self.assertEqual(
            {p.name: p.read_bytes() for p in self.old.iterdir()}, self.original
        )
        result = json.loads((self.new / "smoke.json").read_text())
        self.assertEqual(result["planner"], self.plan["planner"])
        for key in ("speech", "foley", "video"):
            self.assertEqual(result[key]["status"], "ok")
            (review,) = result[key]["reviews"]
            self.assertIn("assistant\n", review["answer"])

    def test_changed_video_request_rerenders_and_music_only_fails_quality(self):
        self.wav(self.old / "video.wav")
        old_request = video_request(self.old / "input.mp4", 2, 43)
        del old_request["negative_prompt"]
        (self.old / "smoke.json").write_text(
            json.dumps(dict(self.plan, video=dict(request=old_request)))
        )
        replies = iter(
            [
                "Window starts at 0.000s. ent",
                "Window starts at 0.000s. Assistant:\n```json\n"
                '{"sounds":[{"start":0,"end":2,"kind":"music","sound":"bright synths"}]}\n```',
            ]
        )
        self.services.listen.side_effect = lambda wav, question: (
            next(replies) if wav.stem == "video" else self.listen(wav, question)
        )
        with self.assertRaises(SystemExit):
            self.replay()
        self.services.render.assert_called_once()
        self.assertIn("negative_prompt", self.services.render.call_args.args[1])
        video = json.loads((self.new / "smoke.json").read_text())["video"]
        self.assertEqual(video["stage"], "quality")
        self.assertIn("music", video["error"])
        self.assertIn("error", video["reviews"][0])
        self.assertNotIn("error", video["reviews"][1])
        self.assertIn("Assistant:", video["reviews"][1]["answer"])

    def test_same_video_reused_and_low_alignment_is_not_a_pass(self):
        self.wav(self.old / "video.wav")
        video = dict(request=video_request(self.old / "input.mp4", 2, 43))
        (self.old / "smoke.json").write_text(json.dumps(dict(self.plan, video=video)))

        def mismatch(wav, question):
            if question.startswith(CRITIC):
                return json.dumps(
                    dict(
                        observations="rapid sharp cracks",
                        feedback="missing the target",
                        scores=dict(quality=0.9, alignment=0.1, aesthetics=0.8),
                        action="retry",
                    )
                )
            return self.listen(wav, question)

        self.services.listen.side_effect = mismatch
        with self.assertRaises(SystemExit):
            self.replay()
        self.services.render.assert_not_called()
        result = json.loads((self.new / "smoke.json").read_text())
        self.assertTrue(result["video"]["reused"])
        self.assertEqual(result["foley"]["stage"], "quality")
        self.assertIn("alignment", result["foley"]["quality"]["issues"])

    def test_repeated_empty_foley_does_not_skip_video_or_report_success(self):
        def empty_foley(wav, question):
            if wav.stem == "foley":
                raise EmptyAudioReview("Empty audio review")
            return self.listen(wav, question)

        self.services.listen.side_effect = empty_foley
        with self.assertRaises(SystemExit) as exc:
            self.replay()
        self.assertEqual(exc.exception.code, 1)
        result = json.loads((self.new / "smoke.json").read_text())
        self.assertEqual(result["foley"]["status"], "failed")
        first, retry = result["foley"]["reviews"]
        self.assertEqual(first["wav"], retry["wav"])
        self.assertNotEqual(first["question"], retry["question"])
        self.assertIn("Empty audio review", retry["error"])
        self.assertEqual(result["video"]["status"], "ok")
