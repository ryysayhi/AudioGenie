"""MMAudio call semantics and optional inference against the staged weights."""

import os
import subprocess
import sys
import unittest
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from audiogenie.adapters.mmaudio import MMAudioAdapter, _limit_before_clamp, _windows


class MMAudioTest(unittest.TestCase):
    def test_bigvgan_peak_hook_preserves_shape_and_quiet_takes(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires the model worker's PyTorch")
        post = torch.nn.Identity()
        post.register_forward_hook(_limit_before_clamp)
        x = torch.tensor([[[0.0, 1.25, 2.0, -1.5]], [[0.0, 0.25, 0.5, -0.25]]])
        y = post(x).clamp(-1, 1)
        self.assertTrue(torch.equal(y[0], x[0] / 2))
        self.assertTrue(torch.equal(y[1], x[1]))

    def test_invalid_requests_fail_before_model_use(self):
        adapter = MMAudioAdapter.__new__(MMAudioAdapter)
        for request in (
            {"duration": 0, "prompt": "wind"},
            {"duration": float("nan"), "video": "a.mp4"},
            {"duration": 1, "prompt": "   "},
            {"duration": 8.01, "video": "a.mp4"},
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                adapter.generate(request, Path("unused.wav"))

    def test_window_boundaries(self):
        self.assertEqual(list(_windows(8000, 1000)), [(0, 8000)])
        self.assertEqual(list(_windows(8001, 1000)), [(0, 8000), (7950, 8001)])
        self.assertEqual(list(_windows(16000, 1000)), [(0, 8000), (7950, 15950), (15900, 16000)])

    def test_both_video_conditions_clear_for_next_text_request(self):
        @dataclass
        class Config:
            duration: float = 8.0
            latent_seq_len: int = 44
            clip_seq_len: int = 8
            sync_seq_len: int = 16

        adapter = MMAudioAdapter.__new__(MMAudioAdapter)
        adapter.sequence = Config()
        adapter.net, adapter.features, adapter.flow = Mock(), Mock(), Mock()
        adapter.cfg_strength = 4.5
        api = SimpleNamespace(generate=Mock(return_value=[Mock()]))
        path, rng = Path("shot.mp4"), object()
        with (
            patch.dict(sys.modules, {"mmaudio.eval_utils": api}),
            patch(
                "audiogenie.adapters.mmaudio._video_frames", return_value=("clip", "sync")
            ) as read,
        ):
            adapter._render(0.2, path, "", "speech", rng)
            read.assert_called_once_with(path, 0.2, Config(duration=1.0))
            self.assertEqual(api.generate.call_args.args, ("clip", "sync", [""]))
            self.assertEqual(api.generate.call_args.kwargs["negative_text"], ["speech"])
            self.assertIs(api.generate.call_args.kwargs["rng"], rng)
            adapter._render(2, None, "wind", "", rng)
            self.assertEqual(api.generate.call_args.args, (None, None, ["wind"]))
            self.assertEqual(read.call_count, 1)
            self.assertEqual(adapter.sequence.duration, 8.0)
            self.assertIs(api.generate.call_args.kwargs["net"], adapter.net)

    def test_direct_video_and_crossfaded_text_effect(self):
        import numpy as np
        import soundfile as sf

        model = MMAudioAdapter.__new__(MMAudioAdapter)
        model.sequence = SimpleNamespace(sampling_rate=8000)
        model.device = "cpu"
        model.lock = Lock()
        first = np.full(64000, 0.5, dtype=np.float32)
        model._render = Mock(side_effect=[first, first, -first])
        generator = Mock()
        fake_torch = SimpleNamespace(Generator=generator, inference_mode=nullcontext)
        with TemporaryDirectory() as folder, patch.dict(sys.modules, {"torch": fake_torch}):
            video = Path(folder) / "clip.mp4"
            video.touch()
            wav = Path(folder) / "output.wav"
            model.generate({"duration": 0.2, "video": str(video), "seed": 7}, wav)
            self.assertEqual(sf.info(wav).frames, 1600)
            self.assertEqual(model._render.call_args.args[:4], (0.2, video, "", "low quality"))
            generator.return_value.manual_seed.assert_called_once_with(7)

            model.generate({"duration": 9, "prompt": "wind", "negative_prompt": "speech"}, wav)
            self.assertEqual(model._render.call_count, 3)
            self.assertEqual(model._render.call_args.args[:4], (1.05, None, "wind", "speech"))
            data, rate = sf.read(wav)
            self.assertEqual(len(data), 9 * rate)
            self.assertLess(np.abs(np.diff(data)).max(), 0.003)
            self.assertAlmostEqual(data[-1], -0.5)


@unittest.skipUnless(os.getenv("MMAUDIO_SMOKE"), "set MMAUDIO_SMOKE=cpu or cuda:0 to run weights")
class MMAudioInferenceTest(unittest.TestCase):
    def test_preloaded_video_then_text(self):
        import soundfile as sf

        project = Path(__file__).resolve().parents[2]
        model = MMAudioAdapter(project, os.environ["MMAUDIO_SMOKE"], num_steps=1)
        with TemporaryDirectory() as folder:
            video = Path(folder) / "clip.mp4"
            wav = Path(folder) / "out.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=256x256:r=25:d=1",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "1",
                    str(video),
                ],
                check=True,
            )
            for request in (dict(duration=1, video=str(video)), dict(duration=0.25, prompt="wind")):
                model.generate(request, wav)
                info = sf.info(wav)
                self.assertEqual(info.samplerate, 44100)
                self.assertEqual(info.frames, round(request["duration"] * 44100))


if __name__ == "__main__":
    unittest.main()
