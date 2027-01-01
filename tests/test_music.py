"""No checkpoints, accelerators or audio generation required."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from audiogenie.adapters import music


class MusicTests(unittest.TestCase):
    def test_inspire_codec_matches_base_checkpoint_without_modifying_it(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            config = {"resblock_kernel_sizes": [3, 7, 11], "resblock_dilation_sizes": [[1, 3, 5]] * 3}
            (source / "config.json").write_text(json.dumps(config))
            (source / "model.pt").touch()
            with music._inspire_codec(source) as resolved:
                adjusted = json.loads((resolved / "config.json").read_text())
                self.assertEqual(adjusted["resblock_kernel_sizes"], [3, 5, 7, 9, 11, 13])
                self.assertEqual(adjusted["resblock_dilation_sizes"], [[1, 3, 5]] * 6)
                self.assertTrue((resolved / "model.pt").samefile(source / "model.pt"))
            self.assertFalse(resolved.exists())
            self.assertEqual(json.loads((source / "config.json").read_text()), config)

    def test_event_bounds(self):
        for duration in (0, float("nan"), 30.01, float("inf")):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                music._inputs({"duration": duration, "prompt": "instrumental"}, 30)
        self.assertEqual(music._inputs({"duration": 30, "prompt": " piano "}, 30), ("piano", 30.0))

    def test_lrc_final_lyric_survives_upstream_end_marker_removal(self):
        text = "[0:01.5]A\n[00:03.210]B\n[00:05.00]"
        entries = music._diffrhythm_lrc(text, 5).splitlines()
        self.assertEqual(entries[:-1], ["[00:01.50]A", "[00:03.21]B"])
        self.assertEqual(music._diffrhythm_lrc("[00:00]A", 2).splitlines()[:-1], ["[00:00.00]A"])

    def test_invalid_lrc_is_rejected_before_generation(self):
        for raw in (
            "",
            "[00:00.00]",
            "no timestamps",
            "[00:60]A",
            "[00:05]A",
            "[00:02]B\n[00:01]A",
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                music._diffrhythm_lrc(raw, 5)

    def test_musicgen_loads_once_and_accounts_for_delayed_codebooks(self):
        fake = MagicMock()
        proc = fake.AutoProcessor.from_pretrained.return_value
        proc.return_value.to.return_value = {"input_ids": "test"}
        model = fake.MusicgenForConditionalGeneration.from_pretrained.return_value.to.return_value.eval.return_value
        model.config.audio_encoder = SimpleNamespace(frame_rate=50, sampling_rate=32000)
        model.config.decoder.num_codebooks = 4
        model.generate.return_value = ["waveform"]
        with (
            patch.dict(
                "sys.modules",
                {"transformers": fake, "torch": SimpleNamespace(inference_mode=nullcontext)},
            ),
            patch.object(music, "_save") as save,
            patch.object(music, "_seed"),
        ):
            worker = music.MusicGenAdapter(Path("/project"), "cpu")
            for _ in range(2):
                worker.generate({"duration": 2.01, "prompt": "piano"}, Path("out.wav"))
            fake.MusicgenForConditionalGeneration.from_pretrained.assert_called_once_with(
                "/project/models/musicgen-large", local_files_only=True
            )
            self.assertEqual(worker.model_name, "musicgen-large")
            self.assertEqual(model.generate.call_count, 2)
            model.generate.assert_called_with(input_ids="test", max_new_tokens=104, do_sample=True)
            save.assert_called_with("waveform", Path("out.wav"), 32000, 2.01)

    def test_inspire_rate_uses_the_output_decoder(self):
        with TemporaryDirectory() as d:
            codec = Path(d)
            (codec / "config.json").write_text('{"sampling_rate": 48000}')
            self.assertEqual(music._inspire_rate({"sample_rate": 24000}, codec), 48000)
            (codec / "config.json").write_text('{"sampling_rate": 24000}')
            self.assertEqual(music._inspire_rate({"target_sample_rate": 48000}, codec), 48000)

    def test_inspire_stops_at_requested_frame_even_with_earliest_legal_eos(self):
        # The pinned LLM may emit EOS after 90% of its internal budget.
        for duration, expected in ((0.001, 1), (3.25, 244), (10, 750), (11, 825), (30, 2250)):
            with self.subTest(duration=duration):
                llm = MagicMock()
                consumed = []

                def sample(*, duration_to_gen, token_rate, **kwargs):
                    for index in range(int(0.9 * duration_to_gen * token_rate)):
                        consumed.append(index)
                        yield index

                llm.inference.side_effect = sample
                tokens = music._inspire_tokens(llm, duration, embeddings=[0, duration, 0])
                self.assertEqual(len(tokens), expected)
                self.assertEqual(tokens, consumed)
                self.assertEqual(llm.inference.call_args.kwargs["embeddings"], [0, duration, 0])

    def test_inspire_rejects_a_truncated_stream(self):
        llm = MagicMock()
        llm.inference.return_value = range(731)
        with self.assertRaisesRegex(ValueError, "731/750"):
            music._inspire_tokens(llm, 10)

    def test_inspire_calls_llm_then_flow_then_decoder(self):
        worker = music.InspireMusicAdapter.__new__(music.InspireMusicAdapter)
        worker.device, worker.rate = "cpu", 48000
        worker.tokenizer, worker.llm, worker.flow, worker.vocoder = [MagicMock() for _ in range(4)]
        worker.tokenizer.encode.return_value = [2, 3]
        worker.llm.inference.return_value = range(300)
        worker.vocoder.return_value = ["decoded"]
        fake = MagicMock()
        with (
            patch.dict("sys.modules", {"torch": fake}),
            patch.object(music, "_seed"),
            patch.object(music, "_save") as save,
        ):
            worker.generate({"duration": 3.25, "prompt": "percussion"}, Path("out.wav"))
        worker.tokenizer.encode.assert_called_once_with("percussion")
        self.assertEqual(worker.llm.inference.call_args.kwargs["duration_to_gen"], 4)
        self.assertEqual(worker.flow.inference.call_args.kwargs["sample_rate"], 48000)
        worker.vocoder.assert_called_once_with(worker.flow.inference.return_value)
        save.assert_called_once_with("decoded", Path("out.wav"), 48000, 3.25)

    def test_diffrhythm_conditions_on_lyrics_and_prompt_then_crops(self):
        worker = music.DiffRhythmAdapter.__new__(music.DiffRhythmAdapter)
        worker.frames, worker.device = 2048, "cpu"
        worker.muq, worker.vae, worker.cfm = "muq", "vae", "cfm"
        worker.tokenizer, worker.negative = "tokenizer", "negative"
        worker.utils = MagicMock()
        worker.utils.get_lrc_token.return_value = ("tokens", 0, 2048, 1)
        worker.utils.get_reference_latent.return_value = ("latent", "segments")
        worker.inference = MagicMock()
        request = {"lyrics": "[00:01]A", "duration": 2, "prompt": "soft vocals"}
        with (
            patch.dict("sys.modules", {"torch": MagicMock()}),
            patch.object(music, "_seed"),
            patch.object(music, "_save") as save,
        ):
            worker.generate(request, Path("out.wav"))
        worker.utils.get_style_prompt.assert_called_once_with("muq", prompt="soft vocals")
        self.assertEqual(worker.inference.call_args.kwargs["text"], "tokens")
        self.assertEqual(save.call_args.args[2:], (44100, 2))


if __name__ == "__main__":
    unittest.main()
