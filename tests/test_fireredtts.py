"""FireRedTTS dispatch contracts without importing torch or loading weights."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from audiogenie.adapters import fireredtts
from audiogenie.adapters._speech import REFERENCES


class FireRedTest(unittest.TestCase):
    @patch.object(fireredtts, "save_mono")
    @patch.object(fireredtts, "seed_model")
    @patch.object(fireredtts, "_load_model")
    def test_worker_reuses_loaded_model_without_reading_directions(
        self, load, seed, save
    ):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            refs = root / "models/speech_reference"
            refs.mkdir(parents=True)
            (refs / "transcripts.json").write_text(
                json.dumps({"en": "Reference", "zh": "参考"}), encoding="utf-8"
            )
            for name in REFERENCES.values():
                (refs / name).touch()
            worker = fireredtts.FireRedTTSAdapter(root, "cpu")
            out = root / "out.wav"
            with self.assertLogs(fireredtts.__name__, "WARNING"):
                worker.generate(
                    {"text": "Hi!", "instruction": "Whisper.", "seed": 24}, out
                )
            seed.assert_called_once_with(24)
            load.return_value.synthesize.assert_called_once_with(
                prompt_wav=str(refs / REFERENCES["en"]), text="Hi!", lang="en"
            )
            worker.generate({"text": "你好。", "language": "zh-CN"}, out)
            load.return_value.synthesize.assert_called_with(
                prompt_wav=str(refs / REFERENCES["zh"]), text="你好。", lang="zh"
            )
            self.assertEqual(save.call_args.args[2], 24000)
            load.assert_called_once_with(root, "cpu")
            with self.assertRaises(ValueError):
                worker.generate({"text": "  "}, out)

    def test_missing_weights_fail_at_startup(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            fireredtts._load_model(Path(tmp), "cpu")

    def test_cpu_remaps_only_speaker_weights(self):
        torch = Mock()
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", torch=torch):
            source = Path(tmp).resolve()
            work = source / "scratch"
            work.mkdir()
            fireredtts._cpu_weights(source, work)
            for name in ("fireredtts_gpt.pt", "fireredtts_token2wav.pt"):
                self.assertEqual((work / name).readlink(), source / name)
            torch.load.assert_called_once_with(
                source / "fireredtts_speaker.bin", map_location="cpu", weights_only=True
            )
            torch.save.assert_called_once_with(
                torch.load.return_value, work / "fireredtts_speaker.bin"
            )


if __name__ == "__main__":
    unittest.main()
