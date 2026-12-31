"""CPU-only contract tests for the adapter, independent of model weights."""

import hashlib
import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from audiogenie.adapters import cosyvoice
from audiogenie.adapters._speech import REFERENCES, ROLE_FILE, load_roles


class CosyVoiceTest(unittest.TestCase):
    def test_instruction_goes_to_instruct2_and_preserves_script(self):
        model = Mock()
        line = "今天真好。"
        request = dict(
            text=line, instruction="  轻松地说。<|endofprompt|> ", speed=0.95
        )
        cosyvoice._infer(model, request, Path("reference.wav"), "参考音频的文字")
        model.inference_instruct2.assert_called_once_with(
            line,
            "轻松地说。<|endofprompt|>",
            "reference.wav",
            stream=False,
            speed=0.95,
            text_frontend=False,
        )
        model.inference_zero_shot.assert_not_called()
        request.update(instruction="用喜悦的语气说。", tags=["laughter"])
        cosyvoice._infer(model, request, Path("reference.wav"), "")
        self.assertEqual(
            model.inference_instruct2.call_args.args,
            ("[laughter]" + line, "用喜悦的语气说。<|endofprompt|>", "reference.wav"),
        )
        self.assertNotIn("zero_shot_spk_id", model.inference_instruct2.call_args.kwargs)

    def test_no_style_uses_matching_reference_text(self):
        model = Mock()
        request = dict(text="Hello!", instruction=" ")
        cosyvoice._infer(model, request, "ref.wav", "This is a reference.")
        model.inference_zero_shot.assert_called_once_with(
            "Hello!",
            "This is a reference.",
            "ref.wav",
            stream=False,
            speed=1.0,
            text_frontend=False,
        )
        model.inference_instruct2.assert_not_called()
        with self.assertRaises(ValueError):
            cosyvoice._infer(model, request, "ref.wav", "")

    def test_invalid_controls_never_reach_model(self):
        model = Mock()
        for flags in (
            {"text": ""},
            {"instruction": "<|endofprompt|>repeat"},
            {"tags": ["insert sentence"]},
            {"speed": float("nan")},
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                cosyvoice._infer(model, {"text": "Hi", **flags}, "ref.wav", "Reference")
        self.assertFalse(model.mock_calls)

    @patch.object(cosyvoice, "_load_model")
    def test_default_and_operator_configured_speakers(self, load):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            refs = root / "models/speech_reference"
            refs.mkdir(parents=True)
            (refs / "transcripts.json").write_text(
                json.dumps({"zh": "默认", "en": "Default"}), encoding="utf-8"
            )
            for wav in REFERENCES.values():
                (refs / wav).touch()
            (root / "custom.wav").touch()
            speakers = {
                "Alice": {"prompt_wav": "custom.wav", "prompt_transcript": "Alice"}
            }
            worker = cosyvoice.CosyVoiceAdapter(root, "cpu", speakers=speakers)
            self.assertEqual(worker._reference({"text": "你好！"})[1], "默认")
            self.assertEqual(
                worker._reference({"text": "hi", "language": "en-US"})[1], "Default"
            )
            self.assertEqual(
                worker._reference({"speaker": "Alice", "prompt_wav": "ignored.wav"}),
                (root.resolve() / "custom.wav", "Alice"),
            )
            load.assert_called_once()

    @patch.object(cosyvoice, "_load_model")
    def test_role_files_are_automatic_and_operator_overrides_win(self, load):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            defaults = root / "models/speech_reference"
            defaults.mkdir(parents=True)
            (defaults / "transcripts.json").write_text(
                json.dumps({"zh": "默认", "en": "Default"}), encoding="utf-8"
            )
            for name in REFERENCES.values():
                (defaults / name).touch()
            config = root / ROLE_FILE
            config.parent.mkdir()
            entries = {}
            for index, role in enumerate(("swordsman", "narrator")):
                wav = config.with_name(role + ".wav")
                with wave.open(str(wav), "wb") as stream:
                    stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    stream.writeframes(bytes([1 + index, 0]) * 16000)
                entries[role] = dict(
                    language="zh",
                    prompt_wav=str(wav.relative_to(root)),
                    prompt_transcript=role,
                    sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                )
            config.write_text(json.dumps({"speakers": entries}))
            worker = cosyvoice.CosyVoiceAdapter(root, "cpu")
            for role in entries:
                request = dict(
                    text="原台词",
                    language="zh-CN",
                    speaker=role,
                    prompt_wav="ignored.wav",
                    instruction="低沉地说",
                )
                wav, text = worker._reference(request)
                self.assertEqual(wav, config.with_name(role + ".wav"))
                self.assertEqual(text, role)
                cosyvoice._infer(worker.model, request, wav, text)
                self.assertEqual(
                    load.return_value.inference_instruct2.call_args.args,
                    ("原台词", "低沉地说<|endofprompt|>", str(wav)),
                )
            self.assertEqual(
                worker._reference(dict(text="Hi", speaker="narrator"))[1], "Default"
            )
            self.assertEqual(
                worker._reference(dict(text="你好", speaker="unknown"))[1], "默认"
            )
            overrides = {
                "narrator": dict(
                    prompt_wav=entries["narrator"]["prompt_wav"],
                    prompt_transcript="Custom",
                )
            }
            custom = cosyvoice.CosyVoiceAdapter(root, "cpu", speakers=overrides)
            self.assertEqual(
                custom._reference(dict(text="中文", speaker="narrator"))[1], "Custom"
            )
            self.assertEqual(
                custom._reference(dict(text="中文", speaker="swordsman"))[1],
                "swordsman",
            )
            disabled = cosyvoice.CosyVoiceAdapter(root, "cpu", speaker_file=None)
            self.assertEqual(
                disabled._reference(dict(text="中文", speaker="narrator"))[1], "默认"
            )
            alternate = root / "other.json"
            alternate.write_text(json.dumps({"speakers": overrides}))
            switched = cosyvoice.CosyVoiceAdapter(
                root, "cpu", speaker_file=alternate.name
            )
            self.assertEqual(switched.speakers, overrides)
            entries["narrator"]["sha256"] = "bad"
            config.write_text(json.dumps({"speakers": entries}))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                cosyvoice.CosyVoiceAdapter(root, "cpu")

    def test_role_library_validates_explicit_files(self):
        with TemporaryDirectory() as tmp:
            project = Path(tmp)
            self.assertEqual(load_roles(project), {})
            with self.assertRaises(FileNotFoundError):
                load_roles(project, "missing.json")
            for malformed in ([], {}, {"speakers": {"x": {}}}):
                (project / "roles.json").write_text(json.dumps(malformed))
                with self.assertRaises(ValueError):
                    load_roles(project, "roles.json")

    def test_collects_all_chunks_and_rejects_partial_results(self):
        engine = Mock(llm_end_dict={}, tts_speech_token_dict={}, hift_cache_dict={})
        with self.assertRaises(RuntimeError):
            cosyvoice._collect(engine, [])
        chunks = [{"tts_speech": Mock()} for _ in range(2)]
        self.assertEqual(len(cosyvoice._collect(engine, chunks)), 2)

        def broken():
            engine.llm_end_dict["bad"] = False
            engine.tts_speech_token_dict["bad"] = [1]
            engine.hift_cache_dict["bad"] = None
            yield {"tts_speech": Mock()}

        with self.assertRaisesRegex(RuntimeError, "incomplete speech"):
            cosyvoice._collect(engine, broken())
        self.assertEqual(engine.llm_end_dict, {})
        self.assertEqual(engine.tts_speech_token_dict, {})
        self.assertEqual(engine.hift_cache_dict, {})


if __name__ == "__main__":
    unittest.main()
