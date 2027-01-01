"""Offline setup tests. No model packages, network or running workers required."""

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from audiogenie.adapters._speech import REFERENCES
from audiogenie.model_library import TOOLS
from scripts import (
    check_assets,
    prepare_extras,
    prepare_music,
    prepare_sources,
    prepare_speech,
)


class WorkerSetupTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.project = Path(workspace.name)

    def assets(self, *workers):
        return {
            name.relative_to(self.project).as_posix()
            for name, _ in check_assets.expected(self.project, only=workers)
        }

    def test_worker_source_manifest_covers_registry(self):
        self.assertEqual(set(prepare_sources.SOURCES), set(TOOLS))
        required = set().union(*prepare_sources.SOURCES.values())
        self.assertEqual(required, set(prepare_sources.VENDORS))
        for repo, revision in prepare_sources.VENDORS.values():
            self.assertIn("/", repo)
            self.assertRegex(revision, r"^[0-9a-f]{40}$")

    def test_musicgen_needs_no_checkout_or_other_workers(self):
        with patch("subprocess.run") as run, patch("subprocess.check_output") as output:
            prepare_sources.prepare_sources(self.project / "vendor", ["MusicGen"])
        run.assert_not_called()
        output.assert_not_called()
        paths = self.assets("MusicGen")
        self.assertIn("models/musicgen-large/pytorch_model.bin.index.json", paths)
        self.assertEqual(len([p for p in paths if p.endswith(".bin")]), 2)
        self.assertTrue(all(p.startswith("models/musicgen-large/") for p in paths))
        self.assertFalse(any(self.project.iterdir()))

    def test_smaller_checkpoints_require_explicit_selection(self):
        with patch.dict(
            os.environ,
            AG_MUSICGEN_MODEL="musicgen-small",
            AG_INSPIREMUSIC_MODEL="InspireMusic-Base",
        ):
            paths = self.assets("MusicGen", "InspireMusic")
            self.assertIn("models/musicgen-small/model.safetensors", paths)
            self.assertIn(
                "models/InspireMusic-Base/music_tokenizer_portable/model.pt", paths
            )
            self.assertFalse(
                any("musicgen-large" in p or "InspireMusic-1.5B" in p for p in paths)
            )
        with patch.dict(os.environ, AG_MUSICGEN_MODEL="unknown"):
            with self.assertRaisesRegex(ValueError, "AG_MUSICGEN_MODEL"):
                self.assets("MusicGen")

    def test_selected_music_workers_have_independent_assets(self):
        song = self.assets("DiffRhythm")
        self.assertIn("models/DiffRhythm-vae/vae_model.pt", song)
        self.assertIn("models/MuQ-MuLan-large/pytorch_model.bin", song)
        self.assertIn("models/xlm-roberta-base/model.safetensors", song)
        instrumental = self.assets("InspireMusic")
        self.assertIn("models/InspireMusic-1.5B/llm.pt", instrumental)
        self.assertTrue(any("Matcha-TTS" in p for p in instrumental))
        self.assertTrue(any("music_tokenizer_portable" in p for p in instrumental))
        self.assertFalse(any("wavtokenizer/" in p for p in instrumental))
        self.assertFalse(song & instrumental)

    def test_audiosr_includes_only_shared_tokenizer_from_audiosep(self):
        sr = self.assets("AudioSR")
        sep = self.assets("AudioSep")
        self.assertIn("models/AudioSR/pytorch_model.bin", sr)
        self.assertIn("models/AudioSep/roberta-base/config.json", sr & sep)
        self.assertFalse(
            any("checkpoint/" in p or "model.safetensors" in p for p in sr)
        )
        self.assertIn("models/AudioSep/checkpoint/audiosep_base_4M_steps.ckpt", sep)
        self.assertFalse(any("music_speech_audioset" in p for p in sep))
        self.assertEqual(self.assets("AudioSR", "AudioSep"), sr | sep)

    def test_mmaudio_includes_offline_hub_references(self):
        paths = self.assets("MMAudio")
        self.assertEqual(sum(p.endswith("/refs/main") for p in paths), 2)
        self.assertIn("models/MMAudio/weights/mmaudio_large_44k_v2.pth", paths)

    def test_music_check_does_not_fetch_install_or_rewrite_files(self):
        args = [
            "prepare_music.py",
            "--project",
            str(self.project),
            "--only",
            "MusicGen",
            "--check",
        ]
        with (
            patch.object(sys, "argv", args),
            patch("subprocess.Popen") as popen,
            patch.object(prepare_music, "prepare_sources") as checkout,
            patch.object(prepare_music, "prepare_codec") as convert,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(prepare_music.main(), 1)
        popen.assert_not_called()
        checkout.assert_not_called()
        convert.assert_not_called()
        self.assertFalse(any(self.project.iterdir()))

    def test_selected_check_skips_listener_lookup(self):
        name = "models/musicgen-small/test"
        path = self.project / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"ok")
        argv = ["check_assets.py", "--project", str(self.project), "--only", "MusicGen"]
        with (
            patch.object(sys, "argv", argv),
            patch.object(
                prepare_music,
                "manifest",
                return_value=[{"file": "musicgen-small/test", "size": 2}],
            ),
            patch.object(check_assets, "select_listener") as select,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(check_assets.main(), 0)
        select.assert_not_called()

    def test_speech_references_are_checked_for_each_language(self):
        refs = self.project / "models/speech_reference"
        refs.mkdir(parents=True)
        for filename in REFERENCES.values():
            with wave.open(str(refs / filename), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(b"\x01\x00" * 32)
        transcripts = refs / "transcripts.json"
        transcripts.write_text(json.dumps({"en": "Example", "zh": "示例"}))
        prepare_speech.check_references(self.project, ["FireRedTTS"])
        transcripts.write_text(json.dumps({"en": "Example", "zh": "  "}))
        with self.assertRaisesRegex(ValueError, "zh"):
            prepare_speech.check_references(self.project, ["FireRedTTS"])

    def test_speech_source_does_not_overwrite_existing_assets(self):
        source = self.project / "source"
        for name in (
            "models/speech_reference",
            "vendor/FireRedTTS",
            "models/FireRedTTS",
        ):
            (source / name).mkdir(parents=True)
        original = self.project / "models/speech_reference"
        original.mkdir(parents=True)
        with redirect_stdout(StringIO()):
            prepare_speech.link_resources(self.project, source, ["FireRedTTS"])
        self.assertFalse(original.is_symlink())
        self.assertTrue(
            (self.project / "models/FireRedTTS").samefile(source / "models/FireRedTTS")
        )
        self.assertFalse((self.project / "vendor/CosyVoice").exists())

    def test_weight_check_validates_git_and_sha256_digests(self):
        data = b"test"
        path = self.project / "models/file"
        path.parent.mkdir()
        path.write_bytes(data)
        for digest in (
            {"sha256": hashlib.sha256(data).hexdigest()},
            {"git_blob": hashlib.sha1(b"blob 4\0" + data).hexdigest()},
        ):
            row = {"file": "file", "size": len(data), **digest}
            args = SimpleNamespace(project=self.project, check=True, hash=True)
            self.assertTrue(prepare_extras.prepare(row, args))
            path.write_bytes(b"1234")
            with patch("subprocess.Popen") as popen, redirect_stdout(StringIO()):
                self.assertFalse(prepare_extras.prepare(row, args))
            popen.assert_not_called()
            path.write_bytes(data)


if __name__ == "__main__":
    unittest.main()
