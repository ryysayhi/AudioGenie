"""Check the launcher's GPU limits with a dummy interpreter and no CUDA calls."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase


class LauncherTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "AudioGenie"
        scripts = self.repo / "scripts"
        scripts.mkdir(parents=True)
        for name in ("activate_env.sh", "serve.sh", "start.sh"):
            shutil.copyfile(
                Path(__file__).resolve().parents[1] / "scripts" / name, scripts / name
            )
        self.policy = self.root / ".audiogenie-gpus"
        python = self.root / "python"
        python.write_text(
            '#!/usr/bin/env bash\necho "mask=$CUDA_VISIBLE_DEVICES args=$*"\n'
        )
        python.chmod(0o755)

    def launch(self, *args, **env):
        return subprocess.run(
            ["bash", *args],
            cwd=self.repo,
            timeout=15,
            capture_output=True,
            text=True,
            env=dict(PATH=f"{self.root}:{os.environ['PATH']}", **env),
        )

    def make_prefix(self, name):
        prefix = self.root / "envs" / name
        (prefix / "bin").mkdir(parents=True)
        shutil.copy(self.root / "python", prefix / "bin/python")
        return prefix

    def check_worker_prefix(self, worker, expected, **env):
        conda = self.root / "conda/bin/conda"
        conda.parent.mkdir(parents=True, exist_ok=True)
        conda.write_text("#!/usr/bin/env bash\nexit 1\n")
        conda.chmod(0o755)
        profile = self.root / "conda/etc/profile.d/conda.sh"
        profile.parent.mkdir(parents=True, exist_ok=True)
        profile.write_text(
            "conda() {\n"
            "    [[ $# == 2 && $1 == activate && $2 == /* ]] || return 1\n"
            '    export CONDA_PREFIX="$2" PATH="$2/bin:$PATH"\n'
            "    export CUDA_VISIBLE_DEVICES=99\n"
            "}\n"
        )
        result = self.launch(
            "scripts/serve.sh", worker, GPU="6", CONDA_EXE=str(conda), **env
        )
        self.assertEqual(result.returncode, 0, result)
        self.assertIn(f"CONDA_PREFIX={expected} ", result.stderr)
        self.assertIn(f"mask=6 args=-m audiogenie.serve {worker}", result.stdout)

    def test_worker_guides_and_existing_prefixes(self):
        for worker, guide, existing in [
            ("MMAudio", "omni", "swift_qwen35"),
            ("CosyVoice2", "speech", "omnivoice"),
            ("MusicGen", "music", "bloom-tts"),
            ("AudioSR", "effects", "moescore"),
        ]:
            with self.subTest(worker=worker):
                prefix = self.make_prefix(guide)
                self.check_worker_prefix(worker, prefix, AG_ENVS=str(prefix.parent))
                legacy = self.make_prefix(existing)
                self.check_worker_prefix(worker, legacy, AG_ENVS=str(prefix.parent))

    def test_worker_prefix_precedence(self):
        prefix = self.make_prefix("omni")
        mapping = self.root / ".audiogenie-envs"
        mapping.write_text(f"{prefix.parent}\n")
        self.check_worker_prefix("MMAudio", prefix)
        mapping.write_text(f"{self.root}/unused\n")
        self.check_worker_prefix("MMAudio", prefix, AG_ENVS=str(prefix.parent))
        custom = self.make_prefix("custom prefix")
        self.check_worker_prefix(
            "MMAudio", custom, AG_ENVS=str(prefix.parent), AG_WORKER_ENV=str(custom)
        )

    def test_policy_and_environment_are_intersected(self):
        self.policy.write_text("2,10\n")
        for gpu in ("0", "1", "2", "02", "2,10", ""):
            with self.subTest(gpu=gpu):
                result = self.launch(
                    "scripts/serve.sh", "MMAudio", GPU=gpu, AG_ALLOWED_GPUS="0,1,10"
                )
                self.assertEqual(result.returncode, 2, result)
        result = self.launch(
            "scripts/serve.sh", "MMAudio", GPU="10", AG_ALLOWED_GPUS="1,10"
        )
        self.assertEqual(result.returncode, 0, result)
        self.assertIn("mask=10 args=-m audiogenie.serve MMAudio", result.stdout)

    def test_public_checkout_and_cpu(self):
        result = self.launch("scripts/serve.sh", "MMAudio", GPU="0")
        self.assertIn("mask=0 ", result.stdout)
        result = self.launch("scripts/serve.sh", "MMAudio", "--device", "cpu", GPU="1")
        self.assertIn("mask= args=", result.stdout)
        self.assertEqual(self.launch("scripts/serve.sh", "MMAudio").returncode, 2)
        self.policy.write_text("0,\n")
        self.assertEqual(
            self.launch("scripts/serve.sh", "MMAudio", GPU="0").returncode, 2
        )

    def test_validate_every_assignment_before_spawning(self):
        self.policy.write_text("1,2")
        for second in ("MMAudio=3", "listener=2", "foo=1", "invalid"):
            result = self.launch("scripts/start.sh", "listener=1", second)
            self.assertEqual(result.returncode, 2, result)
            self.assertNotIn("Starting", result.stdout)
            self.assertFalse((self.root / "logs").exists())
