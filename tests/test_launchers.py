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
