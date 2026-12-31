"""AudioSR must resolve CLAP's local tokenizer throughout network construction."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from audiogenie.adapters.extras import AudioSRAdapter


class AudioSRSetup(TestCase):
    def test_roberta_is_local_during_latent_diffusion_init(self):
        initial = Path.cwd()
        with TemporaryDirectory() as folder, patch.object(sys, "path", sys.path.copy()):
            project = Path(folder).resolve()
            tokenizer = project / "models/AudioSep/roberta-base"
            tokenizer.mkdir(parents=True)
            (tokenizer / "config.json").write_text("{}")
            net = Mock()
            net.load_state_dict.return_value = ([], [])

            def build(**config):
                self.assertEqual(Path("roberta-base/config.json").read_text(), "{}")
                return net

            pipeline = SimpleNamespace(
                default_audioldm_config=lambda _: {"model": {"params": {}}},
                LatentDiffusion=build,
            )
            torch = Mock()
            torch.load.return_value = {"state_dict": {}}
            with patch.dict(
                sys.modules,
                {"audiosr": SimpleNamespace(pipeline=pipeline), "torch": torch},
            ):
                AudioSRAdapter(project, "cpu")
                self.assertEqual(Path.cwd(), initial)
                pipeline.LatentDiffusion = Mock(side_effect=ValueError("invalid model"))
                with self.assertRaisesRegex(ValueError, "invalid model"):
                    AudioSRAdapter(project, "cpu")
                self.assertEqual(Path.cwd(), initial)
