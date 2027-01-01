"""Optional Table 2 models. Each worker runs in the same moescore environment."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import math
import os
import sys


class AuffusionAdapter:
    model_name = "auffusion/auffusion"

    def __init__(self, project: Path, device: str, steps=100):
        import torch

        sys.path.insert(0, str(project / "vendor/Auffusion"))
        from auffusion_pipeline import AuffusionPipeline

        root = project / "models/Auffusion"
        if not (root / "condition_config.json").is_file():
            raise FileNotFoundError(root)
        self.device = device
        if device == "cpu":
            # Both of these upstream loaders use torch.load without map_location.
            # Prepare CPU copies just for construction, leaving the release intact.
            from tempfile import TemporaryDirectory

            with TemporaryDirectory() as tmp:
                local = Path(tmp)
                for item in root.iterdir():
                    if item.name in ("condition_adapter_0", "vocoder"):
                        (local / item.name).mkdir()
                        for file in item.iterdir():
                            target = local / item.name / file.name
                            if file.suffix == ".pt":
                                torch.save(
                                    torch.load(
                                        file, map_location="cpu", weights_only=True
                                    ),
                                    target,
                                )
                            else:
                                target.symlink_to(file)
                    else:
                        (local / item.name).symlink_to(item)
                self.net = AuffusionPipeline.from_pretrained(
                    tmp, device=device, dtype=torch.float32
                )
        else:
            self.net = AuffusionPipeline.from_pretrained(
                str(root), device=device, dtype=torch.float16
            )
        self.steps = int(steps)

    def generate(self, request, output):
        import numpy as np
        import soundfile as sf
        import torch

        generator = torch.Generator(device=self.device).manual_seed(request["seed"])
        seconds = float(request["duration"])
        with torch.inference_mode():
            pieces = [
                self.net(
                    prompt=request["prompt"],
                    generator=generator,
                    num_inference_steps=self.steps,
                    width=1024,
                    height=256,
                ).audios[0]
                for _ in range(math.ceil(seconds / 10))
            ]
        sf.write(output, np.concatenate(pieces)[: round(16000 * seconds)], 16000)


@contextmanager
def _audiosr_setup(project):
    # CLAP resolves "roberta-base" both at import and inside LatentDiffusion.
    # Keep this process-local change confined to startup, before HTTP threads.
    project = project.resolve()
    sys.path.insert(0, str(project / "vendor/versatile_audio_super_resolution"))
    previous = Path.cwd()
    try:
        os.chdir(project / "models/AudioSep")
        from audiosr import pipeline

        yield pipeline
    finally:
        os.chdir(previous)


class AudioSRAdapter:
    model_name = "audiosr_basic"

    def __init__(self, project: Path, device: str, steps=50):
        import torch

        # The upstream build_model unconditionally downloads even with ckpt_path set.
        with _audiosr_setup(project) as pipeline:
            config = pipeline.default_audioldm_config("basic")["model"]["params"]
            config["device"] = torch.device(device)
            net = pipeline.LatentDiffusion(**config)
        state = torch.load(
            project / "models/AudioSR/pytorch_model.bin",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )["state_dict"]
        missing, _ = net.load_state_dict(state, strict=False)
        if any(k.startswith("model.diffusion_model.") for k in missing):
            raise ValueError("AudioSR diffusion weights are incomplete")
        self.net = net.to(device).eval()
        self.pipeline, self.steps = pipeline, int(steps)

    def generate(self, request, output):
        import numpy as np
        import soundfile as sf

        path = request["input"]
        length = sf.info(path).duration
        fn = (
            self.pipeline.super_resolution_long_audio
            if length > 15
            else self.pipeline.super_resolution
        )
        audio = fn(self.net, path, seed=request["seed"], ddim_steps=self.steps)
        if hasattr(audio, "detach"):
            audio = audio.detach().float().cpu().numpy()
        sf.write(output, np.asarray(audio).reshape(-1)[: round(48000 * length)], 48000)


def _submodule(state, prefix):
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


class AudioSepAdapter:
    """Load only the text branch and separation net of the official AudioSep checkpoint."""

    model_name = "audiosep_base_4M_steps"

    def __init__(self, project: Path, device: str):
        import torch
        from torch import nn
        from transformers import RobertaConfig, RobertaModel, RobertaTokenizer

        sys.path.insert(0, str(project / "vendor/AudioSep"))
        from models.resunet import ResUNet30

        root = project / "models/AudioSep"
        config = RobertaConfig.from_pretrained(
            root / "roberta-base", local_files_only=True
        )
        self.tokenizer = RobertaTokenizer.from_pretrained(
            root / "roberta-base", local_files_only=True
        )
        self.text = RobertaModel(config)
        # Mirrors CLAP's default text_projection. The full training module also
        # creates an unused audio encoder and requests roberta-base online at import.
        self.projector = nn.Sequential(
            nn.Linear(config.hidden_size, 512), nn.ReLU(), nn.Linear(512, 512)
        )
        self.net = ResUNet30(input_channels=1, output_channels=1, condition_size=512)
        state = torch.load(
            root / "checkpoint/audiosep_base_4M_steps.ckpt",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )["state_dict"]
        text = _submodule(state, "query_encoder.model.text_branch.")
        if "embeddings.position_ids" not in self.text.state_dict():
            text.pop("embeddings.position_ids", None)
        self.text.load_state_dict(text)
        self.projector.load_state_dict(
            _submodule(state, "query_encoder.model.text_projection.")
        )
        self.net.load_state_dict(_submodule(state, "ss_model."))
        self.device = device
        for module in (self.text, self.projector, self.net):
            module.eval().to(device)

    def generate(self, request, output):
        import librosa
        import soundfile as sf
        import torch

        audio, _ = librosa.load(request["input"], sr=32000, mono=True)
        tokens = self.tokenizer(
            [request["prompt"]],
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            embedding = self.projector(self.text(**tokens).pooler_output)
            inputs = {
                "mixture": torch.as_tensor(audio, device=self.device)[None, None, :],
                "condition": torch.nn.functional.normalize(embedding, dim=-1),
            }
            if len(audio) > 30 * 32000:
                data = self.net.chunk_inference(inputs).reshape(-1)
            else:
                data = self.net(inputs)["waveform"].flatten().cpu().numpy()
        sf.write(output, data, 32000)
