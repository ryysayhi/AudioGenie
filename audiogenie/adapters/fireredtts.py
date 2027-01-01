"""Local FireRedTTS 24 kHz voice cloning for English and Mandarin speech."""

import json
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ._speech import SpeechAdapter, language, save_mono, seed_model


def _cpu_weights(weights, work):
    """Upstream loads its CUDA speaker checkpoint without setting map_location."""
    import torch

    for name in ("fireredtts_gpt.pt", "fireredtts_token2wav.pt"):
        (work / name).symlink_to(weights / name)
    speaker = "fireredtts_speaker.bin"
    state = torch.load(weights / speaker, map_location="cpu", weights_only=True)
    torch.save(state, work / speaker)
    return work


def _load_model(project, device):
    source = project / "vendor/FireRedTTS"
    weights = project / "models/FireRedTTS"
    for name in (
        "fireredtts_gpt.pt",
        "fireredtts_token2wav.pt",
        "fireredtts_speaker.bin",
    ):
        if not (weights / name).is_file():
            raise FileNotFoundError(weights / name)
    deps = project / "deps"
    sys.path[:0] = [
        str(p.resolve())
        for p in (deps / "fireredtts", deps / "cosy_f5_packages", source)
    ]
    import torch
    from fireredtts.fireredtts import FireRedTTS
    from fireredtts.utils.utils import load_audio

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    class LocalFireRedTTS(FireRedTTS):
        # Upstream moves this input to "cuda" even for a CPU or non-default GPU.
        def extract_spk_embeddings(self, prompt_wav):
            _, _, audio = load_audio(audiopath=prompt_wav, sampling_rate=16000)
            return self.speaker_extractor(audio.to(self.device)).unsqueeze(0)

    # The upstream JSON contains a working-directory-relative codebook name.
    config = json.loads(
        (source / "configs/config_24k.json").read_text(encoding="utf-8")
    )
    embedding = config["flow"]["input_embedding"]
    embedding["codebook_path"] = str(source / embedding["codebook_path"])
    with TemporaryDirectory(dir=deps) as tmp:
        resolved = Path(tmp) / "config.json"
        resolved.write_text(json.dumps(config), encoding="utf-8")
        if torch.device(device).type == "cpu":
            weights = _cpu_weights(weights, Path(tmp))
        return LocalFireRedTTS(
            config_path=str(resolved), pretrained_path=str(weights), device=device
        )


class FireRedTTSAdapter(SpeechAdapter):
    model_name = "FireRedTTS"

    def __init__(self, project: Path, device: str, **options):
        super().__init__(project, options.get("speakers", {}))
        self.model = _load_model(self.project, device)

    def generate(self, request: dict, output: Path) -> None:
        text = request["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected spoken text")
        if (
            request.get("instruction")
            or request.get("voice_style")
            or request.get("style")
        ):
            logging.getLogger(__name__).warning(
                "FireRedTTS has no instruction input. Select CosyVoice2 for acting directions."
            )
        wav, _ = self._reference(request)
        with self.lock:
            seed_model(request.get("seed", 42))
            result = self.model.synthesize(
                prompt_wav=str(wav), text=text, lang=language(request)
            )
        save_mono(output, result.detach().cpu().float().squeeze(0).numpy(), 24000)
