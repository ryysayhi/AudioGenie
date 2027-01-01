"""CosyVoice2 worker. Load one model and use a fresh instruction for each line."""

import logging
import sys
from pathlib import Path

from ._speech import ROLE_FILE, SpeechAdapter, load_roles, save_mono, seed_model


_END = "<|endofprompt|>"
_CUES = {"breath", "quick_breath", "laughter", "sigh", "cough"}


def _load_model(project, device):
    source = project / "vendor/CosyVoice"
    weights = project / "models/CosyVoice2-0.5B"
    config = weights / "cosyvoice2.yaml"
    # The upstream constructor tries to download missing paths as model IDs.
    if not config.is_file():
        raise FileNotFoundError(config)
    paths = (
        project / "deps/cosy_f5_packages",
        source,
        source / "third_party/Matcha-TTS",
    )
    sys.path[:0] = [str(p.resolve()) for p in paths]
    import torch
    from cosyvoice.cli.cosyvoice import CosyVoice2

    # Upstream creates its own default CUDA device and ONNX sessions.
    cuda = torch.cuda.is_available()
    if device != "auto" and device not in (("cuda", "cuda:0") if cuda else ("cpu",)):
        raise RuntimeError(
            f"CosyVoice2 cannot use {device!r}. Set CUDA_VISIBLE_DEVICES to one GPU "
            "and use cuda:0, or hide GPUs to use cpu."
        )
    return CosyVoice2(str(weights), fp16=cuda)


def _infer(model, request, wav, transcript):
    text = request["text"]
    if not isinstance(text, str) or not text.strip() or "<|" in text:
        raise ValueError("Expected spoken text without reserved tokens")
    cues = request.get("tags") or []
    if not isinstance(cues, list) or any(cue not in _CUES for cue in cues):
        raise ValueError(f"Expected a list of CosyVoice cues from {sorted(_CUES)}")
    text = "".join(f"[{cue}]" for cue in cues) + text
    speed = float(request.get("speed", 1.0))
    if not 0.25 <= speed <= 4:
        raise ValueError("CosyVoice speed must be in [0.25, 4]")
    kwargs = dict(stream=False, speed=speed, text_frontend=False)
    style = (
        request.get("instruction")
        or request.get("voice_style")
        or request.get("style")
        or ""
    )
    style = style.strip().removesuffix(_END).strip()
    if "<|" in style:
        raise ValueError("Reserved token in CosyVoice instruction")
    if style:
        # A zero_shot_spk_id would restore the cached transcript over this style.
        return model.inference_instruct2(text, style + _END, str(wav), **kwargs)
    if not transcript.strip():
        raise ValueError(
            "CosyVoice zero-shot synthesis requires a reference transcript"
        )
    return model.inference_zero_shot(text, transcript, str(wav), **kwargs)


def _collect(engine, batches):
    """Catch partial output when CosyVoice2's LLM thread fails before completion."""
    previous = set(engine.llm_end_dict)
    chunks = []
    try:
        for batch in batches:
            if any(
                not engine.llm_end_dict[k]
                for k in engine.llm_end_dict.keys() - previous
            ):
                raise RuntimeError("CosyVoice2 produced incomplete speech")
            chunks.append(batch["tts_speech"].detach().cpu().float())
    finally:
        # Upstream normally removes these entries after the last generator yield.
        for key in engine.llm_end_dict.keys() - previous:
            engine.tts_speech_token_dict.pop(key, None)
            engine.hift_cache_dict.pop(key, None)
            engine.llm_end_dict.pop(key, None)
    if not chunks:
        raise RuntimeError("CosyVoice2 returned no speech")
    return chunks


class CosyVoiceAdapter(SpeechAdapter):
    model_name = "CosyVoice2-0.5B"

    def __init__(self, project: Path, device: str, **options):
        speakers = load_roles(project, options.get("speaker_file", ROLE_FILE))
        speakers.update(options.get("speakers", {}))
        super().__init__(project, speakers)
        self.model = _load_model(self.project, device)
        if speakers:
            logging.getLogger(__name__).info(
                "CosyVoice2 loaded %d speaker roles", len(speakers)
            )

    def generate(self, request: dict, output: Path) -> None:
        import torch

        wav, transcript = self._reference(request)
        with self.lock:
            seed_model(request.get("seed", 42))
            batches = _infer(self.model, request, wav, transcript)
            chunks = _collect(self.model.model, batches)
        samples = torch.cat(chunks, dim=-1).squeeze(0).numpy()
        save_mono(output, samples, self.model.sample_rate)
