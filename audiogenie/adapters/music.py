"""Local text-to-music and lyrics-to-song workers. Neural networks load at startup."""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from audiogenie.model_library import music_checkpoint


def _paths(*paths: Path) -> None:
    for path in reversed(paths):
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _inputs(request: dict, limit: float) -> tuple[str, float]:
    prompt = request["prompt"].strip()
    duration = float(request["duration"])
    if not prompt:
        raise ValueError("A music or song style prompt is required")
    if not 0 < duration <= limit:
        raise ValueError(f"Duration must be in (0, {limit}] seconds")
    return prompt, duration


def _seed(request: dict) -> None:
    import numpy as np
    import torch

    seed = int(request.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _save(audio, output: Path, rate: int, duration: float) -> None:
    import numpy as np
    import soundfile as sf

    samples = audio.detach().float().cpu().numpy()
    if samples.ndim != 2 or samples.shape[0] not in (1, 2):
        raise ValueError(f"Invalid channels-first audio shape {samples.shape}")
    samples = samples[:, : max(1, round(rate * duration))]
    if not samples.size or not np.isfinite(samples).all() or not samples.any():
        raise ValueError("No usable audio returned by model")
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, samples.T / max(1.0, np.abs(samples).max()), rate, format="WAV")


class MusicGenAdapter:
    """Transformers' implementation of Facebook MusicGen."""

    def __init__(self, project: Path, device: str, **options):
        _paths(project / "deps/music-ext")
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        root = project / "models" / (options.get("model") or music_checkpoint("MusicGen"))
        self.model_name = root.name
        self.processor = AutoProcessor.from_pretrained(str(root), local_files_only=True)
        self.model = (
            MusicgenForConditionalGeneration.from_pretrained(str(root), local_files_only=True)
            .to(device)
            .eval()
        )
        self.device = device

    def generate(self, request: dict, output: Path) -> None:
        import torch

        prompt, duration = _inputs(request, 30)
        _seed(request)
        inputs = self.processor(text=[prompt], padding=True, return_tensors="pt").to(self.device)
        encoder = self.model.config.audio_encoder
        # Delayed codebooks need extra tokens to complete the last frame.
        length = (
            math.ceil(duration * encoder.frame_rate) + self.model.config.decoder.num_codebooks - 1
        )
        with torch.inference_mode():
            audio = self.model.generate(**inputs, do_sample=True, max_new_tokens=length)
        _save(audio[0], output, encoder.sampling_rate, duration)


def _inspire_encoder(input_size: int, pretrain_path: str):
    """Keep the upstream encoder's parameters and avoid its forced FlashAttention/GPU 0."""
    import torch
    from inspiremusic.transformer.qwen_encoder import QwenEmbeddingEncoder
    from transformers import Qwen2ForCausalLM

    class LocalEncoder(QwenEmbeddingEncoder):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.input_size = input_size
            self.model = Qwen2ForCausalLM.from_pretrained(
                pretrain_path,
                local_files_only=True,
                attn_implementation="sdpa",
                sliding_window=None,
            )
            self._output_size = self.model.config.hidden_size

        def forward_one_step(self, xs, masks, cache=None):
            # No padding in single-event decoding. An input-only mask would hide cached keys.
            out = self.model.model(inputs_embeds=xs, past_key_values=cache, use_cache=True)
            return out.last_hidden_state, masks, out.past_key_values

    return LocalEncoder()


@contextmanager
def _inspire_codec(source: Path):
    """The pinned Base checkpoint has six residual kernels per stage, not three."""
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config["resblock_kernel_sizes"] != [3, 7, 11]:
        yield source
        return
    config["resblock_kernel_sizes"] = [3, 5, 7, 9, 11, 13]
    config["resblock_dilation_sizes"] = [[1, 3, 5]] * 6
    # Matcha's flow and the standalone generator both read config.json from disk.
    with TemporaryDirectory(prefix="inspire-codec-") as folder:
        path = Path(folder)
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (path / "model.pt").symlink_to((source / "model.pt").resolve(strict=True))
        yield path


def _inspire_tokens(llm, duration: float, **conditioning):
    """Stop on the exact semantic token boundary before running the flow."""
    rate = 75  # InspireMusic-Base semantic frames/s, independent of output sample rate.
    required = math.ceil(duration * rate)
    # Upstream inference allows EOS at floor(0.9 * duration_to_gen * rate).
    # Raise that internal budget while keeping the requested time embedding
    # unchanged. islice caps actual decoding at 30 s even for a full-length slot.
    budget = math.ceil(required / (0.9 * rate))
    stream = llm.inference(**conditioning, duration_to_gen=budget, token_rate=rate)
    tokens = list(islice(stream, required))
    if len(tokens) != required:
        raise ValueError(f"InspireMusic stopped early: {len(tokens)}/{required} semantic frames")
    return tokens


def _inspire_rate(config, codec):
    # Base supplies the output rate in YAML. The 1.5B checkpoint puts it
    # in the decoder config and uses a separate training sample rate.
    rate = config.get("target_sample_rate")
    if rate is None:
        rate = json.loads((codec / "config.json").read_text())["sampling_rate"]
    return int(rate)


class InspireMusicAdapter:
    """InspireMusic text-conditioned LLM, flow and 48 kHz VQ decoder."""

    def __init__(self, project: Path, device: str, **options):
        _paths(
            project / "vendor/FunMusic",
            project / "vendor/CosyVoice/third_party/Matcha-TTS",
            project / "deps/music-ext",
            project / "deps/music-compat",
        )
        import torch
        from hyperpyyaml import load_hyperpyyaml
        from inspiremusic.music_tokenizer.vqvae import VQVAE
        from inspiremusic.text.tokenizer import get_tokenizer

        root = project / "models" / music_checkpoint("InspireMusic")
        self.model_name = root.name
        # The official model.pt records CUDA:0 tensors. The portable copy is remapped to CPU.
        codec = root / "music_tokenizer_portable"
        if not (codec / "model.pt").is_file():
            codec = root / "music_tokenizer"
        source = (root / "inspiremusic.yaml").read_text(encoding="utf-8")
        # The remainder configures the continuation frontend and training data pipeline.
        source = source.split("\nhift:", 1)[0].replace(
            "!new:inspiremusic.transformer.qwen_encoder.QwenEmbeddingEncoder",
            f"!apply:{__name__}._inspire_encoder",
        )
        with _inspire_codec(codec) as resolved:
            config = load_hyperpyyaml(
                source, {"basemodel_path": str(root), "generator_path": str(resolved)}
            )
            self.vocoder = VQVAE(str(resolved / "config.json"), str(resolved / "model.pt")).generator
        self.device = device
        self.rate = _inspire_rate(config, codec)
        tokenizer = "qwen-2.5" if self.model_name == "InspireMusic-1.5B" else "qwen-2.0"
        self.tokenizer = get_tokenizer(tokenizer, str(root))
        self.llm, self.flow = config["llm"], config["flow"]
        self.llm.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.llm.to(self.llm.dtype)
        for name, net in (("llm", self.llm), ("flow", self.flow)):
            net.load_state_dict(
                torch.load(root / f"{name}.pt", weights_only=True, map_location="cpu", mmap=True)
            )
            net.to(device).eval()
        self.vocoder.to(device).eval()

    def generate(self, request: dict, output: Path) -> None:
        import torch

        prompt, duration = _inputs(request, 30)
        _seed(request)
        ids = self.tokenizer.encode(prompt)
        text = torch.tensor([ids], dtype=torch.long, device=self.device)
        empty = text[:, :0]
        zero = text.new_zeros(1)
        with torch.inference_mode():
            tokens = _inspire_tokens(
                self.llm,
                duration,
                text=text,
                text_len=text.new_tensor([len(ids)]),
                audio_token=empty,
                audio_token_len=zero,
                prompt_text=empty,
                prompt_text_len=zero,
                prompt_audio_token=empty,
                prompt_audio_token_len=zero,
                embeddings=[
                    zero.double(),
                    zero.new_tensor([duration], dtype=torch.float64),
                    zero,
                ],
                task="text-to-music",
            )
            features = self.flow.inference(
                token=torch.cat(tokens, dim=1),
                token_len=text.new_tensor([len(tokens)]),
                sample_rate=self.rate,
            )
            audio = self.vocoder(features)
        _save(audio[0], output, self.rate, duration)


def _diffrhythm_lrc(raw: str, duration: float) -> str:
    """Normalize to the exact fixed-width [mm:ss.xx] parsed by DiffRhythm 1.2."""
    lines = []
    last = -1
    for line in raw.strip().splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\[(\d{1,2}):([0-5]\d)(?:\.(\d{1,3}))?\]\s*(.*)", line.strip())
        if not match:
            raise ValueError("Lyrics must have [mm:ss.xx] timestamps relative to the song event")
        minutes, seconds, fraction, words = match.groups()
        if not words:
            continue
        time = (int(minutes) * 60 + int(seconds)) * 100 + int(((fraction or "") + "00")[:2])
        if not last < time < duration * 100:
            raise ValueError("Lyric timestamps must increase and fall within the song")
        last = time
        lines.append(f"[{time // 6000:02d}:{time // 100 % 60:02d}.{time % 100:02d}]{words}")
    if not lines:
        raise ValueError("Expected at least one line of time-stamped lyrics")
    # The 2048-frame upstream tokenizer discards its final entry as an end marker.
    return "\n".join([*lines, lines[-1]])


def _configure_espeak(project: Path) -> None:
    """Use a manylinux 2.28-compatible eSpeak on older training hosts."""
    if os.environ.get("PHONEMIZER_ESPEAK_LIBRARY"):
        return
    import ctypes
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    for folder in ("music-espeak", "music-compat"):
        root = project / "deps" / folder
        libs = root / "piper_phonemize_cross.libs"
        if not libs.is_dir():
            continue
        # Phonemizer loads a temporary copy of libespeak-ng outside its RPATH.
        for library in libs.glob("libucd-*.so"):
            ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
        os.environ["ESPEAK_DATA_PATH"] = str(root / "piper_phonemize/espeak-ng-data")
        EspeakWrapper.set_library(str(next(libs.glob("libespeak-ng-*.so"))))
        return


class DiffRhythmAdapter:
    """DiffRhythm 1.2 short checkpoint with local MuQ-MuLan text conditioning."""

    model_name = "DiffRhythm-1_2 (95s)"

    def __init__(self, project: Path, device: str, **options):
        from contextlib import chdir

        root = project / "vendor/DiffRhythm"
        models = project / "models"
        # The vendor Llama blocks expect the tuple return from Transformers 4.51.
        _paths(
            root / "infer",
            root,
            project / "deps/music-compat",
            project / "deps/music-utils",
            project / "deps/music-py",
            project / "deps/music-ext",
        )
        import torch

        _configure_espeak(project)
        # Only startup uses the vendor tokenizer's process-relative resource paths.
        with chdir(root):
            import infer_utils as utils
            from infer import inference

            self.tokenizer = utils.CNENTokenizer()
            self.negative = utils.get_negative_style_prompt(device)
        self.utils, self.inference = utils, inference
        self.frames, self.device = 2048, device
        config = json.loads((root / "config/diffrhythm-1b.json").read_text())["model"]
        self.cfm = utils.CFM(
            transformer=utils.DiT(**config, max_frames=self.frames),
            num_channels=config["mel_dim"],
            max_frames=self.frames,
        )
        self.cfm = utils.load_checkpoint(
            self.cfm, str(models / "DiffRhythm-1_2/cfm_model.pt"), device=device, use_ema=False
        ).eval()
        style = models / "MuQ-MuLan-large"
        config = json.loads((style / "config.json").read_text())
        config["audio_model"]["name"] = str(models / "MuQ-large-msd-iter")
        config["text_model"]["name"] = str(models / "xlm-roberta-base")
        self.muq = utils.MuQMuLan(config)
        self.muq.load_state_dict(
            torch.load(
                style / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
            )
        )
        self.muq.to(device).eval()
        self.vae = torch.jit.load(
            str(models / "DiffRhythm-vae/vae_model.pt"), map_location=device
        ).eval()

    def generate(self, request: dict, output: Path) -> None:
        import torch

        prompt, duration = _inputs(request, 95)
        lyrics = _diffrhythm_lrc(request["lyrics"], duration)
        _seed(request)
        with torch.inference_mode():
            text, start, frames, length = self.utils.get_lrc_token(
                self.frames, lyrics, self.tokenizer, 95, self.device
            )
            cond, segments = self.utils.get_reference_latent(
                self.device, self.frames, False, None, None, self.vae
            )
            audio = self.inference(
                cfm_model=self.cfm,
                vae_model=self.vae,
                cond=cond,
                text=text,
                duration=frames,
                style_prompt=self.utils.get_style_prompt(self.muq, prompt=prompt),
                negative_style_prompt=self.negative,
                start_time=start,
                pred_frames=segments,
                batch_infer_num=1,
                song_duration=length,
                chunked=True,
            )[0]
        _save(audio.float() / 32767, output, 44100, duration)
