"""Resident MMAudio worker. The caller supplies a single, already cut video shot."""

import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from threading import Lock


def _configure(project: Path) -> Path:
    source = project / "vendor/MMAudio"
    root = project / "models/MMAudio"
    for path in (
        source / "mmaudio/eval_utils.py",
        source / "mmaudio/ext/synchformer/divided_224_16x4.yaml",
        root / "hub/models--apple--DFN5B-CLIP-ViT-H-14-384/refs/main",
        root / "hub/models--nvidia--bigvgan_v2_44khz_128band_512x/refs/main",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing. See docs/MMAudio.md")
    sys.path[:0] = [str(project / "deps/mmaudio"), str(source)]
    # The upstream feature extractor loads two hard-coded repo IDs. Use the
    # prefilled, project-local HF cache in this dedicated worker process.
    os.environ["HF_HUB_CACHE"] = str(root / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import constants

    if Path(constants.HF_HUB_CACHE) != root / "hub" or not constants.HF_HUB_OFFLINE:
        raise RuntimeError(
            f"Start the MMAudio worker with HF_HUB_CACHE={root / 'hub'} HF_HUB_OFFLINE=1 "
            "before importing huggingface_hub"
        )
    return root


def _windows(samples, rate):
    """Yield sample ranges with 50 ms overlap for long text-only effects."""
    start = 0
    while True:
        end = min(samples, start + 8 * rate)
        yield start, end
        if end == samples:
            return
        start = end - rate // 20


def _video_frames(video, seconds, cfg):
    import torch
    from mmaudio.eval_utils import load_video

    info = load_video(video, cfg.duration, load_all_frames=False)
    if info.duration_sec < seconds - 0.25:
        raise ValueError(f"Video shorter than requested ({info.duration_sec}s vs {seconds}s)")
    clip, sync = info.clip_frames, info.sync_frames
    if not len(sync):
        raise ValueError("Video has no usable frames")
    if not len(clip):
        # A sub-125 ms tail can be rounded down to zero by the upstream
        # 8 fps sampler. Use its first 25 fps frame in CLIP's input range.
        clip = torch.nn.functional.interpolate(
            (sync[:1] + 1) / 2, size=(384, 384), mode="bicubic", align_corners=False
        ).clamp(0, 1)

    def fit(frames, count):
        # A short tail needs at least one full Synchformer window (16 frames).
        if len(frames) < count:
            frames = torch.cat((frames, frames[-1:].expand(count - len(frames), -1, -1, -1)))
        return frames[:count].unsqueeze(0)

    return fit(clip, cfg.clip_seq_len), fit(sync, int(cfg.duration * cfg.sync_frame_rate))


def _limit_before_clamp(_module, _inputs, audio):
    """Preserve transient shape before BigVGAN's hard clamp, with one gain per take."""
    signal = audio.float()
    peak = signal.abs().amax(dim=(-2, -1), keepdim=True)
    return signal / peak.clamp_min(1.0)


class MMAudioAdapter:
    def __init__(self, project: Path, device: str, **options):
        root = _configure(Path(project).resolve())
        import torch
        from mmaudio.eval_utils import all_model_cfg
        from mmaudio.model.flow_matching import FlowMatching
        from mmaudio.model.networks import get_my_mmaudio
        from mmaudio.model.utils.features_utils import FeaturesUtils

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        use_bf16 = self.device.type == "cuda" and not options.get("full_precision", False)
        dtype = torch.bfloat16 if use_bf16 and torch.cuda.is_bf16_supported() else torch.float32
        self.model_name = options.get("variant", "large_44k_v2")
        model = all_model_cfg[self.model_name]
        self.sequence = model.seq_cfg
        self.lock = Lock()
        self.cfg_strength = float(options.get("cfg_strength", 4.5))
        self.flow = FlowMatching(num_steps=int(options.get("num_steps", 25)))
        if self.flow.num_steps < 1 or not math.isfinite(self.cfg_strength):
            raise ValueError("Invalid MMAudio sampling options")
        self.features = (
            FeaturesUtils(
                tod_vae_ckpt=root / model.vae_path,
                synchformer_ckpt=root / model.synchformer_ckpt,
                mode=model.mode,
                bigvgan_vocoder_ckpt=root / model.bigvgan_16k_path
                if model.bigvgan_16k_path
                else None,
                need_vae_encoder=False,
            )
            .to(self.device, dtype)
            .eval()
        )
        # In the local 44 kHz BigVGAN v2, conv_post is immediately followed by
        # clamp(-1, 1). Normalizing after generate() cannot recover those peaks.
        vocoder = self.features.tod.vocoder
        if getattr(vocoder, "use_tanh_at_final", None) is False:
            vocoder.conv_post.register_forward_hook(_limit_before_clamp)
        self.net = get_my_mmaudio(model.model_name).to(self.device, dtype).eval()
        self.net.load_weights(
            torch.load(root / model.model_path, map_location="cpu", weights_only=True, mmap=True)
        )

    def _render(self, seconds, video, prompt, negative, rng):
        from mmaudio.eval_utils import generate

        # Keep the global SequenceConfig untouched between requests.
        cfg = replace(self.sequence, duration=max(1.0, seconds))
        clip, sync = _video_frames(video, seconds, cfg) if video else (None, None)
        self.net.update_seq_lengths(cfg.latent_seq_len, cfg.clip_seq_len, cfg.sync_seq_len)
        waves = generate(
            clip,
            sync,
            [prompt],
            negative_text=[negative],
            feature_utils=self.features,
            net=self.net,
            fm=self.flow,
            rng=rng,
            cfg_strength=self.cfg_strength,
        )
        return waves[0].float().cpu().reshape(-1).numpy()

    def generate(self, request: dict, output: Path) -> None:
        duration = float(request["duration"])
        video = Path(request["video"]) if request.get("video") else None
        prompt = (request.get("prompt") or "").strip()
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("MMAudio requires a finite positive duration")
        if video is not None and duration > 8:
            raise ValueError("Cut videos into shots of at most 8 seconds before calling MMAudio")
        if not video and not prompt:
            raise ValueError("MMAudio requires a video or text prompt")
        if video is not None and not video.is_file():
            raise FileNotFoundError(video)

        import numpy as np
        import soundfile as sf
        import torch

        rate = self.sequence.sampling_rate
        samples = max(1, round(duration * rate))
        audio = np.empty(samples, dtype=np.float32)
        negative = request.get("negative_prompt", "low quality") or ""
        rng = torch.Generator(device=self.device).manual_seed(int(request.get("seed", 42)))
        # update_seq_lengths mutates model buffers. Keep requests serialized.
        with self.lock, torch.inference_mode():
            for start, end in _windows(samples, rate):
                length = end - start
                wave = self._render(length / rate, video, prompt, negative, rng)[:length]
                if len(wave) != length or not np.isfinite(wave).all():
                    raise RuntimeError("Invalid or incomplete MMAudio waveform")
                overlap = rate // 20 if start else 0
                if overlap:
                    fade = np.linspace(0, 1, overlap, dtype=np.float32)
                    audio[start : start + overlap] *= 1 - fade
                    audio[start : start + overlap] += fade * wave[:overlap]
                audio[start + overlap : end] = wave[overlap:]
        peak = float(np.abs(audio).max())
        if peak <= 1 / 32768:
            raise RuntimeError("Silent MMAudio waveform")
        output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output, audio / max(1, peak), rate, format="WAV", subtype="PCM_16")
