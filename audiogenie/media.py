"""Media IO. Every segment is positioned once on the source timeline."""

from __future__ import annotations

import base64
from functools import lru_cache
import json
import math
import subprocess
from pathlib import Path


def ffmpeg(*args, capture=False):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "2", *map(str, args)]
    return subprocess.run(
        cmd, check=True, stdout=subprocess.PIPE if capture else None
    ).stdout


def video_duration(video):
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration:format=duration",
            "-of",
            "json",
            str(video),
        ]
    )
    info = json.loads(data)
    if not info["streams"]:
        raise ValueError(f"No video stream in {video}")
    value = float(info["streams"][0].get("duration") or info["format"]["duration"])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid video duration: {value}")
    return value


def visuals(image, video, duration, limit=16):
    """Timestamped frames work on image-capable servers without video_url support."""
    parts = []

    def append(label, source, seek=()):
        frame = ffmpeg(
            *seek,
            "-i",
            source,
            "-frames:v",
            "1",
            "-vf",
            "scale=640:640:force_original_aspect_ratio=decrease",
            "-f",
            "image2pipe",
            "-c:v",
            "mjpeg",
            "-threads",
            "1",
            "-",
            capture=True,
        )
        if not frame:
            return False
        parts.extend(
            [
                {"type": "text", "text": label},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,"
                        + base64.b64encode(frame).decode()
                    },
                },
            ]
        )
        return True

    if image and not append("Reference image", image):
        raise ValueError("Unreadable image")
    if video:
        n = min(limit, max(1, math.ceil(duration * 2)))
        for i in range(n):
            t = i * duration / n
            if not append(f"Video at {t:.3f}s", video, ("-ss", t)) and i == 0:
                raise ValueError("Unreadable video")
    return parts


def clip(video, start, length, output):
    ffmpeg(
        "-ss",
        start,
        "-i",
        video,
        "-t",
        length,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "scale=640:640:force_original_aspect_ratio=decrease,pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        output,
    )
    return output


def _wav_levels(wav):
    """Validate every sample and compute linear levels without summing channels."""
    import numpy as np

    if wav.format not in {"WAV", "WAVEX", "RF64"} or not len(wav):
        raise ValueError(f"Expected a nonempty WAV at {wav.name}")
    peak = energy = 0.0
    for block in wav.blocks(blocksize=65536, dtype="float64"):
        if not np.isfinite(block).all():
            raise ValueError("Invalid audio samples")
        peak = max(peak, float(np.abs(block).max()))
        energy += float(np.square(block).sum())
    if peak == 0:
        raise ValueError(f"Silent WAV at {wav.name}")
    return peak, math.sqrt(energy / (len(wav) * wav.channels))


def validate_wav(path):
    import soundfile as sf

    with sf.SoundFile(path) as f:
        _wav_levels(f)
        return len(f) / f.samplerate


def signal_info(wav) -> dict:
    """Report physical seconds and full-scale levels, even for very quiet effects."""
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(wav) as f:
        peak, rms = _wav_levels(f)
        # Lower the nominal trim threshold for recordings with little headroom above it.
        threshold = min(10 ** (-50 / 20), peak * 0.05)
        first, last = len(f), 0
        f.seek(0)
        offset = 0
        for block in f.blocks(blocksize=65536, dtype="float64", always_2d=True):
            active = np.flatnonzero(np.abs(block).max(axis=1) >= threshold)
            if active.size:
                first = min(first, offset + int(active[0]))
                last = offset + int(active[-1]) + 1
            offset += len(block)
        info = {
            "channels": f.channels,
            "duration": len(f) / f.samplerate,
            "peak_dbfs": 20 * math.log10(peak),
            "rms_dbfs": 20 * math.log10(rms),
            "leading_silence": first / f.samplerate,
            "trailing_silence": (len(f) - last) / f.samplerate,
            "silence_threshold_dbfs": 20 * math.log10(threshold),
        }
        # A lone click can have a relatively high sample peak in a nearly
        # silent foreground cue. Slide the window sample by sample so a real
        # attack straddling a block boundary still gets its full energy.
        if len(f) <= 2 * f.samplerate and info["rms_dbfs"] < -50:
            f.seek(0)
            samples = f.read(dtype="float64", always_2d=True)
            size = min(len(f), max(1, round(f.samplerate * 0.01)))
            power = np.mean(np.square(samples), axis=1)
            summed = np.cumsum(np.r_[0.0, power])
            strongest = float(np.max(summed[size:] - summed[:-size]))
            info["max_10ms_rms_dbfs"] = 10 * math.log10(strongest / size)
        return info


def _energy_window(samples, frames, rate):
    """Find the strongest contiguous window and keep the attack away from its edges."""
    import numpy as np

    power = np.square(samples, dtype="float64").sum(axis=1)
    cumulative = np.empty(len(power) + 1)
    cumulative[0] = 0
    np.cumsum(power, out=cumulative[1:])
    scores = cumulative[frames:] - cumulative[:-frames]
    best = int(scores.argmax())
    # An isolated hit can tie across many windows. The first maximum often puts
    # the hit on the very last sample. Prefer 15 ms of lead-in and keep its decay.
    window = power[best : best + frames]
    onset = int(np.argmax(window >= 0.01 * window.max()))
    lead = min(round(rate * 0.015), frames // 8)
    preferred = min(len(scores) - 1, max(0, best + onset - lead))
    lo, hi = sorted((best, preferred))
    # A faint noise floor should not break a tie, but never give up a strong transient.
    near = np.flatnonzero(scores[lo : hi + 1] >= scores[best] * 0.995)
    return lo + int(near[-1] if best <= preferred else near[0])


def _tempo_filters(ratio):
    """Use pitch-preserving steps up to 2x so FFmpeg does not skip samples."""
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Invalid speech tempo")
    filters = []
    while ratio > 2:
        filters.append("atempo=2")
        ratio /= 2
    if ratio > 1.001:
        filters.append(f"atempo={ratio:.6f}")
    return filters


def fit_take(source: Path, target: Path, event, *, video_offset=None) -> dict:
    """Prepare one event-local recording for both the listener and final mix."""
    import numpy as np
    import soundfile as sf

    source, target = Path(source), Path(target)
    seconds = event.duration
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive event duration")
    duration = validate_wav(source)
    result = {
        "source_wav": str(source),
        "source_duration": duration,
        "requested_duration": seconds,
        "wav": str(source),
        "duration": duration,
        "fit": "original",
        "tempo": 1.0,
        "offset": 0.0,
    }
    if video_offset is not None:
        if (
            event.audio_type != "sound_effect"
            or not math.isfinite(video_offset)
            or video_offset < 0
        ):
            raise ValueError("Invalid video effect offset")
        if target.exists() and target.samefile(source):
            raise ValueError("The fitted WAV must not replace its source")
        with sf.SoundFile(source) as audio:
            rate = audio.samplerate
            start = round(video_offset * rate)
            frames = max(1, round(seconds * rate))
            if start + frames > len(audio) + 1 or start >= len(audio):
                raise ValueError(
                    "Video soundtrack does not contain the requested interval"
                )
            audio.seek(start)
            samples = audio.read(frames, dtype="float32", always_2d=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, samples, rate, format="WAV", subtype="FLOAT")
        result.update(
            fit="video_crop",
            offset=start / rate,
            wav=str(target),
            duration=validate_wav(target),
        )
        return result
    if duration <= seconds + 1e-12:
        return result
    if target.exists() and target.samefile(source):
        raise ValueError("The fitted WAV must not replace its source")

    info = sf.info(source)
    rate = info.samplerate
    ratio = duration / seconds
    filters = _tempo_filters(ratio) if event.audio_type == "speech" else []
    if filters:
        rate = 48000
        raw = ffmpeg(
            "-i",
            source,
            "-af",
            ",".join(filters),
            "-ar",
            rate,
            "-f",
            "f32le",
            "-",
            capture=True,
        )
        samples = np.frombuffer(raw, dtype="<f4").reshape(-1, info.channels)
        result.update(fit="tempo", tempo=ratio)
    else:
        samples, rate = sf.read(source, dtype="float32", always_2d=True)
        result["fit"] = "crop"
    # atempo can return a few extra frames. Bound the actual recording now
    # so it cannot be sped up a second time by the mixer's legacy fallback.
    frames = max(1, math.floor(seconds * rate + 1e-7))
    start = 0
    if event.audio_type == "sound_effect" and len(samples) > frames:
        start = _energy_window(samples, frames, rate)
        result.update(fit="energy_crop", offset=start / rate)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        target, samples[start : start + frames], rate, format="WAV", subtype="FLOAT"
    )
    result.update(wav=str(target), duration=validate_wav(target))
    return result


def sustain_texture(
    source, target, *, fade_out=False, duration=None, prefix_seconds=7.8
):
    """Extend the first MMAudio texture across a failed second text window."""
    import numpy as np
    import soundfile as sf

    # The worker renders text in 8 s windows with 50 ms overlap. Leave a
    # guard interval before that transition. Never take samples from window 2.
    with sf.SoundFile(source) as audio:
        rate = audio.samplerate
        total = len(audio) if duration is None else round(rate * duration)
        if not 8 * rate < total <= 16 * rate or len(audio) < 8 * rate:
            raise ValueError("Expected a two-window texture of 8–16 seconds")
        if not 4 <= prefix_seconds <= 7.8:
            raise ValueError("Invalid texture prefix")
        prefix = audio.read(
            round(prefix_seconds * rate), dtype="float32", always_2d=True
        )
    overlap = round(0.24 * rate)
    if not 1 < overlap < len(prefix) // 2:
        raise ValueError("Invalid texture sample rate")
    # The two sides aren't generally phase coherent. Equal-power overlaps
    # preserve their expected level, with one final gain if the sum peaks.
    angle = np.linspace(0, np.pi / 2, overlap, dtype="float32")[:, None]
    out = np.empty((total, prefix.shape[1]), dtype="float32")
    out[: len(prefix)] = prefix
    joins = []
    end = len(prefix)
    while end < total:
        start = end - overlap
        joins.append(start / rate)
        out[start:end] *= np.cos(angle)
        out[start:end] += prefix[:overlap] * np.sin(angle)
        finish = min(total, start + len(prefix))
        out[end:finish] = prefix[overlap : finish - start]
        end = finish
    if fade_out:
        count = round(rate * 0.75)
        out[-count:] *= np.linspace(1, 0, count, dtype="float32")[:, None]
    out /= max(1.0, float(np.max(np.abs(out))))
    sf.write(target, out, rate, format="WAV", subtype="FLOAT")
    validate_wav(target)
    return dict(
        prefix_seconds=len(prefix) / rate,
        crossfade_seconds=overlap / rate,
        joins=joins,
        fade_out=fade_out,
    )


@lru_cache(maxsize=1)
def _denoise_delay():
    """Some FFmpeg builds compensate afftdn's latency, others pass it through."""
    import numpy as np

    probe = ffmpeg(
        "-f",
        "lavfi",
        "-i",
        r"aevalsrc=if(eq(n\,2400)\,0.8\,0):s=48000:d=0.15",
        "-af",
        "afftdn=nf=-35",
        "-f",
        "f32le",
        "-",
        capture=True,
    )
    y = np.frombuffer(probe, dtype="<f4")
    delay = int(np.argmax(np.abs(y))) - 2400
    if not 0 <= delay < 4800 or np.max(np.abs(y)) < 0.01:
        raise ValueError("Unable to measure denoiser delay")
    return delay


def process(source, action, target):
    if action == "trim":
        # Requiring sustained signal can skip a sequence of short impacts.
        # Remove only the measured leading gap, with a small onset margin.
        import soundfile as sf

        leading = signal_info(source)["leading_silence"]
        rate = sf.info(source).samplerate
        start = max(0, round((leading - 0.01) * rate))
        samples, rate = sf.read(source, start=start, dtype="float32")
        sf.write(target, samples, rate, format="WAV", subtype="FLOAT")
        validate_wav(target)
        return
    if action == "denoise":
        # Warm up the denoiser before the attack, flush its analysis window
        # at the end, then cut both guards on the input sample clock.
        count = round(validate_wav(source) * 48000)
        start = 4800 + _denoise_delay()
        filters = (
            "aresample=48000,adelay=4800S:all=1,apad=pad_len=4800,afftdn=nf=-35,"
            f"atrim=start_sample={start}:end_sample={start + count},asetpts=PTS-STARTPTS"
        )
        ffmpeg("-i", source, "-af", filters, "-c:a", "pcm_f32le", target)
        if round(validate_wav(target) * 48000) != count:
            raise ValueError("Denoising changed the clip length")
    elif action == "normalize":
        ffmpeg(
            "-i", source, "-af", "loudnorm=I=-18:TP=-2:LRA=11", "-ar", "48000", target
        )
        validate_wav(target)
    else:
        raise ValueError(f"Unknown repair: {action}")


def _gain(segment, first, length, rate):
    """Union of accepted intervals. Overlaps share one recording at the louder gain."""
    import numpy as np

    if "accepted" not in segment:
        return 10 ** (segment["volume_db"] / 20)
    gain = np.zeros(length, dtype="float32")
    for span in segment["accepted"]:
        start = max(0, round(span["start"] * rate) - first)
        end = min(length, round(span["end"] * rate) - first)
        if end <= start:
            continue
        level = 10 ** (span["volume_db"] / 20)
        target = gain[start:end]
        fade = min(round(rate * 0.004), len(target) // 2)
        if fade:
            ramp = np.linspace(0, level, fade, endpoint=False, dtype="float32")
            np.maximum(target[:fade], ramp, out=target[:fade])
            np.maximum(target[-fade:], ramp[::-1], out=target[-fade:])
        center = target[fade : len(target) - fade]
        np.maximum(center, level, out=center)
    return gain[:, None]


def mix(segments, duration, out: Path, video=None, *, supervised=True):
    """Apply the original timing and span masks before measured mix supervision."""
    from .mix_supervision import Stem, render
    import numpy as np
    import soundfile as sf

    rate = 48000
    total = round(duration * rate)
    stems = []
    for segment in segments:
        source = segment["wav_file"]
        first = round(rate * segment["start_time"])
        last = min(total, round(rate * segment["end_time"]))
        filters = []
        if segment["audio_type"] == "speech":
            ratio = sf.info(source).duration / (
                segment["end_time"] - segment["start_time"]
            )
            filters = _tempo_filters(ratio)
        options = ["-af", ",".join(filters)] if filters else []
        raw = ffmpeg(
            "-i",
            source,
            *options,
            "-ac",
            2,
            "-ar",
            rate,
            "-f",
            "f32le",
            "-",
            capture=True,
        )
        audio = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)[: last - first]
        if len(audio) == 0:
            raise ValueError(f"No samples for {source}")
        stems.append(
            Stem(segment, first, audio * _gain(segment, first, len(audio), rate))
        )
    wav = out / "final_mixed_audio.wav"
    trace = render(stems, total, rate, wav, supervised=supervised)
    result = {"audio": str(wav), "mix_trace": str(trace)}
    if video:
        mp4 = out / "final_video_with_audio.mp4"
        args = ["-i", video, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac"]
        try:
            ffmpeg(*args, "-c:v", "copy", mp4)
        except subprocess.CalledProcessError:
            ffmpeg(*args, "-c:v", "libx264", "-threads", "2", mp4)
        result["video"] = str(mp4)
    return result
