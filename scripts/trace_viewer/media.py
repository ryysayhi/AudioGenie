"""Offline browser previews from local recordings. Keep the measured sources unchanged."""

import hashlib
import os
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path

import numpy as np
import soundfile as sf


@cache
def preview_encoder():
    """Prefer WebM for Chromium. Probe the actual binary before using codec-specific flags."""
    override = os.environ.get("AUDIOGENIE_TRACE_FFMPEG")
    envs = Path(os.environ.get("AG_ENVS") or Path(sys.prefix).parent)
    # The planner environment may only ship x264/AAC. Our existing speech
    # environment also has VP9/Opus. Never change PATH for model processes.
    candidates = (
        [override] if override else ["ffmpeg", str(envs / "bloom-tts/bin/ffmpeg")]
    )
    mp4 = None
    for name in candidates:
        path = shutil.which(name)
        if not path:
            continue
        try:
            listing = subprocess.check_output(
                [path, "-hide_banner", "-encoders"], text=True, stderr=subprocess.STDOUT
            )
        except (OSError, subprocess.CalledProcessError):
            continue
        codecs = {f[1] for line in listing.splitlines() if len(f := line.split()) >= 2}
        if {"libvpx-vp9", "libopus"} <= codecs:
            print(f"WebM previews using {path}", flush=True)
            return path, "webm"
        if not mp4 and {"libx264", "aac"} <= codecs:
            mp4 = path
    if mp4:
        print(f"MP4 previews using {mp4} (VP9/Opus unavailable)", flush=True)
        return mp4, "mp4"
    raise RuntimeError(
        "Cannot encode browser previews. Set AUDIOGENIE_TRACE_FFMPEG to an FFmpeg "
        "binary with libvpx-vp9 + libopus or libx264 + aac."
    )


def ffmpeg(*args):
    subprocess.run(
        [
            preview_encoder()[0],
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-threads",
            "2",
            *map(str, args),
        ],
        check=True,
    )


def waveform(wav, bins=800):
    signal, rate = sf.read(wav, dtype="float32", always_2d=True)
    samples = np.abs(signal).max(axis=1)
    peak = float(samples.max())
    rms = float(np.sqrt(np.mean(signal.astype("float64") ** 2)))
    count = min(len(samples), bins)
    maxes = np.maximum.reduceat(
        samples, np.linspace(0, len(samples), count, endpoint=False, dtype=int)
    )
    return dict(
        duration=len(signal) / rate,
        rate=rate,
        peak=round(20 * np.log10(max(peak, 1e-9)), 2),
        rms=round(20 * np.log10(max(rms, 1e-9)), 2),
        wave=np.rint(maxes / max(peak, 1e-9) * 100).astype(int).tolist(),
    )


def prepare(row, windows, directory):
    """Cache a web-compatible picture, two soundtracks, and unretouched poster frames."""
    dest = directory / row["case"]
    dest.mkdir(parents=True, exist_ok=True)
    video = Path(row["video"])
    mix = Path(row.get("mixed", {}).get("video", ""))
    # A failed first-pass window can have a planned path but no recording.
    files = [
        video,
        *(Path(w["wav"]) for w in windows if w.get("wav") and Path(w["wav"]).is_file()),
    ]
    if mix.is_file():
        files.append(mix)
    _, ext = preview_encoder()
    inputs = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    intervals = [(w.get("start"), w.get("end")) for w in windows]
    key = hashlib.sha256(
        str((ext, inputs, intervals, row["duration"])).encode()
    ).hexdigest()
    stamp = dest / "stamp"
    required = ["poster.jpg", "thumb.jpg", f"first.{ext}"]
    if mix.is_file():
        required.append(f"final.{ext}")
    if (
        stamp.is_file()
        and stamp.read_text() == key
        and all((dest / f).is_file() and (dest / f).stat().st_size for f in required)
    ):
        return dest
    print("Preparing", row["case"], flush=True)
    frame = min(1.25, row["duration"] * 0.2)
    ffmpeg(
        "-ss",
        frame,
        "-i",
        video,
        "-frames:v",
        1,
        "-vf",
        "scale=800:-2",
        "-q:v",
        3,
        dest / "poster.jpg",
    )
    ffmpeg(
        "-i", dest / "poster.jpg", "-vf", "scale=160:-2", "-q:v", 4, dest / "thumb.jpg"
    )
    # Encode the original silent picture once. The saved final video remuxes the same frames.
    picture = dest / f"picture.{ext}"
    video_args = (
        [
            "libvpx-vp9",
            "-b:v",
            0,
            "-crf",
            33,
            "-deadline",
            "realtime",
            "-cpu-used",
            5,
            "-row-mt",
            1,
        ]
        if ext == "webm"
        else ["libx264", "-preset", "veryfast", "-crf", 23]
    )
    ffmpeg(
        "-i",
        video,
        "-an",
        "-vf",
        "scale='min(iw,854)':-2,format=yuv420p",
        "-c:v",
        *video_args,
        "-threads",
        3,
        "-g",
        48,
        picture,
    )

    def mux(wav, target, track):
        ffmpeg(
            "-i",
            picture,
            "-i",
            wav,
            "-map",
            "0:v:0",
            "-map",
            track,
            "-c:v",
            "copy",
            "-c:a",
            "libopus" if ext == "webm" else "aac",
            "-b:a",
            "144k",
            "-ar",
            48000,
            "-t",
            row["duration"],
            dest / f"{target}.{ext}",
        )

    if mix.is_file():
        mux(mix, "final", "1:a:0")
    rate = 44100
    raw = np.zeros(round(row["duration"] * rate), dtype="float32")
    for w in windows:
        if not w.get("wav") or not Path(w["wav"]).is_file():
            continue
        if sf.info(w["wav"]).samplerate == rate:
            samples, _ = sf.read(w["wav"], dtype="float32", always_2d=True)
            x = samples.mean(axis=1)
        else:
            # Workers may use a different sample rate. Resample the preview only.
            pcm = subprocess.check_output(
                [
                    preview_encoder()[0],
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-i",
                    str(w["wav"]),
                    "-ar",
                    str(rate),
                    "-ac",
                    "1",
                    "-f",
                    "f32le",
                    "-",
                ]
            )
            x = np.frombuffer(pcm, dtype="<f4")
        start = round(w["start"] * rate)
        n = min(round(w["end"] * rate) - start, len(x), len(raw) - start)
        raw[start : start + n] = x[:n]
    sf.write(dest / "first.wav", raw, rate, subtype="PCM_16")
    mux(dest / "first.wav", "first", "1:a:0")
    stamp.write_text(key)
    return dest
