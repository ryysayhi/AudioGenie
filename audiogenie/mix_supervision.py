"""Measured mix corrections. No retiming, source mutation or model calls."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import subprocess

import numpy as np
import soundfile as sf

from .plan import write

TARGET_LUFS = -20.0
MAX_TRUE_PEAK = -1.5
DIALOGUE_MARGIN = 1.0
MAX_BOOST = 12.0
MAX_DUCK = 12.0
LOCAL_DUCK = 3.0
MAX_EFFECT_DUCK = 9.0


@dataclass
class Stem:
    """A local waveform with its planned gain and any V2A mask already applied."""

    segment: dict
    start: int
    pcm: np.ndarray

    @property
    def end(self):
        return self.start + len(self.pcm)


def _db(x):
    return 20 * math.log10(x) if x > 0 else None


def _rms(x):
    return math.sqrt(float(np.mean(np.square(x, dtype=np.float64))))


def _meter(samples, rate):
    """Measure true peaks and gated integrated loudness on the exact stereo timeline."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-nostats",
        "-v",
        "info",
        "-threads",
        "1",
        "-f",
        "f32le",
        "-ar",
        str(rate),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    process = subprocess.run(
        cmd,
        input=samples.astype("<f4", copy=False).tobytes(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    log = process.stderr.decode(errors="replace")
    if process.returncode:
        raise RuntimeError("FFmpeg EBU R128 measurement failed: " + log[-600:])
    summary = log.rsplit("Summary:", 1)[-1]

    def value(key):
        match = re.search(r"(?m)^\s*" + key + r":\s*([+\-.\d]+|[-+]?inf)", summary)
        if not match:
            raise ValueError("Missing EBU R128 field " + key)
        number = float(match[1])
        return number if math.isfinite(number) else None

    lufs = value("I")
    # EBU R128 gating needs at least one 400 ms block.
    if lufs is not None and (len(samples) < 0.4 * rate or lufs <= -70):
        lufs = None
    return dict(
        lufs=lufs,
        true_peak_dbtp=value("Peak"),
        sample_peak_dbfs=_db(float(np.max(np.abs(samples)))),
        rms_dbfs=_db(_rms(samples)),
    )


def _loud_end(pcm, side):
    """Protect a natural, sustained build-up even if no motion repair was needed."""
    if side == "start":
        pcm = pcm[::-1]
    levels = [_rms(part) for part in np.array_split(pcm, 4)]
    return (
        min(levels) > 0.001
        and levels[-1] >= 2 * levels[0]
        and all(b >= a * 0.9 for a, b in zip(levels, levels[1:]))
    )


def _joins(stems, rate):
    """Blend sustained fills and short internal gaps into video audio of the same ID."""
    boundaries = {}
    for s in stems:
        for span in s.segment.get("accepted", []):
            a = max(s.start, round(rate * span["start"]))
            b = min(s.end, round(rate * span["end"]))
            for key in (("start", b), ("end", a)):
                boundaries.setdefault(key, []).append((span["id"], s, a, b))
    decisions = []
    for s in stems:
        event = s.segment
        if (
            event["audio_type"] != "sound_effect"
            or "accepted" in event
            or "id" not in event
        ):
            continue
        # A filter can return a few milliseconds less than the intended slot.
        # Use the exact planned seam for comparison only, never pad or stretch.
        end = s.end
        if "end_time" in event:
            planned = round(rate * event["end_time"])
            if 0 < planned - end <= min(round(rate * 0.03), len(s.pcm) // 2):
                end = planned
        corrections = {}
        short = {}
        for side, cut in (("start", s.start), ("end", end)):
            for key, other, a, b in boundaries.get((side, cut), []):
                if key != event["id"] and not re.fullmatch(
                    re.escape(key) + r"_part\d+", event["id"]
                ):
                    continue
                n = min(rate // 2, b - a, len(s.pcm))
                if n <= 0:
                    continue
                v = other.pcm[a - other.start : b - other.start]
                v = v[-n:] if side == "start" else v[:n]
                fill = s.pcm[:n] if side == "start" else s.pcm[-n:]
                vrms, frms = _rms(v), _rms(fill)
                difference = _db(frms / vrms) if vrms else None
                decision = dict(
                    id=event["id"],
                    original_id=key,
                    side=side,
                    time=cut / rate,
                    window_s=n / rate,
                    video_dbfs=_db(vrms),
                    fill_dbfs=_db(frms),
                    before_delta_db=difference,
                    correction_db=0.0,
                )
                decisions.append(decision)
                if side == "end" and end != s.end:
                    decision["tail_gap_s"] = (end - s.end) / rate
                if frms == 0 or vrms < 0.001:
                    decision["reason"] = "silence"
                elif float(np.max(np.abs(fill))) / frms > 8:
                    decision["reason"] = "transient"
                elif difference <= 6:
                    decision["reason"] = "no_excess"
                elif any(
                    span["id"] != key
                    and span["start"] < b / rate
                    and span["end"] > a / rate
                    for span in other.segment["accepted"]
                ):
                    decision["reason"] = "overlapping_video_sources"
                elif len(s.pcm) < rate or n < rate * 0.3:
                    decision["reason"] = "short_event"
                    if rate * 0.04 <= n == len(s.pcm) and difference >= 12:
                        short[side] = decision
                else:
                    attenuation = min(26.0, difference - 3.0)
                    decision.update(
                        reason="sustained_level_jump", correction_db=-attenuation
                    )
                    corrections[side] = -attenuation
                break
        # A brief internal insert can have a different recording gain. Require
        # evidence from BOTH sides, and protect isolated impacts even if their
        # crest factor is low (most energy in a quarter of the insert).
        if (
            len(short) == 2
            and short["start"]["original_id"] == short["end"]["original_id"]
        ):
            energy = np.cumsum(np.r_[0, np.sum(s.pcm.astype(np.float64) ** 2, axis=1)])
            width = max(1, len(s.pcm) // 4)
            if np.max(energy[width:] - energy[:-width]) < 0.75 * energy[-1]:
                jump = min(d["before_delta_db"] for d in short.values())
                gain = -min(26.0, jump - 3.0)
                for side, d in short.items():
                    d.update(reason="short_gap_level_jump", correction_db=gain)
                    corrections[side] = gain
        if not corrections:
            continue
        # Preserve a reviewed approach or departure. A local ramp at its
        # loud end could reverse the direction of the movement.
        loud_end = {"rise": "end", "fall": "start"}.get(event.get("motion"))
        if len(corrections) == 1:
            side, gain = next(iter(corrections.items()))
            if loud_end == side or _loud_end(s.pcm, side):
                s.pcm *= 10 ** (gain / 20)
                continue
        # A two-sided mismatch implies a different recording level throughout
        # the fill. One mismatched boundary only needs a local transition.
        envelope = np.zeros(len(s.pcm), dtype=np.float32)
        n = len(s.pcm) if len(corrections) == 2 else min(len(s.pcm), round(rate * 1.5))
        target = envelope[:n] if "start" in corrections else envelope[-n:]
        target[:] = np.linspace(
            corrections.get("start", 0), corrections.get("end", 0), n
        )
        s.pcm *= np.power(10.0, envelope / 20)[:, None]
    return decisions


def _effect_fades(stems, rate):
    """Taper hard cuts in independent effects. V2A masks already have edge ramps."""
    changes = []
    window = round(0.012 * rate)
    for s in stems:
        if s.segment["audio_type"] != "sound_effect" or "accepted" in s.segment:
            continue
        if len(s.pcm) < 2 * window:
            continue  # A very short cue may be one impulse.
        for side, pcm, ms in (("start", s.pcm, 1), ("end", s.pcm[::-1], 3)):
            n = round(ms * rate / 1000)
            jump = float(np.max(np.abs(pcm[0])))
            if n < 2 or jump < 0.001:
                continue
            edge = pcm[:n]
            # Preserve isolated spikes and brief bursts in either channel. A
            # sustained sound crossing a cut has energy beyond the ramp too.
            if any(
                np.max(np.abs(ch[:n])) > 4 * _rms(ch) or _rms(ch[:n]) > 4 * _rms(ch[n:])
                for ch in pcm[:window].T
            ):
                continue
            edge *= np.sin(np.linspace(0, np.pi / 2, n))[:, None] ** 2
            changes.append(
                dict(id=s.segment.get("id"), side=side, frames=n, edge_dbfs=_db(jump))
            )
    return changes


def _midband_power(samples, block):
    """Energy around consonants in each 100 ms block (10 Hz per bin)."""
    taper = np.hanning(block)[:, None]
    powers = []
    for start in range(0, len(samples), block):
        frame = samples[start : start + block]
        spectrum = np.fft.rfft(frame * taper[: len(frame)], n=block, axis=0)
        powers.append(np.sum(np.abs(spectrum[80:420]) ** 2))
    return np.array(powers)


def _overlapping_effects(voice, stems, gain):
    """Align independent effects with the voice after the ordinary bus duck."""
    for s in stems:
        if s.segment["audio_type"] != "sound_effect" or "accepted" in s.segment:
            continue
        a, b = max(voice.start, s.start), min(voice.end, s.end)
        if a < b:
            fx = np.zeros_like(voice.pcm)
            fx[a - voice.start : b - voice.start] = (
                s.pcm[a - s.start : b - s.start] * gain[a:b, None]
            )
            yield s.segment.get("id"), fx


def _duck_masker(voice, backing, effects, block, active, decision):
    """Reduce a single dominant effect only while it masks foreground words."""
    before = _db(_rms(voice) / _rms(backing))
    if before >= DIALOGUE_MARGIN:
        return
    speech = _midband_power(voice, block)
    bed = _midband_power(backing, block)
    initial = bed[active].sum()
    if initial <= speech[active].sum():
        return
    for name, fx in effects:
        power = _midband_power(fx, block)
        other = _midband_power(backing - fx, block)
        masked = active & (power > 2 * speech) & (power > 2 * other)
        dominant = power[masked].sum()
        if dominant <= max(1e-20, 2 * other[active].sum()):
            continue
        depth = min(
            MAX_EFFECT_DUCK,
            10 * math.log10(dominant / max(1e-20, speech[masked].sum())),
        )
        # Keep a continuous envelope through adjacent 100 ms blocks. Both
        # 15 ms shoulders lie inside the voiced interval, preserving pauses.
        envelope = np.zeros(len(voice), dtype="float32")
        boundaries = np.diff(masked, prepend=False, append=False)
        spans = np.flatnonzero(boundaries).reshape(-1, 2)
        for start, end in spans:
            span = envelope[start * block : end * block]
            t = np.arange(len(span))
            span[:] = np.minimum(1, np.minimum(t, t[::-1]) / (0.15 * block))
        proposed = backing - fx * (1 - 10 ** (-depth * envelope[:, None] / 20))
        remaining = _midband_power(proposed, block)[active].sum()
        if _rms(proposed) >= _rms(backing) or remaining >= initial:
            continue
        decision["effect_duck"] = dict(
            id=name,
            depth_db=depth,
            blocks=int(masked.sum()),
            windows=[
                [
                    round(decision["start"] + 0.1 * int(start), 5),
                    min(decision["end"], round(decision["start"] + 0.1 * int(end), 5)),
                ]
                for start, end in spans
            ],
            before_margin_db=before,
            midband_drop_db=10 * math.log10(initial / max(1e-20, remaining)),
        )
        backing[:] = proposed
        return


def _level_voice(pcm, backing, rate, decision, effects=()):
    """Measure voiced intervals after ducking. Lift masked syllables within peak headroom."""
    level = _rms(pcm)
    block = max(1, round(rate * 0.1))
    blocks = np.arange(0, len(pcm), block)

    def powers(samples):
        return np.add.reduceat(
            np.mean(np.square(samples, dtype=np.float64), axis=1), blocks
        )

    voice = powers(pcm)
    active = voice >= np.diff(np.r_[blocks, len(pcm)]) * max(0.001, level * 0.2) ** 2
    bed = powers(backing) * active
    if not bed.any():
        return

    # Smooth over neighboring voiced blocks only. Loud effects during pauses
    # must not force the next words up or hide a weak final syllable.
    def smooth(x):
        return np.convolve(x, [1, 2, 1], mode="full")[1:-1]

    def margins(power):
        ratio = smooth(power * active) / np.maximum(smooth(bed), 1e-20)
        return 10 * np.log10(np.maximum(ratio, 1e-20)) + decision["voice_gain_db"]

    before = margins(voice)
    decision["min_voiced_margin_db"] = float(before[active].min())
    needed = np.where(active, DIALOGUE_MARGIN - before, 0.0)
    # If no word clears the target by even 1 dB, retain a common lift for
    # the whole utterance. Only count intervals with speech on both buses.
    if before[active].max() < DIALOGUE_MARGIN + 1:
        overall = 10 * np.log10(voice[active].sum() / bed.sum())
        shortage = DIALOGUE_MARGIN - decision["voice_gain_db"] - overall
        needed[active] = np.maximum(needed[active], shortage)
    # A low voice and a bright effect can overlap in the speech band while
    # the broadband margin still looks adequate. Spend extra peak headroom
    # only where both measurements indicate competition.
    limit = np.full(len(blocks), 6.0)
    if rate >= 12000 and before[active].min() < DIALOGUE_MARGIN:
        mids = smooth(_midband_power(pcm, block) * active)
        competing = smooth(_midband_power(backing, block) * active)
        masked = (
            active
            & (before < 3)
            & (mids * 10 ** ((decision["voice_gain_db"] + 6) / 10) < competing)
        )
        if masked.any():
            needed[masked] = np.maximum(needed[masked], 3 - before[masked])
            limit[masked] = 9
            decision["midband_masked_blocks"] = int(masked.sum())
    if needed.max() < 1:
        return
    step = max(1, round(rate * 0.01))
    starts = np.arange(0, len(pcm), step)
    peaks = np.maximum.reduceat(np.max(np.abs(pcm), axis=1), starts)
    # Shared stereo gain. Each ramp endpoint respects the peaks of both
    # adjacent blocks, including peaks on a block boundary. Leave pauses alone.
    gains = np.zeros_like(peaks)
    budget = needed[starts // block]
    voiced = (budget >= 1) & (peaks > max(0.001, level * 0.1))
    gains[voiced] = np.minimum(
        np.minimum(limit[starts[voiced] // block], budget[voiced]),
        20 * np.log10(peaks.max() / peaks[voiced]),
    )
    edges = np.minimum(np.r_[0, gains], np.r_[gains, 0])
    ramp = np.interp(np.arange(len(pcm)), np.arange(len(edges)) * step, edges)
    decision["max_syllable_lift_db"] = float(ramp.max())
    pcm *= np.power(10.0, ramp / 20)[:, None]
    decision["syllable_lift_rms_db"] = _db(_rms(pcm) / level)
    decision["min_voiced_margin_before_lift_db"] = decision["min_voiced_margin_db"]
    if effects and decision.get("midband_masked_blocks"):
        _duck_masker(
            pcm * 10 ** (decision["voice_gain_db"] / 20),
            backing,
            effects,
            block,
            active,
            decision,
        )
        bed = powers(backing) * active
    decision["min_voiced_margin_db"] = float(margins(powers(pcm))[active].min())


def _balance(stems, shape, rate):
    background = np.zeros(shape, dtype=np.float32)
    voices = []
    for s in stems:
        if s.segment["audio_type"] == "speech":
            voices.append(s)
        else:
            background[s.start : s.end] += s.pcm
    reduction = np.zeros(len(background), dtype=np.float32)
    decisions = []
    for s in voices:
        level = _rms(s.pcm)
        backing = background[s.start : s.end]
        bed = _rms(backing)
        margin = _db(level / bed) if bed else None
        # Preserve low planned levels for distant or incidental voices.
        target = DIALOGUE_MARGIN + min(0.0, s.segment.get("volume_db", -6) + 6)
        correction = 0 if margin is None or level < 0.001 else max(0.0, target - margin)
        boost = min(MAX_BOOST, correction * 0.65)
        duck = min(MAX_DUCK, correction - boost)
        decisions.append(
            dict(
                id=s.segment.get("id"),
                start=s.start / rate,
                end=s.end / rate,
                speech_dbfs=_db(level),
                background_dbfs=_db(bed),
                before_margin_db=margin,
                target_margin_db=target,
                syllable_lift_rms_db=0.0,
                voice_gain_db=boost,
                duck_db=duck,
                max_duck_db=duck,
            )
        )
        if not bed or level < 0.001:
            continue
        # Keep actual pauses audible. Soft shoulders extend outside speech only
        # on the backing bus. Concurrent speakers never stack the attenuation.
        step = round(0.1 * rate)
        for i in range(0, len(s.pcm), step):
            block = _rms(s.pcm[i : i + step])
            if block < max(0.001, level * 0.05):
                continue
            depth = duck
            if target == DIALOGUE_MARGIN and duck < MAX_DUCK and block >= level * 0.2:
                # Use 300 ms of context to avoid pumping on individual consonants.
                window = slice(max(0, i - step), i + 2 * step)
                local = _rms(backing[window])
                if local:
                    need = target - boost - _db(_rms(s.pcm[window]) / local)
                    depth = min(MAX_DUCK, duck + LOCAL_DUCK, max(duck, need))
                    decisions[-1]["max_duck_db"] = max(
                        decisions[-1]["max_duck_db"], depth
                    )
            if not depth:
                continue
            start = s.start + i
            end = min(s.end, start + step)
            lo = max(0, start - round(0.06 * rate))
            hi = min(len(background), end + round(0.20 * rate))
            view = reduction[lo:hi]
            envelope = np.interp(
                np.arange(lo, hi), [lo, start, end, hi], [0.0, depth, depth, 0.0]
            )
            np.maximum(view, envelope, out=view)
    gain = np.power(10.0, -reduction / 20)
    background *= gain[:, None]
    for s, d in zip(voices, decisions):
        if d["target_margin_db"] == DIALOGUE_MARGIN and d["speech_dbfs"] is not None:
            effects = ()
            if (
                "volume_db" in s.segment
                and d["voice_gain_db"] == MAX_BOOST
                and d["duck_db"] == MAX_DUCK
                and not any(
                    v is not s and v.start < s.end and v.end > s.start for v in voices
                )
            ):
                effects = _overlapping_effects(s, stems, gain)
            _level_voice(s.pcm, background[s.start : s.end], rate, d, effects)
        s.pcm *= 10 ** (d["voice_gain_db"] / 20)
        bed = _rms(background[s.start : s.end])
        d["after_margin_db"] = _db(_rms(s.pcm) / bed) if bed else None
    for s in voices:
        background[s.start : s.end] += s.pcm
    return background, decisions


def _measure_steps(samples, joins, name, rate):
    for item in joins:
        cut = round(item["time"] * rate)
        n = round(item["window_s"] * rate)
        left, right = _rms(samples[cut - n : cut]), _rms(samples[cut : cut + n])
        item[name] = _db(right / left) if left else None


def _lift_quiet_effects(samples, rate, master):
    """Lift the quieter material between isolated peaks on an effects-only bus."""
    gain = master["gain_db"]
    deficit = master["requested_db"] - gain
    extra = min(4.0, MAX_BOOST - gain)
    if (
        not master["peak_limited"]
        or deficit < 5
        or extra < 1
        or len(samples) < 2 * rate
    ):
        return samples
    # Link both channels. Leave a 2 dB safety margin for intersample peaks
    # before verifying the actual loudness and true peak of the proposed mix.
    block = max(1, round(rate * 0.01))
    starts = np.arange(0, len(samples), block)
    peaks = np.maximum.reduceat(np.max(np.abs(samples), axis=1), starts)
    protected = np.flatnonzero(peaks >= 10 ** ((MAX_TRUE_PEAK - extra - 2) / 20))
    if (
        not len(protected)
        or len(protected) > 0.05 * len(starts)
        or np.count_nonzero(peaks > 0.001) < 0.2 * len(starts)
    ):
        return samples
    # Keep each transient at its original level, with 20 ms lookahead and
    # an 80 ms recovery. Overlaps use the more conservative envelope.
    envelope = np.full(len(starts) + 1, extra)
    for i in protected:
        lo, hi = max(0, i - 2), min(len(envelope), i + 10)
        ramp = np.interp(
            np.arange(lo, hi), [i - 2, i, i + 1, i + 9], [extra, 0, 0, extra]
        )
        envelope[lo:hi] = np.minimum(envelope[lo:hi], ramp)
    lift = np.interp(
        np.arange(len(samples)) / block, np.arange(len(envelope)), envelope
    )
    proposed = samples * np.power(10.0, lift[:, None] / 20).astype("float32")
    stats = _meter(proposed, rate)
    if (
        stats["true_peak_dbtp"] is None
        or stats["true_peak_dbtp"] > MAX_TRUE_PEAK - 0.1
        or stats["lufs"] is None
        or stats["lufs"] > TARGET_LUFS
        or stats["lufs"] < TARGET_LUFS - deficit + 0.5
    ):
        return samples
    master["quiet_effect_lift"] = dict(
        max_db=extra, protected_blocks=len(protected), block_ms=10
    )
    return proposed


def render(stems, total, rate, wav: Path, *, supervised):
    """Run the balance pass and verify the encoded WAV, keeping the legacy sum available."""
    samples = np.zeros((total, 2), dtype=np.float32)
    for s in stems:
        samples[s.start : s.end] += s.pcm
    peak = float(np.max(np.abs(samples)))
    if peak <= 0 or not math.isfinite(peak):
        raise ValueError("Empty or invalid mix")
    trace = dict(
        mode="supervised" if supervised else "legacy",
        rate=rate,
        frames=total,
        joins=[],
        speech=[],
    )
    legacy_scale = 1 / max(1, peak / 0.98)
    if not supervised:
        samples /= max(1, peak / 0.98)
        trace["master"] = dict(gain_db=_db(legacy_scale))
    else:
        trace["before"] = _meter(samples, rate)
        trace["joins"] = _joins(stems, rate)
        _measure_steps(samples, trace["joins"], "mix_before_step_db", rate)
        trace["effect_fades"] = _effect_fades(stems, rate)
        if (
            trace["effect_fades"]
            or any(s.segment["audio_type"] == "speech" for s in stems)
            or any(j["correction_db"] for j in trace["joins"])
        ):
            samples, trace["speech"] = _balance(stems, samples.shape, rate)
            staged = _meter(samples, rate)
        else:
            staged = trace["before"]
        trace["balanced"] = staged
        trace["dialogue_policy"] = dict(
            target_margin_db=DIALOGUE_MARGIN,
            max_boost_db=MAX_BOOST,
            max_duck_db=MAX_DUCK,
            max_effect_duck_db=MAX_EFFECT_DUCK,
            attack_ms=60,
            release_ms=200,
        )
        lufs = staged["lufs"]
        # Preserve the level of isolated short cues. Sparse high-crest content
        # may remain quieter than target rather than compressing the attacks.
        requested = TARGET_LUFS - lufs if lufs is not None and total > rate else 0.0
        max_peak = max(
            v
            for v in (staged["true_peak_dbtp"], staged["sample_peak_dbfs"])
            if v is not None
        )
        gain = min(requested, MAX_BOOST, MAX_TRUE_PEAK - 0.1 - max_peak)
        samples *= 10 ** (gain / 20)
        trace["master"] = dict(
            target_lufs=TARGET_LUFS,
            ceiling_dbtp=MAX_TRUE_PEAK,
            requested_db=requested,
            gain_db=gain,
            peak_limited=gain < min(requested, MAX_BOOST),
        )
        if lufs is not None and all(
            s.segment["audio_type"] == "sound_effect" for s in stems
        ):
            samples = _lift_quiet_effects(samples, rate, trace["master"])
    sf.write(wav, samples, rate, subtype="PCM_24")
    if supervised:
        verify, sr = sf.read(wav, dtype="float32", always_2d=True)
        if sr != rate or verify.shape != samples.shape or not np.isfinite(verify).all():
            raise ValueError("Mix verification failed")
        after = trace["after"] = _meter(verify, rate)
        if after["sample_peak_dbfs"] is None or (
            after["true_peak_dbtp"] is not None
            and after["true_peak_dbtp"] > MAX_TRUE_PEAK
        ):
            raise ValueError("Final mix is silent or exceeds the true-peak ceiling")
        _measure_steps(verify, trace["joins"], "mix_after_step_db", rate)
    path = wav.with_name("mix_trace.json")
    write(path, trace)
    return path
