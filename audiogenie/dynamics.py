"""Check the timing of isolated effects and nominate bounded gain repairs."""

import re
from pathlib import Path

from .review import MIN_SCORE


# Use the current slot's fixed goal. The full event can describe a pass-by
# even though the uncovered prefix ends just before the nearest point.
_RISE = re.compile(
    r"\b(?:crescendo\w*|louder|approach(?:es|ing)?|fad(?:e[ds]?|ing) in|"
    r"(?:increas\w*|ris\w*) (?:in )?(?:volume|loudness))\b|渐强|越来越响|由远及近",
    re.I,
)
_FALL = re.compile(
    r"\b(?:decrescendo\w*|diminuendo\w*|quieter|reced\w*|(?:mov\w*|driv\w*) away|"
    r"fad(?:e[ds]?|ing) (?:out|away)|"
    r"(?:decreas\w*|fall\w*) (?:in )?(?:volume|loudness))\b|渐弱|越来越轻|由近及远",
    re.I,
)
_COMPLEX = re.compile(
    r"\b(?:pass(?:es|ing)? by|rush(?:es|ing)? past|then|followed by|at the end|"
    r"(?:no|without|never|not) (?:a )?(?:crescendo|decrescendo|approach\w*|fad\w*))\b"
    r"|随后|然后|先.+再|结尾|不渐[强弱]",
    re.I,
)
_STATIC = re.compile(
    r"\b(?:(?:steady|constant|unchanging|static|flat|uniform) (?:in )?(?:volume|loudness|level|intensity)|"
    r"(?:volume|loudness|level|intensity) (?:\w+ ){0,2}(?:steady|constant|unchanging|static|flat|uniform)|"
    r"(?:no|lacks?) (?:\w+ ){0,2}(?:crescendo|decrescendo|motion|change|variation|build-up))\b"
    r"|(?:音量|响度|强度).{0,4}(?:恒定|平稳|不变|缺乏变化)",
    re.I,
)


def _read(source):
    import numpy as np
    import soundfile as sf

    samples, rate = sf.read(source, dtype="float32", always_2d=True)
    if not rate <= len(samples) <= 8 * rate or not np.isfinite(samples).all():
        raise ValueError("Expected a finite 1–8 second effect")
    return samples, rate


def _level(samples):
    import numpy as np

    return float(10 * np.log10(max(1e-12, np.mean(samples**2, dtype=np.float64))))


def motion_direction(event, node, origin):
    """Check steady takes against an explicit rise or fall in the local brief."""
    if (
        event.audio_type != "sound_effect"
        or not 1 <= event.duration <= 8
        or node["type"] != "generation"
        or node["model"] != "MMAudio"
        or node["args"].get("video")
    ):
        return None
    if (
        origin
        and event.start_time > origin.start_time
        and event.end_time < origin.end_time
    ):
        return None  # A gap between two existing sounds needs both boundary levels.
    report = node["evaluation"]
    scores = report["scores"]
    goal = event.description
    rise, fall = bool(_RISE.search(goal)), bool(_FALL.search(goal))
    if rise == fall or _COMPLEX.search(goal):
        return None
    if report["action"] == "accept" and not report["issues"]:
        # Approaching alone can describe a pitch change. Override a positive
        # verdict only for an explicit sustained volume change.
        if not re.search(
            r"\b(?:crescendo\w*|decrescendo\w*|louder|quieter|(?:increas\w*|decreas\w*|ris\w*|fall\w*) "
            r"(?:in )?(?:volume|loudness))\b|渐强|渐弱|越来越响|越来越轻",
            goal,
            re.I,
        ):
            return None
    elif (
        report["action"] != "retry"
        or set(report["issues"]) != {"alignment", "reviewer_retry"}
        or min(scores["quality"], scores["aesthetics"]) < MIN_SCORE
        or not 0 < scores["alignment"] < MIN_SCORE
        or not _STATIC.search(f"{report.get('observations')} {report.get('feedback')}")
    ):
        return None

    import numpy as np

    samples, rate = _read(node["wav"])
    levels = [_level(part) for part in np.array_split(samples, 10)]
    # Do not turn a transient, a pause, or an existing pass-by into a ramp.
    if min(levels) < -55 or max(levels) - min(levels) > 8:
        return None
    n = min(len(samples) // 4, rate // 2)
    change = _level(samples[-n:]) - _level(samples[:n])
    if abs(change) > 3:
        return None
    direction = "rise" if rise else "fall"
    node["timing_check"] = dict(direction=direction, edge_change_db=change)
    return direction


def pass_anchor(event):
    """Translate a single explicit closest approach from scene to clip time."""
    if event.audio_type != "sound_effect" or not 3 <= event.duration <= 8:
        return None
    cue = event.description
    if not re.search(r"\bapproach\w*\b.*\bpass\w*\b", cue, re.I):
        return None
    if not re.search(r"\b(?:fades?|recedes?|quieter)\b", cue, re.I):
        return None
    stamps = re.findall(r"(?<![\d:])(\d{1,2}):([0-5]\d(?:\.\d+)?)(?![\d:])", cue)
    if len(stamps) != 1:
        return None
    minutes, seconds = stamps[0]
    apex = int(minutes) * 60 + float(seconds) - event.start_time
    return apex if 1 <= apex <= event.duration - 1 else None


def timing_issue(event, node, apex):
    """Flag clear envelope contradictions even when a listener missed them."""
    if (
        event.audio_type != "sound_effect"
        or node["model"] != "MMAudio"
        or node["args"].get("video")
    ):
        return None
    report = node["evaluation"]
    # A high-scoring retry can still enter the mix after a second review.
    # Check its joins before it becomes eligible for that review.
    retry = apex is None and report["issues"] == ["reviewer_retry"]
    if (
        report["issues"]
        and not retry
        and not (
            apex is not None
            and 0 < report["scores"]["alignment"]
            and set(report["issues"]) <= {"alignment", "reviewer_retry"}
        )
    ):
        return None
    if apex is not None:
        x, rate = _read(node["wav"])
        center = round(apex * rate)
        window = rate // 2
        if center + window >= len(x):
            return None
        delta = _level(x[-window:]) - _level(x[center - window : center + window])
        if delta > 4 and _level(x[-window:]) - _level(x[:window]) > 4:
            node["timing_check"] = dict(apex=apex, tail_over_apex_db=delta)
            return "missing_pass_decay"
    # Two text windows meet at 7.95–8s. Compare groups of short frames so
    # isolated ticks, a fade at the end or a naturally moving source don't trigger.
    cue = event.description
    if (
        node["action"] != "generate"
        or not 10 <= event.duration <= 16
        or event.volume_db > -12
    ):
        return None
    steady = (
        not retry
        and re.search(
            r"\b(?:subtle|soft|steady|constant|continuous|quiet|gentle)\b", cue, re.I
        )
        and not (_RISE.search(cue) or _FALL.search(cue) or _COMPLEX.search(cue))
    )
    # A final fade does not justify a mid-clip dropout. Use only the fixed
    # acoustic goal, since a retry prompt can invent a steady texture.
    prompt = event.refined_inputs.get("MMAudio", {}).get("prompt") or cue
    prompt = re.sub(
        r"\bfad(?:e[sd]?|ing) out at the end\b|结尾淡出", "", prompt, flags=re.I
    )
    continuous = re.search(
        r"\b(?:continuous|uninterrupted|constant)\b|持续不断|不间断", prompt, re.I
    ) and not (_RISE.search(prompt) or _COMPLEX.search(prompt))
    if not (steady or continuous):
        return None
    import numpy as np
    import soundfile as sf

    x, rate = sf.read(node["wav"], dtype="float32", always_2d=True)
    if len(x) < 10 * rate:
        return None
    levels = np.array(
        [_level(part) for part in np.array_split(x[6 * rate : 10 * rate], 8)]
    )
    delta = float(np.median(levels[4:]) - np.median(levels[:4]))
    # A full second near silence directly before a sustained, much louder
    # second window. An isolated transient or a brief pause isn't enough.
    restart = (
        continuous
        and delta > 24
        and np.any((levels[:3] < -55) & (levels[1:4] < -55))
        and min(levels[4:]) > -35
    )
    sustained_step = (
        steady
        and delta > 9
        and min(levels[:4]) > -55
        and min(levels[5:]) > np.median(levels[:4]) + 6
    )
    if restart or sustained_step:
        node["timing_check"] = dict(join_seconds=8, level_step_db=delta)
        return "texture_level_jump"
    return None


def shape_motion(source, target, direction, *, apex=None):
    """Apply a common dB ramp without boosting the loud end or moving any samples."""
    import numpy as np
    import soundfile as sf

    if (
        direction not in ("rise", "fall", "pass")
        or Path(source).resolve() == Path(target).resolve()
    ):
        raise ValueError("Expected a direction and a separate output file")
    samples, rate = _read(source)
    if direction == "pass":
        if apex is None or not 0 < apex < len(samples) / rate:
            raise ValueError("Missing closest approach inside clip")
        start, end = -9.0, -18.0
        gain = np.interp(
            np.arange(len(samples)),
            [0, round(apex * rate), len(samples) - 1],
            [start, 0, end],
        )
    else:
        start, end = (-18.0, 0.0) if direction == "rise" else (0.0, -18.0)
        gain = np.linspace(start, end, len(samples), dtype=np.float32)
    shaped = samples * np.power(10.0, gain / 20)[:, None]
    n = min(len(samples) // 4, rate // 2)
    sf.write(target, shaped, rate, format="WAV", subtype="FLOAT")
    return dict(
        direction=direction,
        **({"apex": apex} if direction == "pass" else {}),
        start_gain_db=start,
        end_gain_db=end,
        window_seconds=n / rate,
        before_delta_db=_level(samples[-n:]) - _level(samples[:n]),
        after_delta_db=_level(shaped[-n:]) - _level(shaped[:n]),
    )
