"""One stable event ID from planning through listening and mixing."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

TYPES = ("sound_effect", "speech", "music", "song")
ALIASES = {"sfx": "sound_effect", "sound_effects": "sound_effect", "tts": "speech"}


def number(value, low=-math.inf, high=math.inf):
    if (
        isinstance(value, bool)
        or not math.isfinite(v := float(value))
        or not low <= v <= high
    ):
        raise ValueError(f"Expected number in [{low}, {high}], got {value!r}")
    return v


@dataclass(frozen=True)
class Event:
    id: str
    audio_type: str
    start_time: float
    end_time: float
    description: str
    object: str = ""
    volume_db: float = -6
    text: str = ""
    instruction: str = ""
    speaker: str = ""
    language: str = ""
    lyrics: str = ""
    model_candidates: list[str] = field(default_factory=list)
    refined_inputs: dict = field(default_factory=dict)

    @property
    def duration(self):
        return self.end_time - self.start_time

    @classmethod
    def parse(cls, raw, index, duration=None):
        if not isinstance(raw, dict):
            raise ValueError("Expected an event object")
        kind = str(raw.get("audio_type", "")).lower().strip().replace(" ", "_")
        kind = ALIASES.get(kind, kind)
        key = str(raw.get("id", raw.get("event_id", f"e{index:04d}")))
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", key) or kind not in TYPES:
            raise ValueError(f"Invalid event ID or type: {key!r} {kind!r}")
        start = number(raw["start_time"], 0)
        end = number(raw["end_time"], 0)
        if duration is not None:
            end = min(end, duration)
        desc = raw.get("description")
        if end <= start or not isinstance(desc, str) or not desc.strip():
            raise ValueError(f"Missing description or empty time span for {key}")
        args = raw.get("refined_inputs") or {}
        models = raw.get("model_candidates") or []
        if (
            not isinstance(args, dict)
            or not isinstance(models, list)
            or not all(isinstance(n, str) for n in models)
        ):
            raise ValueError(f"Invalid tool data for {key}")

        # Older project JSONL stored the actual line and acting direction under
        # refined_inputs.CosyVoice2. Promote these before any model can patch them.
        speech = args.get("CosyVoice2", args) if kind == "speech" else {}
        if not isinstance(speech, dict):
            raise ValueError(f"Invalid speech inputs for {key}")

        def string(name, fallback="", aliases=()):
            value = raw.get(name) or fallback or ""
            if not value and name in ("text", "instruction"):
                value = next((speech[k] for k in (name, *aliases) if speech.get(k)), "")
            if not isinstance(value, str):
                raise ValueError(f"{key}.{name} must be text")
            return value.strip()

        return cls(
            key,
            kind,
            start,
            end,
            desc.strip(),
            string("object", raw.get("Object")),
            number(raw.get("volume_db", raw.get("volume", -6)), -96, 24),
            string(
                "text",
                raw.get("target_text") or raw.get("utterance"),
                ("target_text", "utterance"),
            ),
            string(
                "instruction",
                raw.get("voice_style") or raw.get("style"),
                ("voice_style", "style"),
            ),
            string("speaker", raw.get("speaker_id")),
            string("language"),
            string("lyrics"),
            models,
            args,
        )


@dataclass
class Plan:
    events: list[Event]
    visual_caption: str = ""

    @classmethod
    def parse(cls, raw, duration=None):
        if isinstance(raw, list):
            raw = {"events": raw}
        rows = raw.get("events", raw.get("audio_seg"))
        if not isinstance(rows, list) or not rows:
            raise ValueError("An initial plan must contain events")
        events = [Event.parse(row, i, duration) for i, row in enumerate(rows)]
        if len({e.id for e in events}) != len(events):
            raise ValueError("Duplicate event IDs")
        return cls(events, str(raw.get("visual_caption") or ""))

    @classmethod
    def read(cls, path: Path, duration=None):
        data = path.read_text(encoding="utf-8-sig")
        if path.suffix.lower() == ".jsonl":
            raw = [json.loads(row) for row in data.splitlines() if row.strip()]
        else:
            raw = json.loads(data)
        return cls.parse(raw, duration)


def write(path, data):
    """Replace only on success, including for a genuinely empty pending JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def encode(obj):
        return (
            json.dumps(
                obj,
                ensure_ascii=False,
                allow_nan=False,
                indent=None if path.suffix == ".jsonl" else 2,
            )
            + "\n"
        )

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        try:
            if path.suffix == ".jsonl":
                f.writelines(encode(row) for row in data)
            else:
                f.write(encode(data))
            f.flush()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def write_events(path, events):
    write(path, (asdict(event) for event in events))
