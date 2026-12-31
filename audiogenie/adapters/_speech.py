"""Shared speaker lookup and WAV output for the dedicated speech workers."""

import hashlib
import json
import random
import re
import wave
from pathlib import Path
from threading import Lock

REFERENCES = {"zh": "00005226-00000119.wav", "en": "common_voice_en_35042682.wav"}
ROLE_FILE = Path("models/speech_roles/speakers.json")


def load_roles(project: Path, filename=ROLE_FILE):
    """Read an optional local role library. All WAV paths are project-relative or absolute."""
    if filename is None:
        return {}
    config = project / filename
    if filename == ROLE_FILE and not config.exists():
        return {}
    data = json.loads(config.read_text(encoding="utf-8"))
    entries = data.get("speakers") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        raise ValueError(f"Expected a speakers object in {config}")
    for name, entry in entries.items():
        if not name.strip() or not isinstance(entry, dict):
            raise ValueError(f"Invalid role in {config}")
        path = entry.get("prompt_wav")
        text = entry.get("prompt_transcript")
        if (
            not isinstance(path, str)
            or not path.strip()
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError(f"Role {name!r} needs a reference WAV and transcript")
        if entry.get("language") not in (None, "zh", "en"):
            raise ValueError(f"Invalid role language for {name!r}")
        wav = project / path
        with wave.open(str(wav)) as audio:
            if (
                audio.getframerate() < 16000
                or not 0 < audio.getnframes() <= 30 * audio.getframerate()
            ):
                raise ValueError(f"Invalid reference for {name!r}: {wav}")
        if (
            "sha256" in entry
            and hashlib.sha256(wav.read_bytes()).hexdigest() != entry["sha256"]
        ):
            raise ValueError(f"Reference hash mismatch for {name!r}: {wav}")
    return entries


def language(request):
    lang = (request.get("language") or "").lower().replace("_", "-").split("-")[0]
    if lang in REFERENCES:
        return lang
    return "zh" if re.search(r"[\u4e00-\u9fff]", request["text"]) else "en"


def seed_model(seed):
    import numpy as np
    import torch

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def save_mono(output, samples, sample_rate):
    import numpy as np
    import soundfile as sf

    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise RuntimeError("Invalid speech waveform")
    peak = float(np.abs(samples).max())
    if peak <= 1 / 32768:
        raise RuntimeError("Silent speech waveform")
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        output, samples / max(1.0, peak), sample_rate, format="WAV", subtype="PCM_16"
    )


class SpeechAdapter:
    """Speaker references come from operator configuration, never paths from the LLM."""

    def __init__(self, project: Path, speakers: dict):
        self.project = Path(project).resolve()
        refs = self.project / "models/speech_reference"
        transcripts = json.loads(
            (refs / "transcripts.json").read_text(encoding="utf-8")
        )
        self.defaults = {
            lang: {"prompt_wav": refs / name, "prompt_transcript": transcripts[lang]}
            for lang, name in REFERENCES.items()
        }
        self.speakers = speakers
        self.lock = Lock()

    def _reference(self, request):
        voice = self.speakers.get(request.get("speaker"))
        if voice is None or (
            voice.get("language") and voice["language"] != language(request)
        ):
            voice = self.defaults[language(request)]
        wav = self.project / voice["prompt_wav"]
        if not wav.is_file():
            raise FileNotFoundError(wav)
        return wav, voice.get("prompt_transcript", "")
