"""Local model registry. Discovery is opt-in for non-default tools."""

from dataclasses import dataclass
import os


def music_checkpoint(worker):
    """Use the same checkpoint for staging, preflight and resident inference."""
    choices = {
        "MusicGen": ("musicgen-large", "musicgen-small"),
        "InspireMusic": ("InspireMusic-1.5B", "InspireMusic-Base"),
    }[worker]
    variable = f"AG_{worker.upper()}_MODEL"
    name = os.environ.get(variable, choices[0])
    if name not in choices:
        raise ValueError(f"{variable} must be one of {', '.join(choices)}")
    return name


@dataclass(frozen=True)
class Tool:
    kind: str
    port: int
    adapter: str
    description: str


TOOLS = {
    "MMAudio": Tool(
        "sound_effect",
        8311,
        "mmaudio.MMAudioAdapter",
        "Synchronized video Foley or text to effects. English prompt.",
    ),
    "Auffusion": Tool(
        "sound_effect",
        8312,
        "extras.AuffusionAdapter",
        "Text to environmental sounds. English prompt, ten second windows.",
    ),
    "CosyVoice2": Tool(
        "speech",
        8313,
        "cosyvoice.CosyVoiceAdapter",
        "Verbatim text and natural-language delivery instruction, speaker and language.",
    ),
    "FireRedTTS": Tool(
        "speech",
        8314,
        "fireredtts.FireRedTTSAdapter",
        "Chinese/English reference-voice synthesis, no instruction control.",
    ),
    "InspireMusic": Tool(
        "music",
        8315,
        "music.InspireMusicAdapter",
        "Describe instruments, tempo, form and mood for an instrumental bed of up to 30s.",
    ),
    "MusicGen": Tool(
        "music",
        8316,
        "music.MusicGenAdapter",
        "Instrumental textures up to 30s. English prompt with style and instrumentation.",
    ),
    "DiffRhythm": Tool(
        "song",
        8317,
        "music.DiffRhythmAdapter",
        "Song style prompt and timestamped LRC lyrics relative to event start, up to 95s.",
    ),
    "AudioSR": Tool(
        "refine",
        8318,
        "extras.AudioSRAdapter",
        "Restore high frequencies in band-limited audio.",
    ),
    "AudioSep": Tool(
        "refine",
        8319,
        "extras.AudioSepAdapter",
        "Extract a described sound from a noisy mixture.",
    ),
    "listener": Tool("listen", 8320, "listener.Listener", "Direct Omni audio review (Thinker)."),
}


# Include the listener for supervision, never as a generation candidate.
DEFAULT_TOOLS = (
    "MMAudio",
    "CosyVoice2",
    "MusicGen",
    "DiffRhythm",
    "AudioSR",
    "AudioSep",
)
DEFAULT_SERVICES = (*DEFAULT_TOOLS, "listener")
