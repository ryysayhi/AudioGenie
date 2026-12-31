"""Locate a validated, local Qwen3-Omni Instruct checkpoint without importing torch."""

import json
import os
from pathlib import Path
import re
import struct
import sys

DEFAULT_LISTENER = "Qwen3-Omni-30B-A3B-Instruct"
LEGACY_LISTENER = "Qwen2.5-Omni-7B"
PROJECT = Path(__file__).resolve().parents[2]


def _canonical(name):
    return re.sub("[^a-z0-9]", "", name.casefold()).endswith("qwen3omni30ba3binstruct")


def _family(path):
    config = json.loads((path / "config.json").read_text())
    text = config["thinker_config"]["text_config"]
    shape = (config["model_type"], text["hidden_size"], text["num_hidden_layers"])
    if shape == ("qwen2_5_omni", 3584, 28):
        return LEGACY_LISTENER
    if shape != ("qwen3_omni_moe", 2048, 48) or text.get("num_experts") != 128:
        raise ValueError(f"Expected {DEFAULT_LISTENER}, got {shape}")
    # Thinking and Instruct share the text tower. The official Instruct config
    # enables the talker even when only the Thinker will be loaded for review.
    name = path.parent.parent.name if path.parent.name == "snapshots" else path.name
    instruct = config.get("enable_audio_output") is True and bool(
        config.get("talker_config")
    )
    if (
        "thinking" in name.casefold()
        or "captioner" in name.casefold()
        or config.get("enable_audio_output") is False
        or not (
            instruct
            or _canonical(name)
            or _canonical(str(config.get("_name_or_path", "")))
        )
    ):
        raise ValueError("Cannot verify Instruct variant")
    return DEFAULT_LISTENER


def listener_min_mib(path=None):
    """Heuristic admission budget. This is not a measured peak."""
    if path is not None and _family(Path(path)) == LEGACY_LISTENER:
        return 17 * 1024
    return 68 * 1024


def processor_files(path):
    # Official Qwen3-Omni uses a BPE vocabulary plus merges instead of tokenizer.json.
    if (path / "tokenizer.json").is_file():
        yield "tokenizer.json"
    else:
        yield from ("tokenizer_config.json", "vocab.json", "merges.txt")
    yield (
        "preprocessor_config.json"
        if (path / "preprocessor_config.json").is_file()
        else "processor_config.json"
    )


def _candidates(shm, shared):
    for base in (
        shm,
        shm / "model",
        shm / "models",
        shm / "checkpoint" / "model",
        shm / "huggingface" / "hub",
        shared,
    ):
        if not base.is_dir():
            continue
        try:
            folders = sorted(
                base.iterdir(),
                key=lambda d: (not _canonical(d.name), d.name.casefold()),
            )
        except PermissionError:
            continue
        for path in folders:
            if not path.is_dir():
                continue
            if (path / "snapshots").is_dir():
                yield from sorted((path / "snapshots").glob("*"))
            elif (path / "config.json").is_file():
                yield path


def select_listener(shm=Path("/dev/shm"), shared=PROJECT / "models", *, check_index):
    explicit = os.environ.get("LISTENER_MODEL_DIR")
    candidates = [Path(explicit).absolute()] if explicit else _candidates(shm, shared)
    for path in candidates:
        try:
            family = _family(path)
            if not explicit and family != DEFAULT_LISTENER:
                continue
            for filename in processor_files(path):
                if not (path / filename).stat().st_size:
                    raise ValueError(f"Empty {filename}")
            check_index(path)
            return path
        except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
            if explicit or _canonical(path.name):
                print(f"Skipping {path} ({exc})", file=sys.stderr)
    raise RuntimeError(
        f"Missing validated {DEFAULT_LISTENER}. Set LISTENER_MODEL_DIR explicitly to its directory or a legacy {LEGACY_LISTENER}."
    )


if __name__ == "__main__":
    from scripts.check_assets import check_index

    try:
        print(select_listener(check_index=check_index))
    except RuntimeError as exc:
        sys.exit(str(exc))
