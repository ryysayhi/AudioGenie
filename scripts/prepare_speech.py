"""Prepare speech workers using local voice references supplied by the operator."""

import argparse
import json
import os
from pathlib import Path
import sys
import wave

if __package__:
    from . import prepare_extras as weights
    from .prepare_sources import prepare_sources
else:
    import prepare_extras as weights
    from prepare_sources import prepare_sources

HERE = Path(__file__).resolve().parent
REVISION = "eec1ae6c79877dbd9379285cf8789c9e0879293d"
FILES = {
    "CosyVoice2": (
        "vendor/CosyVoice/cosyvoice/cli/cosyvoice.py",
        "vendor/CosyVoice/third_party/Matcha-TTS/matcha/models/components/decoder.py",
    ),
    "FireRedTTS": (
        "vendor/FireRedTTS/configs/config_24k.json",
        "vendor/FireRedTTS/fireredtts/fireredtts.py",
        "vendor/FireRedTTS/fireredtts/modules/flow/codebook.npy",
        "vendor/FireRedTTS/fireredtts/modules/tokenizer/assets/multilingual.tiktoken",
    ),
}


def manifest(only):
    if "CosyVoice2" in only:
        for name, spec in json.loads(
            (HERE / "cosyvoice_weights.json").read_text()
        ).items():
            repo, filename = name.split("/", 1)
            url = f"https://huggingface.co/FunAudioLLM/{repo}/resolve/{REVISION}/{filename}"
            yield {"file": name, "url": url, **spec}
    if "FireRedTTS" in only:
        yield from weights.manifest(["FireRedTTS"])


def link_resources(project, source, only):
    links = {"models/speech_reference": "speech_reference"}
    if "CosyVoice2" in only:
        links.update(
            {
                "models/CosyVoice2-0.5B": "tts/cosyvoice/CosyVoice2-0.5B",
                "vendor/CosyVoice": "tts/cosyvoice/src",
            }
        )
    if "FireRedTTS" in only:
        links.update(
            {
                "models/FireRedTTS": "models/FireRedTTS",
                "vendor/FireRedTTS": "vendor/FireRedTTS",
            }
        )
    for name, legacy in links.items():
        dest = project / name
        if dest.is_dir():
            continue
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"Cannot reuse file or broken link at {dest}")
        target = source / name
        if not target.is_dir():
            target = source / legacy
        if not target.is_dir():
            raise FileNotFoundError(source / name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(os.path.relpath(target, dest.parent), target_is_directory=True)
        print(f"Linked {name} -> {target}")


def check_references(project, only):
    from audiogenie.adapters._speech import REFERENCES, load_roles

    refs = project / "models/speech_reference"
    transcripts = json.loads((refs / "transcripts.json").read_text(encoding="utf-8"))
    for key, name in REFERENCES.items():
        text = transcripts.get(key)
        with wave.open(str(refs / name)) as wav:
            if not wav.getnframes() or not isinstance(text, str) or not text.strip():
                raise ValueError(f"Empty speech reference or transcript for {key}")
    if "CosyVoice2" in only:
        roles = load_roles(project)
        print(
            f"CosyVoice2 roles ({len(roles)}): {', '.join(sorted(roles)) or 'language defaults'}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parents[1])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--source", type=Path, help="Link assets from another project root"
    )
    mode.add_argument(
        "--check", action="store_true", help="Verify existing files only (default)"
    )
    mode.add_argument(
        "--download",
        action="store_true",
        help="Download source and weights, never voices",
    )
    parser.add_argument(
        "--hash", action="store_true", help="Also verify existing model digests"
    )
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--only", choices=tuple(FILES), nargs="+", default=("CosyVoice2",)
    )
    models.add_argument(
        "--fireredtts", action="store_true", help="Check both speech workers"
    )
    args = parser.parse_args()
    args.project = args.project.resolve()
    if args.fireredtts:
        args.only = tuple(FILES)
    if args.source:
        link_resources(args.project, args.source.resolve(), args.only)
    if args.download:
        prepare_sources(args.project / "vendor", args.only)
    args.check = not args.download
    sys.path.insert(0, str(HERE.parent))
    for worker in args.only:
        for name in FILES[worker]:
            if not (args.project / name).is_file():
                raise FileNotFoundError(args.project / name)
    rows = list(manifest(args.only))
    if not all(weights.prepare(row, args) for row in rows):
        return 1
    check_references(args.project, args.only)
    print(f"Checked {len(rows)} model files, both reference WAVs and speech sources")
    return 0


if __name__ == "__main__":
    sys.exit(main())
