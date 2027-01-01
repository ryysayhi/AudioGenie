"""Check local weights, shard indexes and vendor sources, without importing torch."""

import argparse
import os
import json
from pathlib import Path
import struct
import sys

if __package__:
    from . import prepare_extras, prepare_mmaudio, prepare_music, prepare_speech
    from .listener_models import DEFAULT_LISTENER, processor_files, select_listener
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import prepare_extras
    import prepare_mmaudio
    import prepare_music
    import prepare_speech
    from listener_models import DEFAULT_LISTENER, processor_files, select_listener

from audiogenie.adapters._speech import REFERENCES
from audiogenie.model_library import DEFAULT_SERVICES, TOOLS

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def check_index(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    actual = {}
    for name in set(index.values()):
        shard = root / name
        with shard.open("rb") as fp:
            size = struct.unpack("<Q", fp.read(8))[0]
            if not 0 < size < 100_000_000:
                raise ValueError(f"Invalid header for {shard}")
            headers = json.loads(fp.read(size))
        headers.pop("__metadata__", None)
        if not headers or actual.keys() & headers.keys():
            raise ValueError(f"Empty or duplicate tensor names in {shard}")
        if shard.stat().st_size != size + 8 + max(
            v["data_offsets"][1] for v in headers.values()
        ):
            raise ValueError(f"Truncated shard {shard}")
        actual.update(dict.fromkeys(headers, name))
    if actual != index or not actual:
        raise ValueError(f"Inconsistent tensor index for {root}")


def qwen_paths(project):
    for env, name in (("LISTENER_MODEL_DIR", DEFAULT_LISTENER),):
        yield Path(os.getenv(env) or project / "models" / name)


def expected(project, *, default_only=False, paths=None, only=None):
    workers = set(only or (DEFAULT_SERVICES if default_only else TOOLS))
    models = project / "models"
    if "listener" in workers:
        for weights in paths or qwen_paths(project):
            for file in (
                *processor_files(weights),
                "config.json",
                "model.safetensors.index.json",
            ):
                yield weights / file, None
    if workers.intersection(prepare_speech.FILES):
        for name in ("transcripts.json", *REFERENCES.values()):
            yield models / "speech_reference" / name, None
        for row in prepare_speech.manifest(workers - {"FireRedTTS"}):
            yield models / row["file"], row["size"]
    if "FireRedTTS" in workers:
        # FireRedTTS needs a different Transformers pin from CosyVoice2.
        yield project / "deps/fireredtts", None
    if "MMAudio" in workers:
        root = models / "MMAudio"
        for repo, path, size, _ in prepare_mmaudio.FILES:
            base = root
            if repo != prepare_mmaudio.MMAUDIO:
                cache = prepare_mmaudio.cache_dir(root, repo)
                base = cache / "snapshots" / prepare_mmaudio.REVISIONS[repo]
            yield base / path, size
        for repo in (prepare_mmaudio.CLIP, prepare_mmaudio.VOCODER):
            yield prepare_mmaudio.cache_dir(root, repo) / "refs/main", None
    if "InspireMusic" in workers:
        for file in prepare_music.codec_files():
            yield project / file, None
    for row in prepare_extras.manifest(workers) + prepare_music.manifest(workers):
        yield models / row["file"], row["size"]
    sources = {
        "MMAudio": (
            "vendor/MMAudio/mmaudio/eval_utils.py",
            "vendor/MMAudio/mmaudio/ext/synchformer/divided_224_16x4.yaml",
        ),
        "AudioSR": ("vendor/versatile_audio_super_resolution/audiosr/pipeline.py",),
        "AudioSep": ("vendor/AudioSep/models/resunet.py",),
        "Auffusion": ("vendor/Auffusion/auffusion_pipeline.py",),
        **prepare_music.FILES,
        **prepare_speech.FILES,
    }
    for worker in sorted(workers):
        for name in sources.get(worker, ()):
            yield project / name, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--only", choices=tuple(TOOLS), nargs="+")
    models.add_argument(
        "--default-only",
        action="store_true",
        help="Check the six default tools and the local Omni listener only",
    )
    args = parser.parse_args()
    errors = []
    workers = set(args.only or (DEFAULT_SERVICES if args.default_only else TOOLS))
    paths = []
    if "listener" in workers:
        try:
            paths.append(
                select_listener(shared=args.project / "models", check_index=check_index)
            )
            print(paths[0], "listener config, tensor index and shard sizes OK")
        except RuntimeError as exc:
            errors.append(str(exc))
    for path, size in expected(args.project, only=workers, paths=paths):
        if (
            not path.exists()
            or (path.is_dir() and not any(path.iterdir()))
            or (
                path.is_file()
                and (not path.stat().st_size or size and path.stat().st_size != size)
            )
        ):
            errors.append(str(path))
    if errors:
        print("Missing or incomplete assets", *errors, sep="\n", file=sys.stderr)
        return 1
    print("Asset layout and listed file sizes OK. Use --load-only to check a worker.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
