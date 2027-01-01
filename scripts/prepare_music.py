"""Prepare the selected music workers. Use --check for offline verification only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import prepare_extras as weights
    from .prepare_sources import prepare_sources
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import prepare_extras as weights
    from prepare_sources import prepare_sources

from audiogenie.model_library import music_checkpoint

HERE = Path(__file__).resolve().parent
PREFIXES = {
    "MusicGen": (),
    "InspireMusic": (),
    "DiffRhythm": (
        "DiffRhythm-1_2/",
        "DiffRhythm-vae/",
        "MuQ-MuLan-large/",
        "MuQ-large-msd-iter/",
        "xlm-roberta-base/",
    ),
}
FILES = {
    "InspireMusic": (
        "vendor/CosyVoice/third_party/Matcha-TTS/matcha/models/components/decoder.py",
        "vendor/FunMusic/inspiremusic/llm/llm.py",
    ),
    "DiffRhythm": (
        "vendor/DiffRhythm/infer/infer_utils.py",
        "vendor/DiffRhythm/dataset/dataset.py",
        "vendor/DiffRhythm/infer/example/vocal.npy",
        "vendor/DiffRhythm/g2p/sources/g2p_chinese_model/poly_bert_model.onnx",
    ),
}


def codec_files():
    root = f"models/{music_checkpoint('InspireMusic')}/music_tokenizer_portable"
    return (f"{root}/model.pt", f"{root}/config.json")


def manifest(only):
    prefixes = tuple(p for name in only for p in PREFIXES.get(name, ()))
    for worker in ("MusicGen", "InspireMusic"):
        if worker in only:
            prefixes += (music_checkpoint(worker) + "/",)
    # The text-to-music adapter does not use the continuation encoder.
    return [
        row
        for row in json.loads((HERE / "music_weights.json").read_text())
        if row["file"].startswith(prefixes)
        and "/wavtokenizer/" not in row["file"]
    ]


def prepare_codec(root):
    # The vendor VQVAE loader calls torch.load without map_location.
    # Preserve the original and make a device-independent copy once.
    source = root / "music_tokenizer"
    dest = root / "music_tokenizer_portable"
    dest.mkdir(exist_ok=True)
    if not (dest / "config.json").exists():
        (dest / "config.json").symlink_to("../music_tokenizer/config.json")
    if not (dest / "model.pt").exists():
        import torch

        state = torch.load(source / "model.pt", map_location="cpu", weights_only=True)
        torch.save(state, dest / "model.partial")
        (dest / "model.partial").replace(dest / "model.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parents[1])
    parser.add_argument(
        "--only", choices=tuple(PREFIXES), nargs="+", default=tuple(PREFIXES)
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--hash", action="store_true", help="Recheck SHA256 of existing weights"
    )
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    args.project = project
    if args.check and args.install:
        parser.error("--check cannot be combined with --install")
    if not args.check:
        prepare_sources(project / "vendor", args.only)
        if args.install:
            # MusicGen uses its base Transformers and only needs SentencePiece.
            installs = {}
            if "MusicGen" in args.only:
                installs["music-ext"] = ["sentencepiece==0.2.3"]
            if set(args.only) - {"MusicGen"}:
                installs["music-compat"] = ["-r", str(HERE / "music-requirements.txt")]
            for target, packages in installs.items():
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "--no-deps",
                        "--no-compile",
                        "--target",
                        str(project / "deps" / target),
                        *packages,
                    ],
                    check=True,
                )
    rows = manifest(args.only)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda row: weights.prepare(row, args), rows))
    print(f"Music weights ready {sum(results)}/{len(results)}")
    if not all(results):
        return 1
    if "InspireMusic" in args.only and not args.check:
        prepare_codec(project / "models" / music_checkpoint("InspireMusic"))
    files = [f for worker in args.only for f in FILES.get(worker, ())]
    if "InspireMusic" in args.only:
        files.extend(codec_files())
    missing = [
        f
        for f in files
        if not (project / f).is_file() or not (project / f).stat().st_size
    ]
    for path in missing:
        print("Missing", project / path)
    return int(bool(missing))


if __name__ == "__main__":
    sys.exit(main())
