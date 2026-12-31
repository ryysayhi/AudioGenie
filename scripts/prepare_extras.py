"""Fetch pinned inference weights. Never use the network during inference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
EXTRAS = ("AudioSep", "AudioSR", "Auffusion", "FireRedTTS")


def manifest(only):
    prefixes = tuple(f"{name}/" for name in only if name in EXTRAS)
    # AudioSR loads CLAP's tokenizer and config from the shared RoBERTa directory.
    if "AudioSR" in only:
        prefixes += ("AudioSep/roberta-base/",)
    # Both workers initialize RoBERTa from config. AudioSep loads the text
    # branch and separation net from its single audiosep_base checkpoint.
    unused = {
        "AudioSep/roberta-base/model.safetensors",
        "AudioSep/checkpoint/music_speech_audioset_epoch_15_esc_89.98.pt",
    }
    return [
        row
        for row in json.loads((HERE / "extra_weights.json").read_text())
        if row["file"].startswith(prefixes) and row["file"] not in unused
    ]


def checksum(spec):
    if spec.get("git_blob"):
        return hashlib.sha1(f"blob {spec['size']}\0".encode()), spec["git_blob"]
    return hashlib.sha256(), spec.get("sha256")


def verify(path, spec, check_hash):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    digest, expected = checksum(spec)
    if check_hash and expected:
        with path.open("rb") as src:
            for block in iter(lambda: src.read(4 << 20), b""):
                digest.update(block)
        return digest.hexdigest() == expected
    return True


def prepare(spec, args):
    target = args.project / "models" / spec["file"]
    if verify(target, spec, args.hash):
        return True
    if args.check:
        print("missing or damaged", target, flush=True)
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    print(f"fetch {target} ({spec['size']} bytes)", flush=True)
    for retry in range(3):
        if part.exists() and part.stat().st_size >= spec["size"]:
            if verify(part, spec, True):
                part.replace(target)
                return True
            part.unlink()
        offset = part.stat().st_size if part.exists() else 0
        cmd = [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "30",
            "--speed-limit",
            "1000",
            "--speed-time",
            "90",
            "-C",
            str(offset),
            spec["url"] + ("?download=true" if retry else ""),
        ]
        digest, expected = checksum(spec)
        if offset:
            with part.open("rb") as src:
                for chunk in iter(lambda: src.read(4 << 20), b""):
                    digest.update(chunk)
        with (
            part.open("ab") as dst,
            subprocess.Popen(cmd, stdout=subprocess.PIPE) as process,
        ):
            for chunk in iter(lambda: process.stdout.read(4 << 20), b""):
                dst.write(chunk)
                digest.update(chunk)
            success = process.wait() == 0
        correct = not expected or digest.hexdigest() == expected
        if success and correct and verify(part, spec, False):
            part.replace(target)
            print("verified", spec["file"], flush=True)
            return True
    print("failed", spec["file"], flush=True)
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parents[1])
    parser.add_argument("--only", nargs="+", choices=EXTRAS, default=EXTRAS)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--hash", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(args.jobs) as pool:
        ok = list(
            pool.map(
                lambda spec: prepare(spec, args),
                sorted(manifest(args.only), key=lambda s: -s["size"]),
            )
        )
    print(f"ready {sum(ok)}/{len(ok)}")
    raise SystemExit(int(not all(ok)))
