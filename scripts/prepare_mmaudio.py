"""Fetch pinned MMAudio inference weights once, including its two HF dependencies."""

import argparse
import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MMAUDIO = "hkchengrex/MMAudio"
CLIP = "apple/DFN5B-CLIP-ViT-H-14-378"
VOCODER = "nvidia/bigvgan_v2_44khz_128band_512x"
REVISIONS = {
    MMAUDIO: "eb13a1a98fdbec91753775c57b074ccdfc60587c",
    CLIP: "01b771ed0d1395ca5ffdd279897d665ebe00dfd2",
    VOCODER: "95a9d1dcb12906c03edd938d77b9333d6ded7dfb",
}
FILES = [
    (
        MMAUDIO,
        "weights/mmaudio_large_44k_v2.pth",
        4122474715,
        "a6bf693424fbd4ce0244fff8c412347714d5ac586e28dbeffadfa0f2b647af74",
    ),
    (
        CLIP,
        "open_clip_pytorch_model.bin",
        3947081637,
        "c07a17b547d461c60a3cce5062b26bf8545b13de602c4c59d8490361eb716033",
    ),
    (
        MMAUDIO,
        "ext_weights/v1-44.pth",
        1221942998,
        "ab6cc15dc31947675f75c950c41f4dcfd0d6d1817555ac871f809ec388e4651a",
    ),
    (
        MMAUDIO,
        "ext_weights/synchformer_state_dict.pth",
        950058171,
        "8aff082f2df5c3bc52759db0c865c7ee772ae6400b860d1b7e90413f2defb67c",
    ),
    (
        VOCODER,
        "bigvgan_generator.pt",
        489041291,
        "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357",
    ),
    (
        CLIP,
        "open_clip_config.json",
        735,
        "e043bd1129b97d3afc77eef2e8bfda940af588dabf2cbaacc21e956345402f67",
    ),
    (
        VOCODER,
        "config.json",
        1403,
        "65b7f487bfaf15256056a75f6667ef5f640214c981922a111927873705ea4ddb",
    ),
]


def cache_dir(root, repo):
    # Upstream MMAudio uses Apple's historical "-384" alias even in offline mode.
    alias = repo.replace("-378", "-384")
    return root / "hub" / ("models--" + alias.replace("/", "--"))


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(8 << 20), b""):
            digest.update(block)
    return digest


def verify(path, size, sha):
    return (
        path.is_file()
        and path.stat().st_size == size
        and digest_file(path).hexdigest() == sha
    )


def prepare(root, item, check):
    repo, filename, size, sha = item
    revision = REVISIONS[repo]
    dest = root if repo == MMAUDIO else cache_dir(root, repo) / "snapshots" / revision
    target = dest / filename
    if not verify(target, size, sha):
        if check:
            raise RuntimeError(f"Missing or corrupt model: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + ".part")
        digest = digest_file(temp) if temp.exists() else hashlib.sha256()
        print(f"Downloading {filename}", flush=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        # Buffer writes and hash as we go to avoid rereading GBs from shared storage.
        for attempt in range(5):
            offset = temp.stat().st_size if temp.exists() else 0
            if offset >= size:
                break
            cmd = [
                "curl",
                "--fail",
                "-LsS",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "1024",
                "--speed-time",
                "90",
                "-C",
                str(offset),
                url,
            ]
            with (
                temp.open("ab") as stream,
                subprocess.Popen(cmd, stdout=subprocess.PIPE) as process,
            ):
                for block in iter(lambda: process.stdout.read(4 << 20), b""):
                    stream.write(block)
                    digest.update(block)
                if process.wait() == 0:
                    break
            time.sleep(2**attempt)
        if temp.stat().st_size != size or digest.hexdigest() != sha:
            raise RuntimeError(f"Bad size or checksum: {temp}")
        temp.replace(target)
    print(f"Verified {filename}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--check", action="store_true", help="Verify existing files without downloading"
    )
    args = parser.parse_args()
    root = args.project / "models" / "MMAudio"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda item: prepare(root, item, args.check), FILES))
    for repo in (CLIP, VOCODER):
        ref = cache_dir(root, repo) / "refs/main"
        if args.check:
            if ref.read_text().strip() != REVISIONS[repo]:
                raise RuntimeError(f"Wrong revision in {ref}")
        else:
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(REVISIONS[repo])


if __name__ == "__main__":
    main()
