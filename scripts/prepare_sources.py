"""Check out pinned inference repositories without changing existing worktrees."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
VENDORS = json.loads((HERE / "vendor.json").read_text())

# Workers sharing third-party code should fetch a given source tree only once.
SOURCES = {
    "MMAudio": ("MMAudio",),
    "Auffusion": ("Auffusion",),
    "CosyVoice2": ("CosyVoice",),
    "FireRedTTS": ("FireRedTTS",),
    "MusicGen": (),
    "InspireMusic": ("FunMusic", "CosyVoice"),
    "DiffRhythm": ("DiffRhythm",),
    "AudioSR": ("versatile_audio_super_resolution",),
    "AudioSep": ("AudioSep",),
    "listener": (),
}
SPARSE = {
    "CosyVoice": ["/cosyvoice", "/third_party/Matcha-TTS", "/.gitmodules", "/LICENSE"],
    "FunMusic": [
        "/inspiremusic",
        "/requirements.txt",
        "/LICENSE.txt",
        "/README.md",
        "/setup.py",
    ],
    "DiffRhythm": [
        "/model",
        "/config",
        "/g2p",
        "/thirdparty",
        "/dataset/dataset.py",
        "/infer/infer.py",
        "/infer/infer_utils.py",
        "/infer/example/vocal.npy",
        "/LICENSE.md",
        "/requirements.txt",
        "/Readme.md",
    ],
}
DEFAULT_SPARSE = [
    "/*",
    "!*.mp3",
    "!*.wav",
    "!*.mp4",
    "!*.flac",
    "!*.png",
    "!*.jpg",
    "!*.zip",
]


def prepare_sources(vendor, only=None):
    names = {repo for worker in only or SOURCES for repo in SOURCES[worker]}
    for name in sorted(names):
        repo, revision = VENDORS[name]
        path = vendor / name
        if not path.exists():
            vendor.mkdir(parents=True, exist_ok=True)
            # A failed download must not leave a half-initialized checkout at path.
            with TemporaryDirectory(dir=vendor) as temp:
                work = Path(temp) / name
                work.mkdir()
                for args in (
                    ["init"],
                    ["remote", "add", "origin", f"https://github.com/{repo}.git"],
                    ["fetch", "--depth=1", "--filter=blob:none", "origin", revision],
                    [
                        "sparse-checkout",
                        "set",
                        "--no-cone",
                        *SPARSE.get(name, DEFAULT_SPARSE),
                    ],
                    ["checkout", "--detach", revision],
                ):
                    subprocess.run(["git", *args], cwd=work, check=True)
                if name == "CosyVoice":
                    subprocess.run(
                        [
                            "git",
                            "submodule",
                            "update",
                            "--init",
                            "--",
                            "third_party/Matcha-TTS",
                        ],
                        cwd=work,
                        check=True,
                    )
                work.rename(path)
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True
        ).strip()
        if actual != revision:
            raise ValueError(f"Expected revision {revision} in {path}, found {actual}")
        if (
            name == "CosyVoice"
            and not (
                path / "third_party/Matcha-TTS/matcha/models/components/decoder.py"
            ).is_file()
        ):
            raise FileNotFoundError(f"Initialize the Matcha-TTS submodule in {path}")
        print(name, actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--only", choices=tuple(SOURCES), nargs="+")
    args = parser.parse_args()
    prepare_sources(args.project.resolve() / "vendor", args.only)


if __name__ == "__main__":
    main()
