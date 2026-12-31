"""Check selected workers offline without loading full checkpoints on the GPU."""

import argparse
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
WORKERS = ("AudioSep", "AudioSR", "Auffusion")


def check_audiosep(project):
    import torch
    from audiogenie.adapters.extras import _submodule
    from models.resunet import ResUNet30
    from transformers import RobertaConfig, RobertaModel, RobertaTokenizer

    root = project / "models/AudioSep"
    config = RobertaConfig.from_pretrained(root / "roberta-base", local_files_only=True)
    tokenizer = RobertaTokenizer.from_pretrained(
        root / "roberta-base", local_files_only=True
    )
    print("AudioSep tokenizer", tokenizer(["door"])["input_ids"])
    state = torch.load(
        root / "checkpoint/audiosep_base_4M_steps.ckpt",
        map_location="meta",
        mmap=True,
        weights_only=False,
    )["state_dict"]
    text = _submodule(state, "query_encoder.model.text_branch.")
    with torch.device("meta"):
        encoder = RobertaModel(config)
        if "embeddings.position_ids" not in encoder.state_dict():
            text.pop("embeddings.position_ids", None)
        print("AudioSep text", encoder.load_state_dict(text, strict=True))
        projector = torch.nn.Sequential(
            torch.nn.Linear(config.hidden_size, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
        )
        print(
            "AudioSep projection",
            projector.load_state_dict(
                _submodule(state, "query_encoder.model.text_projection."), strict=True
            ),
        )
    # ResUNet constructs STFT buffers from NumPy arrays on CPU.
    net = ResUNet30(1, 1, 512).to("meta")
    print(
        "AudioSep separation",
        net.load_state_dict(_submodule(state, "ss_model."), strict=True),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--only", choices=WORKERS, nargs="+", default=WORKERS)
    args = parser.parse_args()
    project = args.project.resolve()
    sys.path[:0] = [
        str(project / "deps/extras"),
        str(Path(__file__).resolve().parents[1]),
        str(project / "vendor/Auffusion"),
        str(project / "vendor/AudioSep"),
    ]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("XDG_CACHE_HOME", str(project / ".cache/extras"))
    os.environ.setdefault("MPLCONFIGDIR", str(project / ".cache/extras/mpl"))
    if "Auffusion" in args.only:
        from auffusion_pipeline import AuffusionPipeline

        print(AuffusionPipeline.__name__, "imported")
    if "AudioSR" in args.only:
        from audiogenie.adapters.extras import _audiosr_setup
        from transformers import RobertaConfig, RobertaTokenizer

        with _audiosr_setup(project) as pipeline:
            print(
                pipeline.default_audioldm_config("basic")["model"]["target"], "imported"
            )
            RobertaTokenizer.from_pretrained("roberta-base", local_files_only=True)
            RobertaConfig.from_pretrained("roberta-base", local_files_only=True)
            print("AudioSR local CLAP tokenizer and config OK")
    if "AudioSep" in args.only:
        check_audiosep(project)


if __name__ == "__main__":
    main()
