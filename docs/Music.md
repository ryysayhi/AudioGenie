# Music and song workers

[MusicGen Small](https://huggingface.co/facebook/musicgen-small) is the default for instrumental beds. [DiffRhythm 1.2](https://huggingface.co/ASLP-lab/DiffRhythm-1_2) generates songs with timed lyrics. [InspireMusic](https://modelscope.cn/models/iic/InspireMusic) is an optional instrumental model. Each runs in its own process. They can share a Python environment.

## MusicGen

Follow [worker setup](Workers.md) from the repository root. Reuse an existing compatible Conda environment by setting `AG_WORKER_ENV` to its absolute prefix and activating it. To create one, run the following once.

```bash
export PROJECT="$(cd .. && pwd -P)"
export AG_WORKER_ENV="$PROJECT/envs/music"
conda create -y -p "$AG_WORKER_ENV" python=3.12 pip
conda activate "$AG_WORKER_ENV"
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0 torchaudio==2.8.0
python -m pip install -r scripts/music-base-requirements.txt
```

The MusicGen worker uses Transformers 4.56.1 directly. It needs no vendor checkout. Download only the MusicGen files and start the worker on a GPU of your choice.

```bash
python scripts/prepare_music.py --only MusicGen
python scripts/check_assets.py --only MusicGen
GPU="${GPU:?Select a GPU}" bash scripts/serve.sh MusicGen
```

The request takes an English `prompt` describing the instruments, mood and rhythm, a `duration` in seconds up to 30 and an optional integer `seed`. The output WAV is returned on port 8316. Use original prompts and material you are authorized to use.

## Add DiffRhythm or InspireMusic

Activate the same music prefix. Install the additional base packages once. The `--install` flag adds the isolated Transformers 4.51.3 and related packages to `../deps/music-compat`. The adapter puts these packages on the import path only in the workers that use them. Skip `--install` on subsequent runs when the overlay already exists.

```bash
python -m pip install -r scripts/music-extra-base-requirements.txt
workers=(DiffRhythm)
python scripts/prepare_music.py --only "${workers[@]}" --install
python scripts/prepare_music.py --only "${workers[@]}" --check --hash
GPU="${GPU:?Select a GPU}" bash scripts/serve.sh DiffRhythm
```

Set `workers=(InspireMusic)` or `workers=(DiffRhythm InspireMusic)` to prepare those combinations. Launch each worker separately using its own name. Use `python scripts/prepare_music.py --only MusicGen DiffRhythm --check` for a fast offline file check. Without `--only` the script prepares all three models.

- **DiffRhythm** uses the [upstream inference code](https://github.com/ASLP-lab/DiffRhythm/tree/28ad63c0f096fe2ee258bcabbcf081d5d9366afd), [VAE](https://huggingface.co/ASLP-lab/DiffRhythm-vae), MuQ-MuLan and XLM-RoBERTa. Its tokenizer needs eSpeak NG. The overlay includes a Linux eSpeak library. To select a system library, set `PHONEMIZER_ESPEAK_LIBRARY` to its absolute path. The short model generates a 95-second sequence and the adapter trims the result. Short requests can still incur the full generation cost.
- **InspireMusic** uses [FunMusic](https://github.com/QwenAudio/FunMusic/tree/8a3d261a96af7776b26550288f52cbfca96c7c12) and the Matcha-TTS submodule of CosyVoice. Preparation checks out these sources and creates a CPU-mapped copy of the supplied tokenizer checkpoint. It needs no speech weights or references. Requests follow the instrumental format above with a 30-second limit.

For a song, provide the style in `prompt` and original lyrics in `lyrics`. Each nonempty lyric line begins with a timestamp such as `[00:02.50]`. Times start at the beginning of this event and increase strictly within `duration`, which can be at most 95 seconds. The worker accepts newline-separated lines in a single string.

The [weight manifest](../scripts/music_weights.json) records file sizes and hashes. The InspireMusic source URLs use a moving upstream branch. Downloads must still match the stored digests. If upstream content changes, use a verified local copy.
