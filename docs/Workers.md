# Model workers

Each worker loads one model into its own process. Start the [planner](Providers.md) separately. For a plan with speech and sound effects, prepare the listener, [MMAudio](MMAudio.md) and [CosyVoice2](Speech.md). Add [music and song workers](Music.md) or restoration tools as needed.

Run all commands from the repository root. The parent directory is the project root. It holds `models/`, `vendor/`, `deps/` and the runtime caches. The client and workers must see the same absolute input and output paths. Keep the loopback HTTP endpoints on a trusted machine. The endpoints accept local file paths and have no authentication.

## Environment selection

Use Linux, Bash, Git with sparse checkout, curl, Python, FFmpeg, FFprobe and a compatible NVIDIA driver. Each recipe gives the Python and PyTorch versions of an existing inference environment. Reuse a working environment by setting `AG_WORKER_ENV` to its **absolute Conda prefix**. Skip the create and install commands when the dependencies already work. Activate that same prefix before running a preparation script that uses Torch.

```bash
export PROJECT="$(cd .. && pwd -P)"
export AG_WORKER_ENV="$PROJECT/envs/omni"
conda activate "$AG_WORKER_ENV"
```

If you use several prefixes, set `AG_WORKER_ENV` independently in each worker terminal. For the optional `AG_ENVS` layout see [deployment](Deployment.md). With no prefix or local mapping configured the launcher uses `python` on the current PATH.

| Workers | Python | Torch build | Port per worker |
| --- | --- | --- | --- |
| listener, MMAudio | 3.10 | 2.10.0+cu128 | 8320, 8311 |
| CosyVoice2, FireRedTTS | 3.11 | 2.8.0+cu128 | 8313, 8314 |
| MusicGen, DiffRhythm, InspireMusic | 3.12 | 2.8.0+cu126 | 8316, 8317, 8315 |
| AudioSR, AudioSep, Auffusion | 3.10 | 2.5.1+cu124 | 8318, 8319, 8312 |

The package lists record inference dependencies from the reference environments. They do not lock every transitive package. The default workers ran in existing environments, some with project-local package overlays. Fresh installation of every combination has not been tested. In particular, check native CUDA, ONNX Runtime and eSpeak libraries on your host. Only use checkpoints and repositories from sources you trust. Review their upstream terms before downloading.

## Listener

The [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) worker uses the Thinker for audio review and returns text. It loads on a single visible GPU with bfloat16 on CUDA. For a smaller model, explicitly select a [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) directory. Changing the planner does not change the listener.

To create a fresh prefix shared with MMAudio, run the following once. Omit the second requirements file if you only want the listener.

```bash
export PROJECT="$(cd .. && pwd -P)"
export AG_WORKER_ENV="$PROJECT/envs/omni"
conda create -y -p "$AG_WORKER_ENV" python=3.10 pip
conda activate "$AG_WORKER_ENV"
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
python -m pip install -r scripts/listener-requirements.txt -r scripts/mmaudio-requirements.txt
```

Set `LISTENER_MODEL_DIR` to an existing snapshot. For a new download, run the following while online. Replace the revision with the full upstream commit you selected for your deployment. The worker also looks for Qwen3 Instruct under `/dev/shm` and `../models` when this variable is unset.

```bash
export LISTENER_MODEL_DIR="$(cd .. && pwd -P)/models/Qwen3-Omni-30B-A3B-Instruct"
hf download Qwen/Qwen3-Omni-30B-A3B-Instruct --revision "${LISTENER_REVISION:?Set a model commit}" --local-dir "$LISTENER_MODEL_DIR"
python scripts/check_assets.py --only listener
```

## AudioSR, AudioSep and Auffusion

[AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution) restores bandwidth. [AudioSep](https://github.com/Audio-AGI/AudioSep) extracts a source described in text. [Auffusion](https://github.com/happylittlecat2333/Auffusion) is an optional text-to-effects model. Their [weight manifest](../scripts/extra_weights.json) includes upstream URLs. AudioSR uses the RoBERTa tokenizer and configuration under `models/AudioSep/roberta-base` even when AudioSep is disabled. The setup script includes these files automatically.

```bash
export PROJECT="$(cd .. && pwd -P)"
export AG_WORKER_ENV="$PROJECT/envs/effects"
conda create -y -p "$AG_WORKER_ENV" python=3.10 pip
conda activate "$AG_WORKER_ENV"
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
python -m pip install -r scripts/extras-requirements.txt
workers=(AudioSR AudioSep)
python scripts/prepare_sources.py --only "${workers[@]}"
python scripts/prepare_extras.py --only "${workers[@]}"
python scripts/check_assets.py --only "${workers[@]}"
CUDA_VISIBLE_DEVICES='' python scripts/check_extras.py --only "${workers[@]}"
```

Change the Bash array for a smaller selection or add `Auffusion`. The last check imports the selected pipelines and checks the AudioSep checkpoint on the meta device when selected.

## Verify and launch

`prepare_sources.py` checks out [pinned sources](../scripts/vendor.json) and refuses to replace an existing checkout at another revision. Weight preparation uses curl and stores partial downloads next to the destination. Use `--check` on weight scripts to check files offline. Add `--hash` to the speech, music and extras checks to verify available digests. MMAudio always verifies its digests. `check_assets.py` checks sizes, required source files and the listener shard index. Use `--default-only` for the six default tools plus the listener, or select individual workers with `--only`. Without either option it also checks optional workers.

For each prepared model, choose a free physical GPU and set `GPU` to its index in the corresponding shell. The following example uses the listener. Replace the worker name and port according to the table above. The optional load test initializes the model and exits. Skip it to avoid loading a large checkpoint twice.

```bash
python scripts/check_assets.py --only listener
GPU="${GPU:?Select a GPU}" bash scripts/serve.sh listener --load-only
GPU="$GPU" bash scripts/serve.sh listener
```

After startup, check readiness from another terminal.

```bash
curl -fsS http://127.0.0.1:8320/health
python run.py --check --require listener MMAudio CosyVoice2
```

The second command checks the planner and all three named workers. Stop a foreground worker with Ctrl+C in its terminal. The planner and other workers run independently.
