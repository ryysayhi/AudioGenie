# Deploy AudioGenie

The client plans a scene, calls persistent workers over loopback HTTP and writes the run to disk. The planner can be an existing local server or a hosted endpoint. The audio workers load their models once. The client, listener and tools should share a trusted host and filesystem.

## 1. Set up the client

Use a project directory that can hold the checkout, third-party sources and checkpoints. The parent of the checkout is the default project directory. The following example uses absolute Conda prefixes. You can reuse an existing Python 3.10+ environment with FFmpeg and FFprobe.

```bash
export PROJECT="$HOME/AudioGenie-project"
mkdir -p "$PROJECT"
git clone https://github.com/ryysayhi/AudioGenie.git "$PROJECT/AudioGenie"
cd "$PROJECT/AudioGenie"

conda create -y -p "$PROJECT/envs/client" -c conda-forge python=3.10 pip ffmpeg
conda activate "$PROJECT/envs/client"
python -m pip install -r requirements.txt
ffmpeg -version
ffprobe -version
python run.py --help
```

The default layout keeps large assets outside Git.

```text
AudioGenie-project/
  AudioGenie/       source, scripts, tests and local inputs/ and outputs/
  models/           checkpoints and local speaker profiles
  vendor/           third-party source checkouts
  deps/             packages scoped to specific worker processes
  envs/             optional Conda prefixes
  logs/             multi-worker launcher logs
  .tmp/  .cache/    worker scratch space
```

## 2. Choose the planner

Follow [Planner APIs](Providers.md) to configure the client. To reuse a local OpenAI-compatible Qwen server, set the endpoint and optionally an explicit model ID in the **client** shell. The endpoint must support image content for automatic visual planning.

```bash
export LLM_BASE_URL=http://127.0.0.1:8002/v1
python run.py --provider qwen --text "One quiet footstep in a corridor" --duration 3 --plan-only
```

A successful response creates a new run with a reviewed event plan. This command makes a planner request. For offline validation, supply your own [event plan](Trace.md#event-and-run-records) with `python run.py --plan inputs/plan.jsonl --plan-only`. The worker launchers below do not start or stop the planner.

## 3. Prepare only the workers you need

Start with [the listener](Workers.md#listener) and [MMAudio](MMAudio.md) for sound effects. Add [CosyVoice2](Speech.md) and your own authorized reference recordings to generate speech. For other tasks see [instrumental music and songs](Music.md) and [restoration and separation](Workers.md#audiosr-audiosep-and-auffusion). The guides include environment setup, source revisions and checkpoint preparation. Download the required assets before launching offline workers.

```bash
python scripts/check_assets.py --only listener MMAudio CosyVoice2
```

This verifies the expected layout and listed file sizes. To check model initialization on an assigned device before serving, run the worker command in step 4 with `--load-only`. It exits after loading. Do this before a resident instance occupies the same GPU.

## 4. Run workers in the foreground

Choose physical GPU indices after checking assignments and available memory. The launcher exposes one physical GPU to a worker as `cuda:0`. For an additional guard, put an allowed list such as `2,3,5` on one line in `$PROJECT/.audiogenie-gpus`. You can also export `AG_ALLOWED_GPUS` in the worker shell. When both are present an index must appear in both. These checks apply to the provided Bash launchers. They do not isolate processes started by other means.

Run each worker in its own shell or tmux pane from the checkout. Set the three GPU variables to the devices assigned to you. Adjust the Conda prefixes to match the worker guides. If you use a custom listener directory, export `LISTENER_MODEL_DIR` in its pane.

```bash
# Listener pane
GPU="${LISTENER_GPU:?Choose a GPU}" AG_WORKER_ENV="$(cd .. && pwd -P)/envs/omni" bash scripts/serve.sh listener
```

```bash
# Effects pane
GPU="${FOLEY_GPU:?Choose a GPU}" AG_WORKER_ENV="$(cd .. && pwd -P)/envs/omni" bash scripts/serve.sh MMAudio
```

```bash
# Speech pane
GPU="${SPEECH_GPU:?Choose a GPU}" AG_WORKER_ENV="$(cd .. && pwd -P)/envs/speech" bash scripts/serve.sh CosyVoice2
```

Wait for each worker's ready message. Loading weights from shared storage can take several minutes. Ctrl+C in a pane stops its worker. Keep provider credentials in the client shell. Worker endpoints bind to `127.0.0.1`, accept local paths and have no authentication. Keep them private.

### Reusing environments and starting a group

`AG_WORKER_ENV` selects one absolute Conda prefix for all workers in the command. Otherwise the launcher reads the environment directory from `AG_ENVS`, then from a one-line path in `$PROJECT/.audiogenie-envs`. Without any mapping it uses the current Python on `PATH`.

| Workers | Worker guide subdirectory | Existing installation |
| --- | --- | --- |
| listener, MMAudio | `omni` | `swift_qwen35` |
| CosyVoice2, FireRedTTS | `speech` | `omnivoice` |
| MusicGen, InspireMusic, DiffRhythm | `music` | `bloom-tts` |
| AudioSR, AudioSep, Auffusion | `effects` | `moescore` |

The launcher checks for an executable `bin/python` separately for each worker. Existing installation names take priority when both names are available. To start a group using the directories created by the worker guides, run the following from the checkout in place of the individual launch commands.

```bash
unset AG_WORKER_ENV
export AG_ENVS="$(cd .. && pwd -P)/envs"
bash scripts/start.sh "listener=${LISTENER_GPU:?}" "MMAudio=${FOLEY_GPU:?}" "CosyVoice2=${SPEECH_GPU:?}"
```

The launcher validates every assignment first and prints log paths under `../logs/`. If a worker exits, the launcher shuts down its other children. Ctrl+C has the same scope. For workers with distinct custom prefixes, use the separate panes above.

## 5. Check readiness and generate

Place your own effects and speech plan at `inputs/plan.jsonl`. In the client shell, verify the planner and workers. With a hosted planner, set `LLM_PROVIDER` and the appropriate credentials as in [Planner APIs](Providers.md). If a gateway does not implement model listing, verify planning using `--plan-only` and check each local worker via `/health`.

```bash
curl --fail http://127.0.0.1:8320/health
python run.py --check --require listener MMAudio CosyVoice2
python run.py --plan inputs/plan.jsonl --outdir outputs/render
```

For your own silent clip, place the video under the checkout. Include `--plan` if you already have the timed events. The video sets the duration. For text and image runs set `--duration` in seconds.

```bash
python run.py --video inputs/scene.mp4 --outdir outputs/scene
python scripts/export_trace.py outputs/scene --output outputs/scene.html
```

See [Trace and diagnostics](Trace.md) for partial outputs, candidate review and playback.

### Options and troubleshooting

- Check the [model library](../audiogenie/model_library.py) for default ports. To move a worker, append `--port 9311` to its launch command and set the matching client variable, for example `AG_MMAUDIO_URL=http://127.0.0.1:9311`. Use `AG_LISTENER_URL` for a single alternate listener.
- The client automatically selects available default workers. Use `--require` to check specific workers or opt into additional tools. Automatic instrumental selection prefers MusicGen. Select `--music-backend InspireMusic` or `--music-backend both` for controlled comparisons.
- Set `--seed`, `--max-depth` and `--max-siblings` to control generation and refinement. Models and hardware can introduce variation across runs. `--confidence` controls video effect matching. `--strict` disables provisional takes after the search budget runs out.
- If a worker is missing, check the port, worker log, Python prefix and checkpoint path. Use `--load-only` in a free worker slot to diagnose dependency errors. Do not start a second copy against an occupied port.
- The client test suite runs with `python -m unittest discover -s tests -v`. It uses temporary loopback servers and synthetic audio. It needs FFmpeg and FFprobe. Real checkpoint inference is opt-in.
