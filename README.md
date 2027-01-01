# AudioGenie

**Turn a video, image, text description, or timed event plan into a soundtrack.** AudioGenie generates sound effects, dialogue, instrumental music, and songs. Listen to individual takes, inspect the review decisions, and play the final mix against the video.

Official code for *AudioGenie: A Training-Free Multi-Agent Framework for Diverse Multimodality-to-Multiaudio Generation* · ACM Multimedia 2025

[Paper](https://arxiv.org/pdf/2505.22053) · [Project page](https://audiogenie.github.io/) · [MA-Bench](https://huggingface.co/datasets/ryysayhi/MA-Bench) · [Citation](#citation)

| I want to… | Start here |
| --- | --- |
| Generate sound effects for a video | [First video run](#first-video-run) |
| Start from text, an image, or an existing timeline | [Other inputs](#other-inputs) |
| Connect Qwen, Gemini, or another planner | [Planner settings](docs/Providers.md) |
| Add speech, music, or songs | [Model workers](#model-workers) |
| Understand a missing sound or compare takes | [Inspect a run](#inspect-a-run) |

## First video run

For a video with sound effects, use a **vision-capable planner** to identify actions, **MMAudio** to generate effects, and **Qwen-Omni** to review the audio. If the client and all three services are ready, [skip to generation](#3-generate-and-play).

### 1. Install the client

Use Linux, Bash, Python 3.10 or newer, FFmpeg, and FFprobe. If you already have a suitable environment, reuse it and install the Python requirements.

```bash
export PROJECT="$HOME/AudioGenie-project"
mkdir -p "$PROJECT"
git clone https://github.com/ryysayhi/AudioGenie.git "$PROJECT/AudioGenie"
cd "$PROJECT/AudioGenie"
mkdir -p inputs

conda create -y -p "$PROJECT/envs/client" -c conda-forge python=3.10 pip ffmpeg
conda activate "$PROJECT/envs/client"
python -m pip install -r requirements.txt
python run.py --help
```

Run the remaining commands from the repository root. Keep model weights and third-party sources alongside the checkout as described in the [deployment guide](docs/Deployment.md).

### 2. Connect the planner and start the workers

The client sends requests to services that you start separately. Keep the workers running between jobs so they only load their weights once.

| Service | Setup | Default address |
| --- | --- | --- |
| Scene planner | [Local Qwen or an OpenAI-compatible server](docs/Providers.md#local-qwen-or-another-compatible-server) | `http://127.0.0.1:8002/v1` |
| Audio listener | [Prepare Qwen-Omni](docs/Workers.md#listener) | `127.0.0.1:8320` |
| Effects generator | [Prepare MMAudio](docs/MMAudio.md) | `127.0.0.1:8311` |

**Local planner.** AudioGenie discovers the model ID when the server lists one model. If it lists several, set `LLM_MODEL` to the ID you want.

**Hosted planner.** Configure [Gemini](docs/Providers.md#gemini-api) or [Qwen on DashScope](docs/Providers.md#qwen-on-dashscope), then set `LLM_PROVIDER` to `gemini` or `dashscope` in the client terminal. The provider may receive prompts, images, sampled video frames, and review feedback. Your workers handle synthesis and listening.

**Worker terminal.** After preparing the checkpoints and environments, set `LISTENER_GPU` and `FOLEY_GPU` to your assigned GPU indices. From the repository root, start both workers using the [documented environment layout](docs/Deployment.md#reusing-environments-and-starting-a-group).

```bash
unset AG_WORKER_ENV
export AG_ENVS="$(cd .. && pwd -P)/envs"
bash scripts/start.sh "listener=${LISTENER_GPU:?}" "MMAudio=${FOLEY_GPU:?}"
```

**Client terminal.** When both workers are ready, check the services.

```bash
python run.py --check --require listener MMAudio
```

This check queries the planner's `/models` endpoint. If your gateway does not list models, specify the model ID, [test planning with `--plan-only`](docs/Providers.md), and check each worker's `/health` endpoint separately.

### 3. Generate and play

Place your own clip at `inputs/scene.mp4`. The video sets the duration.

```bash
python run.py --video inputs/scene.mp4 \
  --text "Generate only sound effects for visible actions." \
  --outdir outputs/scene
```

Open **`outputs/scene/final_video_with_audio.mp4`** to watch the result. For another run, choose a new output directory or omit `--outdir` to get a timestamped one.

## Inspect a run

For a video run, export an interactive report and open `outputs/scene.html` in a browser. No model services are needed for export.

```bash
python scripts/export_trace.py outputs/scene --output outputs/scene.html
```

The [offline viewer](docs/Trace.md) lets you compare the first video-conditioned pass with the final mix, audition rejected takes, and inspect each agent's inputs and decisions. Export before moving the original files. The report embeds media, prompts, transcripts, and local paths. Keep it private unless you intend to share all of them.

| File in the run directory | What it tells you |
| --- | --- |
| `original.jsonl` | Which sounds the scene needs and when |
| `pending.jsonl` | Which intervals still need synthesis after the video pass |
| `stage3_output.json` | Which takes passed, which events are missing, and which models the workers reported |
| `stage3_mix_segments.json` | Which recordings actually entered the mix |
| `final_mixed_audio.wav` | The mixed soundtrack |
| `final_video_with_audio.mp4` | The video with the new soundtrack |

**Check the run status even if a video was saved.** A `complete` run covers the plan. A `partial` run lists excluded events in `unresolved` and provisional takes in `fallback`. Use `--strict` to exclude provisional takes. A `failed` run has no usable tracks and writes no final media.

## Other inputs

Set `SCENE_TEXT` to your description or use your own files. The first two commands call the planner and stop before synthesis.

```bash
python run.py --text "$SCENE_TEXT" --duration 5 --plan-only
python run.py --image inputs/scene.jpg --duration 5 --plan-only
```

Remove `--plan-only` to generate audio with the relevant workers online.

**Already have a timeline?** Validate a [JSONL event plan](docs/Trace.md#event-and-run-records) offline with just the Python standard library.

```bash
python run.py --plan inputs/plan.jsonl --plan-only --outdir outputs/plan
```

Inspect `outputs/plan/original.jsonl`. To synthesize the plan, run the following command. Supplying a plan skips the initial scene draft. The experts still use the planner to refine each event.

```bash
python run.py --plan inputs/plan.jsonl --outdir outputs/render
```

## Model workers

Prepare the listener and the workers your scene needs. The [model library](audiogenie/model_library.py) defines the available tools, their capabilities, and their ports.

| Task | Default | Alternative |
| --- | --- | --- |
| [Sound effects](docs/MMAudio.md) | MMAudio Large 44 kHz v2 | Auffusion |
| [Speech](docs/Speech.md) | CosyVoice2 | FireRedTTS |
| [Instrumental music](docs/Music.md) | MusicGen Large | InspireMusic 1.5B |
| [Songs](docs/Music.md) | DiffRhythm | — |
| [Restoration and separation](docs/Workers.md#audiosr-audiosep-and-auffusion) | AudioSR and AudioSep | — |
| [Audio review](docs/Workers.md#listener) | Qwen3-Omni-30B-A3B-Instruct | Qwen2.5-Omni-7B |

## How AudioGenie works

![Generation and supervision teams in the AudioGenie paper](pic/generation.png)

1. **Plan the scene.** The planner drafts a timeline. A supervisor checks the events against the input.
2. **Match sounds to the video.** MMAudio first renders short video windows. Omni listens before seeing the plan, then checks which events each recording covers. One recording can cover several events and enters the mix once. Only verified intervals leave the pending plan. Use `--no-video-first` to skip this pass.
3. **Generate and review the remaining events.** Specialists prepare model inputs, including acting directions for speech. For complex ambience, the effects specialist can generate separate layers. Omni scores the audio for quality, alignment, and aesthetics. The team can revise a prompt, repair a take, or independently review a disputed layer within a fixed budget.
4. **Mix the approved audio.** The mixer places each recording on the timeline and checks dialogue balance, transitions, loudness, and peaks. The [run records](docs/Trace.md) preserve the decisions.

### Changes since the paper

This implementation keeps the generation and supervision teams from the paper. It adds video-first effects, persistent workers, and direct audio review. The paper's benchmark scores refer to the original models and settings.

If you used the [original release](https://github.com/ryysayhi/AudioGenie/tree/a7baad56d3a37b62f19f55e27c78afb665d3b0de), select Gemini with `--provider gemini`. The `--llm` option is an alias for `--model`. For Python integration, import `AudioGenieSystem` from `audiogenie` and call `AudioGenieSystem(llm, services, outdir).run(video=path)`. See [run.py](run.py) for the client setup.

## MA-Bench

[MA-Bench](https://huggingface.co/datasets/ryysayhi/MA-Bench) contains 198 annotated videos covering multiple audio types. This repository focuses on inference and inspection of individual runs.

<details>
<summary>Video category statistics</summary>

![Video categories within MA-Bench](pic/dataset.png)

</details>

## Citation

```bibtex
@article{rong2025audiogenie,
  title={AudioGenie: A Training-Free Multi-Agent Framework for Diverse Multimodality-to-Multiaudio Generation},
  author={Rong, Yan and Wang, Jinting and Lei, Guangzhi and Yang, Shan and Liu, Li},
  journal={arXiv preprint arXiv:2505.22053},
  year={2025}
}
```

Questions and feedback are welcome through [GitHub issues](https://github.com/ryysayhi/AudioGenie/issues) or [email](mailto:yrong854@connect.hkust-gz.edu.cn). See the [license](LICENSE). Third-party code, weights, datasets and reference recordings have their own terms.
