# 🎶 AudioGenie: A Training-Free Multi-Agent Framework for Diverse Multimodality-to-Multiaudio Generation

[![Project Page](https://img.shields.io/badge/Project%20Page-AudioGenie-1B2838)](https://audiogenie.github.io/)
[![ACM Multimedia](https://img.shields.io/badge/ACM%20MM-2025-0076A8)](https://doi.org/10.1145/3746027.3755758)
[![arXiv](https://img.shields.io/badge/arXiv-2505.22053-b31b1b)](https://arxiv.org/pdf/2505.22053)
[![MA-Bench](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MA--Bench-22863a)](https://huggingface.co/datasets/ryysayhi/MA-Bench)

**Yan Rong, Jinting Wang, Guangzhi Lei, Shan Yang, Li Liu**

Official implementation of **AudioGenie** (ACM MM 2025). Given a video, an image, or text, AudioGenie creates a synchronized soundtrack with **sound effects, speech, instrumental music, and songs**.

[Method](#-method) · [MA-Bench](#-ma-bench) · [Installation](#-installation) · [Model Library](#-model-library) · [Quick Start](#-quick-start) · [Citation](#-citation)

<p align="center">
  <img src="pic/generation.png" width="98%" alt="AudioGenie framework showing the generation team, supervisor team, and feedback between them">
</p>
<p align="center"><strong>Overview of the AudioGenie framework.</strong></p>

## 🌟 Method

A single video clip can contain several overlapping sounds. AudioGenie coordinates a **generation team** and a **supervisor team** to decide what to generate, when each sound belongs, and which recordings to keep. Both teams use pretrained models without additional training.

1. **Plan the scene.** The planner identifies sound sources, timing, and overlaps. A supervisor checks the timeline against the input. You can also supply your own [event plan](docs/Trace.md#event-and-run-records).
2. **Generate the sounds.** The generation team selects specialist models for each event. For video, MMAudio first generates audio directly from short video clips. Qwen-Omni checks which events each recording covers. The mixer uses that recording once, and the specialists fill any remaining gaps.
3. **Listen, revise, and mix.** Qwen-Omni scores quality, alignment, and aesthetics. Specialists can revise prompts, repair recordings, or try another take. The mixer places the selected takes on the timeline and balances dialogue, background sounds, and music.

## 🔮 MA-Bench

[**MA-Bench**](https://huggingface.co/datasets/ryysayhi/MA-Bench) contains **198 annotated videos** for multimodality-to-multiaudio generation. Each video pairs visual content with multiple types of audio events.

<p align="center">
  <img src="pic/dataset.png" width="98%" alt="Distribution of video categories in MA-Bench">
</p>
<p align="center"><strong>Video categories in MA-Bench.</strong></p>

## 📦 Installation

Use Linux, Bash, Python 3.10 or newer, FFmpeg, and FFprobe. Clone the repository into a project directory that can also hold the model weights.

```bash
export PROJECT="$HOME/AudioGenie-project"
mkdir -p "$PROJECT"
git clone https://github.com/ryysayhi/AudioGenie.git "$PROJECT/AudioGenie"
cd "$PROJECT/AudioGenie"
mkdir -p inputs
```

To create a client environment, run the following commands. If you already have a compatible environment, activate it and install the requirements.

```bash
conda create -y -p "$PROJECT/envs/client" -c conda-forge python=3.10 pip ffmpeg
conda activate "$PROJECT/envs/client"
python -m pip install -r requirements.txt
```

Run the following commands from the repository root. See [Deployment](docs/Deployment.md) for the directory layout, GPU assignments, and environment reuse.

## 🧰 Model Library

**Scene planning.** Connect a [local Qwen or OpenAI-compatible server](docs/Providers.md#local-qwen-or-another-compatible-server), [Gemini](docs/Providers.md#gemini-api), or [Qwen on DashScope](docs/Providers.md#qwen-on-dashscope). Automatic video and image planning requires a vision-capable model. The client uses `http://127.0.0.1:8002/v1` by default and discovers the model ID when the server lists one model. Set `LLM_MODEL` if it lists several.

**Audio generation and review.** Start the listener and the workers your scene needs. Each worker loads its weights once and stays available across runs. Follow the setup links in the table to prepare the checkpoints and dependencies.

| Task | Default model | Alternative |
| :--- | :--- | :--- |
| [Sound effects](docs/MMAudio.md) | MMAudio Large 44 kHz v2 | Auffusion |
| [Speech](docs/Speech.md) | CosyVoice2 | FireRedTTS |
| [Instrumental music](docs/Music.md#musicgen) | MusicGen Large | InspireMusic 1.5B |
| [Songs](docs/Music.md#add-diffrhythm-or-inspiremusic) | DiffRhythm 1.2 | — |
| [Restoration and separation](docs/Workers.md#audiosr-audiosep-and-auffusion) | AudioSR and AudioSep | — |
| [Audio review](docs/Workers.md#listener) | Qwen3-Omni-30B-A3B-Instruct | Qwen2.5-Omni-7B |

## 🚀 Quick Start

The following steps generate sound effects for your own video. If your planner, Qwen-Omni, and MMAudio are already running, start at step 2.

### 1. Start the audio workers

Start your planner separately. Prepare [Qwen-Omni](docs/Workers.md#listener) and [MMAudio](docs/MMAudio.md) using the [shared environment layout](docs/Deployment.md#reusing-environments-and-starting-a-group). In a separate terminal, set `LISTENER_GPU` and `FOLEY_GPU` to your assigned GPU indices and leave this command running.

```bash
unset AG_WORKER_ENV
export AG_ENVS="$(cd .. && pwd -P)/envs"
bash scripts/start.sh "listener=${LISTENER_GPU:?}" "MMAudio=${FOLEY_GPU:?}"
```

### 2. Generate a soundtrack for a video

Place your clip at `inputs/scene.mp4`. In the client terminal, check that your planner and both workers are ready, then generate the soundtrack.

```bash
python run.py --check --require listener MMAudio

python run.py --video inputs/scene.mp4 \
  --text "Generate only sound effects for the visible actions." \
  --outdir outputs/scene
```

Use a fresh output directory for each run. In `outputs/scene/`, look for the two final media files.

- **`final_video_with_audio.mp4`** — the video with its generated soundtrack
- **`final_mixed_audio.wav`** — the mixed audio on its own

### 3. Inspect the generation process

```bash
python scripts/export_trace.py outputs/scene --output outputs/scene.html
```

Open **`outputs/scene.html`** in a browser to compare the first video pass with the final mix, listen to individual takes, and inspect the agents' decisions. The [offline report](docs/Trace.md) embeds your media, transcripts, prompts, and local paths. Review its contents before sharing.

<details>
<summary><strong>Generate from text, an image, or a timed plan</strong></summary>

Set `SCENE_TEXT` to your description or place an image at `inputs/scene.jpg`. These commands call the planner. Use `--plan-only` to inspect the timeline before synthesis.

```bash
python run.py --text "$SCENE_TEXT" --duration 5 --outdir outputs/text
python run.py --image inputs/scene.jpg --duration 5 --outdir outputs/image
```

To validate an existing [JSONL plan](docs/Trace.md#event-and-run-records) offline, use the first command below. The second command uses the planner and workers to synthesize the events.

```bash
python run.py --plan inputs/plan.jsonl --plan-only --outdir outputs/plan
python run.py --plan inputs/plan.jsonl --outdir outputs/render
```

</details>

<details>
<summary><strong>Choose a planner for one run</strong></summary>

Set `SCENE_TEXT` to a description. Configure the model ID, API key, and endpoint as described in [Planner APIs](docs/Providers.md). A hosted planner may receive your prompts, sampled video frames, images, and review feedback.

```bash
python run.py --provider qwen --text "$SCENE_TEXT" --duration 5 --plan-only
python run.py --provider gemini --model "$GEMINI_MODEL" --text "$SCENE_TEXT" --duration 5 --plan-only
python run.py --provider dashscope --base-url "$DASHSCOPE_BASE_URL" \
  --model "$DASHSCOPE_MODEL" --text "$SCENE_TEXT" --duration 5 --plan-only
```

The `--check` command queries the planner's `/models` endpoint. If your gateway does not support model listing, test planning with an explicit model ID and check each worker's `/health` endpoint separately.

</details>

<details>
<summary><strong>Use the Python API</strong></summary>

```python
from audiogenie import AudioGenieSystem
from audiogenie.tools import PlannerLLM, discover

system = AudioGenieSystem(PlannerLLM(), discover(), "outputs/python-run")
result = system.run(video="inputs/scene.mp4", text="Generate sound effects only.")
print(result["status"], result["mixed"])
```

</details>

<details>
<summary><strong>Check missing events and review scores</strong></summary>

- `original.jsonl` contains the full timeline. `pending.jsonl` contains events and intervals left after video matching.
- `stage3_output.json` records the selected takes, scores, and run status. A `partial` run lists missing events in `unresolved` and provisional takes in `fallback`. Use `--strict` to exclude provisional takes.
- `stage3_mix_segments.json` lists the recordings used in the mix. If no recording qualifies, the run is marked `failed` and produces no final media.

See [Trace and diagnostics](docs/Trace.md) for per-layer reviews, timing checks, and mix measurements.

</details>

## 📢 News

- **[2025-10]** We released [MA-Bench](https://huggingface.co/datasets/ryysayhi/MA-Bench) on Hugging Face.
- **[2025-07]** AudioGenie was accepted to [ACM Multimedia 2025](https://doi.org/10.1145/3746027.3755758).

## 📚 Citation

If you use AudioGenie or MA-Bench in your research, please cite [our paper](https://doi.org/10.1145/3746027.3755758).

```bibtex
@inproceedings{rong2025audiogenie,
  title     = {{AudioGenie}: A Training-Free Multi-Agent Framework for Diverse Multimodality-to-Multiaudio Generation},
  author    = {Rong, Yan and Wang, Jinting and Lei, Guangzhi and Yang, Shan and Liu, Li},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
  pages     = {8872--8881},
  year      = {2025},
  doi       = {10.1145/3746027.3755758}
}
```

## 📭 Contact

For questions and feedback, open a [GitHub issue](https://github.com/ryysayhi/AudioGenie/issues) or contact [Yan Rong](mailto:yrong854@connect.hkust-gz.edu.cn).

AudioGenie is released under the [Apache License 2.0](LICENSE). Third-party code, checkpoints, and datasets have their own licenses.
