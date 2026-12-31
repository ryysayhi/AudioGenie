# AudioGenie

**A Training-Free Multi-Agent Framework for Diverse Multimodality-to-Multiaudio Generation** · ACM Multimedia 2025

[Paper](https://arxiv.org/pdf/2505.22053) · [Project](https://audiogenie.github.io/) · [MA-Bench dataset](https://huggingface.co/datasets/ryysayhi/MA-Bench) · [Deployment](docs/Deployment.md) · [Planner APIs](docs/Providers.md) · [Model workers](docs/Workers.md)

AudioGenie turns a video, image, text description or timed event plan into a soundtrack. It plans when sounds should occur, assigns effects, speech, instrumental music and songs to specialists, then listens to the generated audio before mixing. You can inspect the decisions and audition individual takes in an [offline video report](docs/Trace.md).

This is the official implementation of [AudioGenie](https://arxiv.org/abs/2505.22053). The current code retains the generation and supervision teams and adds video-first effects, persistent model workers and direct audio review. The models and inference settings have changed since the paper. The paper's reported benchmark scores apply to the original experiments.

![AudioGenie generation and supervision teams](pic/generation.png)

## Validate your own plan offline

From the repository root, use Python 3.10 or newer. Run `python run.py --help` to inspect the options. To validate an existing [JSONL event plan](docs/Trace.md#event-and-run-records), put your own file at `inputs/plan.jsonl`. Offline validation only needs the Python standard library.

```bash
python run.py --plan inputs/plan.jsonl --plan-only --outdir outputs/plan
```

Open `outputs/plan/original.jsonl` for the timeline and `stage1_output.json` for the structured plan. Choose an empty output directory on each run or omit `--outdir` for an automatically named one.

## Generate a soundtrack

1. [Install the client](docs/Deployment.md) with NumPy, SoundFile, FFmpeg and FFprobe.
2. [Choose a planner](docs/Providers.md). Local Qwen, Gemini API, Qwen on DashScope and other OpenAI-compatible chat endpoints are supported. Image and video planning require a vision-capable model.
3. [Prepare and start the workers](docs/Workers.md) for the audio types you want, plus the Omni listener. Keep them running between requests. The following commands use a local planner, MMAudio and CosyVoice2 for a plan containing effects and speech.

```bash
python -m pip install -r requirements.txt
python run.py --check --require listener MMAudio CosyVoice2
python run.py --plan inputs/plan.jsonl --outdir outputs/render
```

A reviewed plan skips the first planning stage. Full synthesis still uses the planner for expert decisions. For automatic video planning, put your own video at `inputs/scene.mp4` and run the following with the required workers online.

```bash
python run.py --video inputs/scene.mp4 --text "Use only sounds visible in the scene." --outdir outputs/scene
python scripts/export_trace.py outputs/scene --output outputs/scene.html
```

The run writes `final_mixed_audio.wav` and, for video input, `final_video_with_audio.mp4` when at least one track is usable. Open `outputs/scene.html` locally to compare the first effect pass with the final mix.

### Choose a planner for one run

The default endpoint is `http://127.0.0.1:8002/v1`. A server advertising a single model can be discovered automatically. Set credentials in the environment of the client. See [provider settings](docs/Providers.md) for model names, keys and regional endpoints. Set `SCENE_TEXT` to your own description. Each command below stops before audio generation.

```bash
python run.py --provider qwen --text "$SCENE_TEXT" --duration 5 --plan-only
python run.py --provider gemini --model "$GEMINI_MODEL" --text "$SCENE_TEXT" --duration 5 --plan-only
python run.py --provider dashscope --model "$DASHSCOPE_MODEL" --text "$SCENE_TEXT" --duration 5 --plan-only
```

A hosted planner can receive your text, sampled frames, images, event details and feedback. Audio synthesis and waveform evaluation run on the configured workers. Review the data you send and keep private run reports out of source control.

## How the teams collaborate

1. **Plan the scene.** A planner drafts a caption and timed events. A supervisor checks the draft against the inputs. Supply `--plan` to use reviewed events directly.
2. **Assign and refine events.** For a video, the sound effect expert first asks MMAudio to render short video windows without a positive text prompt. Omni inventories sounds before seeing the plan, then checks matches individually. A window can cover several events. Only verified intervals are removed from the pending plan. The mix uses the shared recording once. Uncovered spans return to the experts alongside speech, music and songs. Use `--no-video-first` to disable this pass.
3. **Generate, listen and mix.** Experts prepare tool inputs, including delivery instructions for speech. Qwen-Omni evaluates the actual takes for quality, alignment and aesthetics. The search can revise a prompt, repair a take or try a new seed within a bounded budget. The mixer checks timing, speech balance, loudness and peaks. [Run records](docs/Trace.md) preserve the choices and rejected candidates.

| Task | Default worker | Also available |
| --- | --- | --- |
| [Video and text effects](docs/MMAudio.md) | MMAudio | Auffusion |
| [Speech](docs/Speech.md) | CosyVoice2 | FireRedTTS |
| [Instrumental music](docs/Music.md) | MusicGen | InspireMusic |
| [Songs](docs/Music.md) | DiffRhythm | |
| [Restoration and separation](docs/Workers.md) | AudioSR and AudioSep | |
| [Audio review](docs/Workers.md) | Qwen3-Omni Instruct | Qwen2.5-Omni |

A run can be `complete`, `partial` or `failed`. Check `stage3_output.json` even when media exists. A partial mix lists provisional takes in `fallback` and excluded events in `unresolved`. Pass `--strict` to exclude provisional takes. A failed run writes no final media.

## Migrating from the original release

- The [previous revision](https://github.com/ryysayhi/AudioGenie/tree/a7baad56d3a37b62f19f55e27c78afb665d3b0de) used a Gemini-specific entry point and per-call tool scripts. Use `--provider gemini` with a model ID to select Gemini. `--llm` is now an alias for `--model`.
- Import `AudioGenieSystem` from `audiogenie`. Construct it with `(llm, services, outdir)` and call `system.run(video=path)`. The old top-level agent, critic and tool modules have been retired. See [the CLI](run.py) for a full example.
- The [model library](audiogenie/model_library.py) defines capabilities and ports. The client checks available services before assigning a tool. Use [the deployment guide](docs/Deployment.md) to configure your own paths, GPU allocation and model environments.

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
