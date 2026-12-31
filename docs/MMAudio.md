# MMAudio

AudioGenie uses [MMAudio](https://github.com/hkchengrex/MMAudio/tree/974010a026c731054592d8f777218bd9d85a6c24) with [large_44k_v2](https://huggingface.co/hkchengrex/MMAudio) for synchronized video effects and text-only effects. The [preparation script](../scripts/prepare_mmaudio.py) pins model revisions, sizes and SHA-256 digests. It includes the Synchformer and VAE files, [Apple CLIP](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-378) and [NVIDIA BigVGAN](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x). Preserve the local cache layout under `../models/MMAudio/hub`. The upstream CLIP lookup uses a historical alias.

## Prepare and start

Use the [shared listener environment](Workers.md#listener). For MMAudio alone, use the same Python and PyTorch installation and install only `scripts/mmaudio-requirements.txt`. Run from the repository root with that prefix active. Select the physical GPU using `GPU` before startup.

```bash
python scripts/prepare_sources.py --only MMAudio
python scripts/prepare_mmaudio.py
python scripts/check_assets.py --only MMAudio
GPU="${GPU:?Select a GPU}" bash scripts/serve.sh MMAudio
```

For an offline integrity check run `python scripts/prepare_mmaudio.py --check`. This reads the entire checkpoint set and can be slow on network storage.

## Verify one effect

From another terminal, ask the worker for a two-second WAV. This exercises model inference independently of the planner and listener.

```bash
curl -fsS http://127.0.0.1:8311/health
curl -fsS http://127.0.0.1:8311/generate -H 'Content-Type: application/json' \
  -d '{"prompt":"A wooden door closes with one sharp latch click","duration":2,"seed":42}' \
  -o ../door.wav
ffprobe -v error -show_entries stream=sample_rate,duration ../door.wav
```

The worker returns mono 44.1 kHz PCM. For direct video calls, send an absolute `video` path and a duration of at most eight seconds. Use an empty `prompt` for video-only conditioning. The client handles longer videos by cutting windows. For long text effects the worker joins eight-second renders with a 50 ms crossfade.

## Inspect video coverage

When a video accompanies the plan, the sound effect expert tries video-only generation first. Omni inventories audible events before seeing the plan. The matching step can assign several overlapping effects to the same take. Only accepted spans count toward coverage. The mixer uses the union of accepted intervals on the shared recording, and the experts generate any gaps separately.

Compare the original event IDs and times in `original.jsonl` with `v2a.json` and `pending.jsonl`. Use [the trace viewer](Trace.md) to hear the evidence. A rejected match can leave an entire event pending. Speech, music and song events remain independent. Use `--no-video-first` on the client to disable this pass.
