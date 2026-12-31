# Speech workers

[CosyVoice2](https://github.com/FunAudioLLM/CosyVoice/tree/06becc8476ae40d1cb9afe8143e7311e650a301c) is the default. It supports reference voices and delivery instructions. [FireRedTTS](https://github.com/FireRedTeam/FireRedTTS/tree/3c1fb92c25919996a6d16af3d740dc1d4181a8c9) is an optional English and Mandarin reference-voice worker without instruction control. Both need local reference audio.

## Environment

Follow [worker setup](Workers.md) from the repository root. Reuse a compatible environment by activating its absolute prefix and exporting the same path as `AG_WORKER_ENV`. For a new environment, run the following once.

```bash
export PROJECT="$(cd .. && pwd -P)"
export AG_WORKER_ENV="$PROJECT/envs/speech"
conda create -y -p "$AG_WORKER_ENV" python=3.11 pip
conda activate "$AG_WORKER_ENV"
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0
python -m pip install -r scripts/speech-requirements.txt
```

## Supply reference recordings

Only use recordings you have permission to use for voice generation. Prepare short, clean PCM WAV recordings and matching transcripts in both languages. The worker reads these fixed file names from `../models/speech_reference/`. The names are lookup keys. You supply the contents.

| File | Contents |
| --- | --- |
| `00005226-00000119.wav` | Mandarin reference |
| `common_voice_en_35042682.wav` | English reference |
| `transcripts.json` | UTF-8 JSON with both keys shown below |

Replace the sample text with what the two speakers actually say.

```json
{
  "zh": "山间的雾气慢慢散开了。",
  "en": "The mist is clearing over the hills."
}
```

For named CosyVoice2 roles, optionally put the following structure in `../models/speech_roles/speakers.json`. Supply a real WAV for each role, at least 16 kHz and at most 30 seconds long. Paths resolve from the project root. A missing role or incompatible language falls back to the language reference.

```json
{
  "speakers": {
    "narrator": {
      "language": "en",
      "prompt_wav": "models/speech_roles/narrator.wav",
      "prompt_transcript": "We crossed the fields before sunrise."
    }
  }
}
```

## Prepare CosyVoice2

The download command prepares the upstream checkout, its Matcha-TTS submodule and [CosyVoice2-0.5B](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/eec1ae6c79877dbd9379285cf8789c9e0879293d). It also checks the local reference files. To reuse another project's layout instead, run `python scripts/prepare_speech.py --source /absolute/path/to/project`. This creates links for missing source, model and reference directories and preserves existing directories.

```bash
python scripts/prepare_speech.py --download
python scripts/prepare_speech.py --check --hash
GPU="${GPU:?Select a GPU}" bash scripts/serve.sh CosyVoice2
```

From a second terminal, test that the worker receives a line and a separate delivery instruction.

```bash
curl -fsS http://127.0.0.1:8313/generate -H 'Content-Type: application/json' \
  -d '{"text":"Watch your step.","language":"en","instruction":"Speak slowly in a reassuring tone.","seed":42}' \
  -o ../speech.wav
```

For a nonempty instruction the adapter calls `inference_instruct2` with the spoken text, delivery instruction and reference WAV. It adds the end-of-prompt marker once. Keep the instruction separate from the words to be spoken. With an empty instruction the adapter calls `inference_zero_shot` using the reference transcript. The optional `tags` array accepts `breath`, `quick_breath`, `laughter`, `sigh` and `cough`.

## Optional FireRedTTS

The [FireRedTTS weights](https://huggingface.co/FireRedTeam/FireRedTTS/tree/2447325dc4dade22b945c22284e8db0223125a07) use an isolated package directory to keep Transformers 4.44.2 separate from CosyVoice2's 4.51.3. Use the speech environment above. This overlay was run with Pynini 2.1.6.post1, while WeTextProcessing 1.0.3 declares 2.1.5. Keep the overlay local and verify startup on your host.

```bash
python -m pip install --no-deps --target ../deps/fireredtts -r scripts/fireredtts-requirements.txt
python scripts/prepare_speech.py --only FireRedTTS --download
python scripts/check_assets.py --only FireRedTTS
GPU="${GPU:?Select a GPU}" bash scripts/serve.sh FireRedTTS
```

Use `python scripts/prepare_speech.py --check --only CosyVoice2 FireRedTTS` to verify both sets of local files without a download.
