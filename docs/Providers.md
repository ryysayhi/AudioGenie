# Choose a planning model

The planner drafts the scene, checks timing and revises tool prompts. Audio
generation and listening use the configured workers. Qwen-Omni evaluates the
waveforms regardless of which planner you select.

Use `--plan-only` to try a planner before starting the workers. Remove the flag
to generate audio once the [workers are ready](Deployment.md). All examples
run from the repository root. No provider SDK is required.

## Local Qwen or another compatible server

With no configuration, AudioGenie queries `http://127.0.0.1:8002/v1/models`.
It picks the only model or asks you to specify an ID when there are several.

```bash
python run.py --text "Rain on a window" --duration 5 --plan-only
python run.py --provider qwen --base-url http://127.0.0.1:8002/v1 \
  --model "$SERVED_MODEL_NAME" --video scene.mp4 --plan-only
```

Set `SERVED_MODEL_NAME` to the name your server advertises. The default `auto`
preset recognizes model IDs containing `Qwen3` and requests JSON with thinking
disabled using [vLLM chat template options](https://docs.vllm.ai/en/v0.28.0/api/vllm/entrypoints/openai/cli_args/).
Use `qwen` for the same settings with a custom alias.

For a plain Chat Completions server use `openai`.
Point `LLM_BASE_URL` at its versioned API root and set
`LLM_MODEL` to its model ID. Supply `LLM_API_KEY` in the environment if required.

```bash
python run.py --provider openai --text "A bell rings twice" --duration 4 --plan-only
```

## Hosted Gemini or Qwen

**Check what you send.** A remote planner receives prompts, event descriptions,
dialogue, instructions and feedback, including textual listening observations
when revising an effect. For visual inputs, both planning
passes receive the reference image and up to 16 timestamped video frames as
JPEGs. Choose a model with image support. Local traces also contain these
inputs. Each pass or retry can incur API charges.

Use a secret manager or a hidden shell prompt for API keys. The hosted presets
read their own environment variables and ignore `LLM_BASE_URL`, `LLM_MODEL`
and `LLM_API_KEY`. Installing a key alone leaves the default route unchanged.

### Gemini API

Set `GEMINI_MODEL` to an available model ID from the
[Gemini OpenAI compatibility guide](https://ai.google.dev/gemini-api/docs/openai).
The preset uses Google's `https://generativelanguage.googleapis.com/v1beta/openai` endpoint.

```bash
read -rs -p "Gemini API key > " GEMINI_API_KEY && export GEMINI_API_KEY
python run.py --provider gemini --model "$GEMINI_MODEL" --video scene.mp4 --plan-only
```

### Qwen on DashScope

Set `DASHSCOPE_MODEL` to an enabled Qwen model ID. Copy the HTTPS base URL
ending in `/compatible-mode/v1` from your [Model Studio workspace and region](https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope)
into `DASHSCOPE_BASE_URL`. Use the matching regional API key.

```bash
read -rs -p "DashScope API key > " DASHSCOPE_API_KEY && export DASHSCOPE_API_KEY
python run.py --provider dashscope --base-url "$DASHSCOPE_BASE_URL" \
  --model "$DASHSCOPE_MODEL" --image scene.jpg --duration 5 --plan-only
```

## Configuration and troubleshooting

- `--provider`, `--model` (alias `--llm`) and `--base-url` override
  `LLM_PROVIDER` and the corresponding model and endpoint variables.
  Use the `openai` preset for custom gateways with a gateway-specific `LLM_API_KEY`.
- `--check` queries the endpoint's model list and local service health. For an
  endpoint without model listing, pass an explicit model and try `--plan-only`.
- `AG_JSON_MODE=on` requests a JSON object from any preset. Use `off` for
  servers that require prompt-only formatting. AudioGenie validates responses
  in both modes. With the default `auto` setting, a request that allows a third
  correction attempt can fall back to prompt-only JSON after two invalid responses.
  This keeps the same endpoint, model and thinking controls. Explicit `on` and
  `off` settings are respected during format corrections.
  On HTTP 400 or 422 it can retry the same endpoint once without
  optional JSON and thinking controls. There is no automatic provider switch.
- `--plan path/to/events.jsonl --plan-only` validates an existing plan offline.
  Full generation from that plan still uses the planner for refinement.
