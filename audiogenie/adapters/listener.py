"""Resident Qwen Omni audio reviewer. Load the Thinker only, with text output."""

import json
import logging
import os
from pathlib import Path

from ..tools import REVIEW_RETRY

DEFAULT_MODEL = "Qwen3-Omni-30B-A3B-Instruct"
SHARED_MODEL = Path("/dev/shm") / DEFAULT_MODEL
RATE = 16_000
WINDOW = 30 * RATE


def _classes(model_type):
    # Lazy imports allow an old worker to use its original 2.5 environment.
    if model_type == "qwen3_omni_moe":
        from transformers import (
            Qwen3OmniMoeProcessor,
            Qwen3OmniMoeThinkerForConditionalGeneration,
        )

        return Qwen3OmniMoeProcessor, Qwen3OmniMoeThinkerForConditionalGeneration
    if model_type == "qwen2_5_omni":
        from transformers import (
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        return Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    raise ValueError(
        f"Unsupported listener model_type {model_type!r}. Expected Qwen3-Omni or Qwen2.5-Omni."
    )


class _JsonOpening:
    """Restrict only the first generated token of a structured retry."""

    def __init__(self, prompt_length, tokenizer):
        self.prompt_length = prompt_length
        self.tokens = []
        for opening in ("{", '{"', "{\n"):
            ids = tokenizer.encode(opening, add_special_tokens=False)
            if len(ids) == 1 and tokenizer.decode(ids) == opening:
                self.tokens.append(ids[0])

    def __call__(self, input_ids, scores):
        if input_ids.shape[-1] == self.prompt_length and self.tokens:
            allowed = scores[:, self.tokens]
            scores.fill_(-float("inf"))
            scores[:, self.tokens] = allowed
        return scores


class Listener:
    def __init__(self, project: Path, device: str, model=None):
        configured = model or os.getenv("LISTENER_MODEL_DIR")
        if configured:
            directory = Path(configured)
        elif (SHARED_MODEL / "config.json").is_file():
            directory = SHARED_MODEL
        else:
            directory = Path(DEFAULT_MODEL)
        if not directory.is_absolute():
            directory = project / "models" / directory
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.model_name = directory.name
        self.model_type = str(config.get("model_type", "")).removesuffix("_thinker")
        processor, thinker = _classes(self.model_type)

        import torch

        self.device = device
        self.proc = processor.from_pretrained(str(directory), local_files_only=True)
        on_gpu = device.startswith("cuda")
        kwargs = dict(
            local_files_only=True,
            attn_implementation="sdpa",
            dtype=torch.bfloat16 if on_gpu else torch.float32,
        )
        if on_gpu:
            # Load directly on the worker's single visible device. Never use auto sharding.
            kwargs["device_map"] = {"": device}
        # A full Omni directory includes speaker and waveform submodels. Selecting
        # thinker_config explicitly also handles exports missing its nested model_type.
        if config.get("thinker_config"):
            kwargs["config"] = thinker.config_class.from_dict(config["thinker_config"])
        self.net = thinker.from_pretrained(str(directory), **kwargs).eval()

    def _review(self, piece, question):
        import torch

        messages = [
            {
                "role": "user",
                "content": [{"type": "audio"}, {"type": "text", "text": question}],
            }
        ]
        # Instruct is already non-thinking. Its published template appends
        # an extra empty reasoning block if enable_thinking=False is explicit.
        chat = self.proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        batch = self.proc(
            text=[chat],
            audio=[piece],
            sampling_rate=RATE,
            padding=True,
            return_tensors="pt",
        )
        if "input_features" not in batch or "feature_attention_mask" not in batch:
            raise ValueError(
                "Omni processor did not return audio features and their mask"
            )
        batch = {
            k: v.to(
                device=self.device,
                dtype=self.net.dtype if v.is_floating_point() else v.dtype,
            )
            for k, v in batch.items()
        }
        tokenizer = self.proc.tokenizer
        ends = [
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        ]
        eos = list(dict.fromkeys(t for t in ends if isinstance(t, int) and t >= 0))
        if not eos:
            raise ValueError("No valid EOS token in Omni tokenizer")
        prompt_length = batch["input_ids"].shape[1]
        retry = {}
        if question.endswith(REVIEW_RETRY):
            # The Thinker can terminate after a single fragment (or immediate
            # EOS). Constrain the opening, never synthesize or repair a score.
            retry["logits_processor"] = [_JsonOpening(prompt_length, tokenizer)]
            retry["min_new_tokens"] = 3
        with torch.inference_mode():
            ids = self.net.generate(
                **batch,
                **retry,
                max_new_tokens=768,
                do_sample=False,
                eos_token_id=eos,
                pad_token_id=tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else eos[0],
                return_dict_in_generate=False,
                output_hidden_states=False,
            )
        generated = ids[:, prompt_length:]
        answer = self.proc.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        if not answer:
            logging.getLogger(__name__).warning(
                "Empty Omni response: model=%s audio=%.3fs new_tokens=%d first_token_eos=%s",
                self.model_name,
                len(piece) / RATE,
                generated.shape[1],
                bool(generated.shape[1] and int(generated[0, 0]) in eos),
            )
            raise ValueError("Empty audio review")
        return answer

    def listen(self, path, question):
        import soundfile as sf
        import numpy as np
        from scipy.signal import resample_poly

        data, rate = sf.read(path, dtype="float32", always_2d=True)
        if not len(data) or not np.isfinite(data).all():
            raise ValueError("Empty or nonfinite audio for listener")
        audio = resample_poly(data.mean(axis=1), RATE, rate)
        parts = []
        for offset in range(0, len(audio), WINDOW):
            piece = audio[offset : offset + WINDOW]
            if len(piece) < RATE // 10:
                # Pad only for perception. Saved waveforms and timing stay intact.
                piece = np.pad(piece, (0, RATE // 10 - len(piece)))
            parts.append(
                f"Window starts at {offset / RATE:.3f}s. {self._review(piece, question)}"
            )
        return "\n".join(parts)
