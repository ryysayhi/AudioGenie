"""CPU-only contract tests for shared Qwen3/Qwen2.5 Omni listening workers."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.adapters.listener import DEFAULT_MODEL, Listener
from audiogenie.tools import REVIEW_RETRY


class TestOmniListener(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        self.weights = self.project / "models" / DEFAULT_MODEL
        self.shared = self.project / "ram" / DEFAULT_MODEL
        shm = mock.patch("audiogenie.adapters.listener.SHARED_MODEL", self.shared)
        shm.start()
        self.addCleanup(shm.stop)
        self.old = self.project / "legacy"
        for directory, kind in (
            (self.weights, "qwen3_omni_moe"),
            (self.old, "qwen2_5_omni"),
        ):
            directory.mkdir(parents=True)
            (directory / "config.json").write_text(
                json.dumps(
                    dict(
                        model_type=kind,
                        thinker_config={"model_type": kind + "_thinker"},
                    )
                )
            )
        self.processor = mock.Mock()
        self.net = mock.Mock(dtype="bf16")
        self.processor.tokenizer = SimpleNamespace(
            eos_token_id=151645,
            pad_token_id=151643,
            convert_tokens_to_ids={"<|im_end|>": 151645, "<|endoftext|>": 151643}.get,
        )
        self.processor.apply_chat_template.return_value = "audio input"
        self.processor.batch_decode.return_value = [' {"scores":{}} ']
        self.features = self.tensor("float32", True)
        self.ids = self.tensor("int64", False)
        self.processor.return_value = dict(
            input_ids=self.ids,
            input_features=self.features,
            feature_attention_mask=self.tensor("int64", False),
        )
        self.net.generate.return_value = np.array([[1, 2, 3, 4, 5, 6]])
        self.hf = SimpleNamespace()
        for name in ("Qwen3OmniMoe", "Qwen2_5Omni"):
            proc = mock.Mock()
            proc.from_pretrained.return_value = self.processor
            model = mock.Mock()
            model.from_pretrained.return_value.eval.return_value = self.net
            setattr(self.hf, name + "Processor", proc)
            setattr(self.hf, name + "ThinkerForConditionalGeneration", model)
        torch = SimpleNamespace(
            float32="float32", bfloat16="bf16", inference_mode=nullcontext
        )
        for patcher in (
            mock.patch.dict(sys.modules, torch=torch, transformers=self.hf),
            mock.patch.dict(os.environ, LISTENER_MODEL_DIR=""),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def tensor(dtype, floating):
        tensor = mock.Mock(dtype=dtype, shape=(1, 4))
        tensor.is_floating_point.return_value = floating
        tensor.to.return_value = tensor
        return tensor

    def test_default_qwen3_single_device_and_thinker_only(self):
        model = Listener(self.project, "cuda:0")
        self.assertEqual(model.model_name, "Qwen3-Omni-30B-A3B-Instruct")
        self.assertEqual(model.model_type, "qwen3_omni_moe")
        cls = self.hf.Qwen3OmniMoeThinkerForConditionalGeneration
        cls.config_class.from_dict.assert_called_once_with(
            {"model_type": "qwen3_omni_moe_thinker"}
        )
        cls.from_pretrained.assert_called_once_with(
            str(self.weights),
            config=cls.config_class.from_dict.return_value,
            local_files_only=True,
            device_map={"": "cuda:0"},
            dtype="bf16",
            attn_implementation="sdpa",
        )
        self.hf.Qwen2_5OmniProcessor.from_pretrained.assert_not_called()
        self.assertEqual(
            model._review(np.zeros(16000, dtype="float32"), "evaluate"), '{"scores":{}}'
        )
        self.assertEqual(
            self.processor.apply_chat_template.call_args.kwargs,
            {"tokenize": False, "add_generation_prompt": True},
        )
        self.assertEqual(self.processor.call_args.kwargs["sampling_rate"], 16000)
        self.features.to.assert_called_once_with(device="cuda:0", dtype="bf16")
        self.ids.to.assert_called_once_with(device="cuda:0", dtype="int64")
        args = self.net.generate.call_args.kwargs
        self.assertFalse(args["do_sample"])
        self.assertFalse(args["output_hidden_states"])
        self.assertNotIn("return_audio", args)
        self.assertNotIn("enable_thinking", args)
        self.assertEqual(args["eos_token_id"], [151645, 151643])
        np.testing.assert_array_equal(
            self.processor.batch_decode.call_args.args[0], [[5, 6]]
        )

    def test_empty_response_keeps_error_and_logs_stop_reason(self):
        model = Listener(self.project, "cpu")
        self.net.generate.return_value = np.array([[1, 2, 3, 4, 151645]])
        self.processor.batch_decode.return_value = ["   "]
        with self.assertLogs("audiogenie.adapters.listener") as logs:
            with self.assertRaisesRegex(ValueError, "Empty audio review"):
                model._review(np.ones(32000), "listen")
        self.assertIn("new_tokens=1 first_token_eos=True", logs.output[0])

    def test_only_json_retry_constrains_the_first_generated_token(self):
        model = Listener(self.project, "cpu")
        model._review(np.ones(16000), "Describe the sound in one sentence.")
        self.assertNotIn("logits_processor", self.net.generate.call_args.kwargs)
        tokens = {"{": [1], '{"': [2], "{\n": [1, 3]}
        self.processor.tokenizer.encode = lambda text, **kw: tokens[text]
        self.processor.tokenizer.decode = lambda ids: {1: "{", 2: '{"'}[ids[0]]
        model._review(np.ones(16000), "Listen." + REVIEW_RETRY)
        args = self.net.generate.call_args.kwargs
        self.assertGreater(args["min_new_tokens"], 1)
        (start,) = args["logits_processor"]

        class Logits(np.ndarray):
            fill_ = np.ndarray.fill

        scores = np.array([[1.0, 2.0, 3.0, 4.0]]).view(Logits)
        np.testing.assert_array_equal(
            start(np.ones((1, 4)), scores.copy()), [[-np.inf, 2, 3, -np.inf]]
        )
        np.testing.assert_array_equal(start(np.ones((1, 5)), scores.copy()), scores)
        # No brace or other content is inserted into the decoded reply.
        np.testing.assert_array_equal(
            self.processor.batch_decode.call_args.args[0], [[5, 6]]
        )

    def test_default_prefers_preloaded_shared_model(self):
        self.shared.mkdir(parents=True)
        (self.shared / "config.json").write_bytes(
            (self.weights / "config.json").read_bytes()
        )
        Listener(self.project, "cpu")
        self.hf.Qwen3OmniMoeProcessor.from_pretrained.assert_called_once_with(
            str(self.shared), local_files_only=True
        )

    def test_absolute_legacy_directory_from_environment(self):
        os.environ["LISTENER_MODEL_DIR"] = str(self.old)
        model = Listener(self.project, "cpu")
        self.assertEqual(model.model_type, "qwen2_5_omni")
        self.assertEqual(model.model_name, "legacy")
        self.hf.Qwen2_5OmniProcessor.from_pretrained.assert_called_once_with(
            str(self.old), local_files_only=True
        )
        self.hf.Qwen3OmniMoeProcessor.from_pretrained.assert_not_called()
        args = self.hf.Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained.call_args.kwargs
        self.assertNotIn("device_map", args)
        self.assertEqual(args["dtype"], "float32")

    def test_split_and_pad_only_for_perception(self):
        path = self.project / "long.wav"
        sf.write(path, np.ones((240080, 2), dtype="float32") * 0.05, 8000)
        model = Listener(self.project, "cpu", model=self.old)
        result = model.listen(path, "What do you hear?")
        self.assertEqual(
            result.splitlines(),
            [
                'Window starts at 0.000s. {"scores":{}}',
                'Window starts at 30.000s. {"scores":{}}',
            ],
        )
        a, b = (call.kwargs["audio"][0] for call in self.processor.call_args_list)
        self.assertEqual((a.shape, b.shape), ((480000,), (1600,)))
        self.assertFalse(b[160:].any())
        self.assertEqual(sf.info(path).frames, 240080)
        self.assertNotIn(
            "enable_thinking", self.processor.apply_chat_template.call_args.kwargs
        )

    def test_explicit_thinker_directory_wins_over_environment(self):
        os.environ["LISTENER_MODEL_DIR"] = str(self.old)
        (self.weights / "config.json").write_text(
            '{"model_type":"qwen3_omni_moe_thinker"}'
        )
        model = Listener(self.project, "cpu", model=DEFAULT_MODEL)
        self.assertEqual(model.model_type, "qwen3_omni_moe")
        self.assertNotIn(
            "config",
            self.hf.Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained.call_args.kwargs,
        )

    def test_refuse_text_only_model_before_loading(self):
        (self.weights / "config.json").write_text('{"model_type":"qwen3_5"}')
        with self.assertRaisesRegex(ValueError, "Unsupported listener"):
            Listener(self.project, "cpu")
        self.hf.Qwen3OmniMoeProcessor.from_pretrained.assert_not_called()
        self.hf.Qwen2_5OmniProcessor.from_pretrained.assert_not_called()

    def test_cannot_evaluate_text_only_batch(self):
        model = Listener(self.project, "cpu")
        self.processor.return_value = {"input_ids": self.ids}
        with self.assertRaisesRegex(ValueError, "audio features"):
            model._review(np.ones(1600), "rate")
        self.net.generate.assert_not_called()
