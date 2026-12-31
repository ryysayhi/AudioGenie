"""Exercise CLI and planner routing without a provider, GPU or API key."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import run
from audiogenie.providers import GEMINI_URL, LOCAL_URL
from audiogenie.tools import PlannerLLM


def reply(obj):
    return {"choices": [{"message": {"content": json.dumps(obj)}}]}


class Providers(TestCase):
    def setUp(self):
        clean = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("LLM_", "GEMINI_", "DASHSCOPE_", "AG_JSON_MODE"))
        }
        env = mock.patch.dict(os.environ, clean, clear=True)
        env.start()
        self.addCleanup(env.stop)
        planner_http = mock.patch("audiogenie.tools.http")
        self.http = planner_http.start()
        self.addCleanup(planner_http.stop)
        self.http.return_value = reply({})

    def test_default_only_discovers_local_qwen(self):
        os.environ.update(GEMINI_API_KEY="g", DASHSCOPE_API_KEY="d")
        self.http.side_effect = [{"data": [{"id": "Qwen3-test"}]}, reply({})]
        PlannerLLM().ask("plan", {})
        discovery, chat = self.http.call_args_list
        self.assertEqual(discovery.args[0], LOCAL_URL + "/models")
        self.assertEqual(chat.args[0], LOCAL_URL + "/chat/completions")
        self.assertEqual(chat.kwargs["token"], "")
        self.assertFalse(chat.args[1]["chat_template_kwargs"]["enable_thinking"])

    def test_local_alias_and_plain_openai(self):
        os.environ.update(LLM_PROVIDER="qwen", LLM_MODEL="custom", LLM_API_KEY="local")
        PlannerLLM().ask("plan", {})
        self.assertIn("chat_template_kwargs", self.http.call_args.args[1])
        PlannerLLM("https://api.example/v1/", "qwen3", provider="openai").ask(
            "plan", {}
        )
        url, body = self.http.call_args.args
        self.assertEqual(url, "https://api.example/v1/chat/completions")
        self.assertEqual(self.http.call_args.kwargs["token"], "local")
        self.assertNotIn("chat_template_kwargs", body)
        self.assertNotIn("response_format", body)

    def test_gemini_video_cli_sends_frames_to_both_planning_roles(self):
        os.environ.update(
            GEMINI_API_KEY="gemini-secret",
            LLM_BASE_URL=LOCAL_URL,
            LLM_API_KEY="local",
            LLM_MODEL="local",
        )
        self.http.return_value = reply(
            {
                "events": [
                    dict(
                        audio_type="sound_effect",
                        description="rain",
                        start_time=0,
                        end_time=1,
                    )
                ]
            }
        )
        with TemporaryDirectory() as folder:
            args = [
                "run.py",
                "--plan-only",
                "--provider",
                "gemini",
                "--model",
                "models/gemini-test",
                "--video",
                "scene.mp4",
                "--outdir",
                folder,
            ]
            with (
                mock.patch("sys.argv", args),
                mock.patch("audiogenie.media.video_duration", return_value=1.0),
                mock.patch("audiogenie.media.ffmpeg", return_value=b"jpeg"),
                mock.patch("builtins.print"),
            ):
                run.main()
            self.assertNotIn(
                "gemini-secret", (Path(folder) / "stage1_trace.json").read_text()
            )
        self.assertEqual(self.http.call_count, 2)
        for call in self.http.call_args_list:
            url, body = call.args
            self.assertEqual(url, GEMINI_URL + "/chat/completions")
            self.assertEqual(call.kwargs["token"], "gemini-secret")
            self.assertEqual(body["model"], "gemini-test")
            self.assertNotIn("chat_template_kwargs", body)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            media = body["messages"][1]["content"]
            self.assertEqual(media[0]["text"], "Video at 0.000s")
            self.assertTrue(
                media[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
            )
            self.assertEqual(media[2]["text"], "Video at 0.500s")

    def test_dashscope_retry_stays_on_workspace_endpoint(self):
        base = "https://test.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
        os.environ.update(
            DASHSCOPE_API_KEY="d", DASHSCOPE_BASE_URL=base, DASHSCOPE_MODEL="qwen"
        )
        self.http.side_effect = [RuntimeError("HTTP 400"), reply({"ok": True})]
        self.assertTrue(PlannerLLM(provider="dashscope").ask("plan", {})["ok"])
        first, second = self.http.call_args_list
        self.assertEqual(first.args[0], base + "/chat/completions")
        self.assertEqual(first.args[0], second.args[0])
        self.assertFalse(first.args[1]["enable_thinking"])
        self.assertNotIn("enable_thinking", second.args[1])
        self.assertNotIn("response_format", second.args[1])

    def test_hosted_credentials_are_scoped(self):
        os.environ.update(LLM_API_KEY="local", LLM_MODEL="local")
        with self.assertRaisesRegex(ValueError, "GEMINI_MODEL"):
            PlannerLLM(provider="gemini")
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            PlannerLLM(model="gemini", provider="gemini")
        os.environ.update(DASHSCOPE_API_KEY="d", GEMINI_API_KEY="g")
        for preset in ("gemini", "dashscope"):
            with self.assertRaises(ValueError):
                PlannerLLM(
                    "https://api.example/compatible-mode/v1", "test", provider=preset
                )
        with self.assertRaises(ValueError):
            PlannerLLM("https://api.example/v1?key=secret", "test")
        self.http.assert_not_called()

    def test_offline_plan_does_not_initialize_the_provider(self):
        os.environ["LLM_PROVIDER"] = "gemini"
        with TemporaryDirectory() as folder:
            source = Path(folder) / "plan.jsonl"
            source.write_text(
                json.dumps(
                    dict(
                        audio_type="sound_effect",
                        description="rain",
                        start_time=0,
                        end_time=1,
                    )
                )
            )
            output = Path(folder) / "output"
            args = [
                "run.py",
                "--plan-only",
                "--plan",
                str(source),
                "--outdir",
                str(output),
            ]
            with mock.patch("sys.argv", args), mock.patch("builtins.print"):
                run.main()
            self.assertTrue((output / "original.jsonl").exists())
        self.http.assert_not_called()

    def test_model_listing_and_redaction(self):
        os.environ.update(GEMINI_MODEL="test", GEMINI_API_KEY="gemini-secret")
        self.http.side_effect = [
            {"data": [{"id": "models/test"}]},
            RuntimeError("HTTP 401 gemini-secret"),
        ]
        llm = PlannerLLM(provider="gemini")
        self.assertIn(llm.model, llm.list_models())
        attempts = []
        with self.assertRaisesRegex(RuntimeError, "HTTP 401") as exc:
            llm.ask("plan", {}, attempts=attempts)
        self.assertNotIn("gemini-secret", str(exc.exception))
        self.assertNotIn("gemini-secret", json.dumps(attempts))
        self.assertEqual(self.http.call_count, 2)
