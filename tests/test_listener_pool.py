"""Single listener compatibility, local Omni replicas and planner routing."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Barrier
from unittest import TestCase, mock
from urllib.error import HTTPError

from audiogenie.sound_effect import listen_events
from audiogenie.review import _scores, ask_audio
from audiogenie.tools import REVIEW_RETRY, Services, PlannerLLM, discover, endpoint


URLS = [f"http://127.0.0.1:{port}" for port in (8320, 8321, 8322)]
AUDIO = Path("test.wav")


class DeployedListener(TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"AG_LISTENER_URLS": URLS[0]}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.requests = []
        self.replies = []
        transport = mock.patch(
            "audiogenie.tools.request.urlopen", side_effect=self.open
        )
        transport.start()
        self.addCleanup(transport.stop)

    def open(self, req, **kwargs):
        if req.full_url.endswith("/health"):
            data = dict(model="listener", ready=True, model_type="qwen3_omni_moe")
        else:
            self.requests.append(json.loads(req.data))
            data = self.replies.pop(0)
            if "error" in data:
                raise HTTPError(
                    req.full_url, 500, "error", {}, BytesIO(json.dumps(data).encode())
                )
        return BytesIO(json.dumps(data).encode())

    def test_empty_500_reheard_once_and_role_prefix_preserved_in_trace(self):
        raw = 'Window starts at 0.000s. assistant\n{"sounds":[{"start":0,"end":1,"sound":"two taps"}]}'
        self.replies = [{"error": "Empty audio review"}, {"answer": raw}]
        trace = []
        sounds = listen_events(Services(["listener"]), AUDIO, 2, trace)
        self.assertEqual(sounds[0]["sound"], "two taps")
        first, second = self.requests
        self.assertEqual(first["audio"], second["audio"])
        self.assertNotEqual(first["question"], second["question"])
        self.assertIn("Empty audio review", trace[0]["error"])
        self.assertEqual(trace[1]["answer"], raw)
        self.assertEqual(trace[1]["url"], URLS[0])

    def test_other_500_is_not_retried_or_leaked(self):
        self.replies = [{"error": "internal details"}]
        trace = []
        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            listen_events(Services(["listener"]), AUDIO, 2, trace)
        self.assertEqual(len(self.requests), 1)
        self.assertNotIn("internal details", trace[0]["error"])

    def test_only_an_anchored_assistant_role_is_unwrapped(self):
        for prefix in ("Assistant:\n", "ASSISTANT： ", "assistant\r\n", "Assistant: "):
            raw = "Window starts at 0.000s. " + prefix + '{"sounds":[]}'
            self.replies = [{"answer": raw}]
            trace = []
            self.assertEqual(listen_events(Services(["listener"]), AUDIO, 2, trace), [])
            self.assertEqual(trace[0]["answer"], raw)
        for invalid in (
            'assistantship {"sounds":[]}',
            'Assistant: {"sounds":[]} extra',
        ):
            self.replies = [{"answer": invalid}] * 2
            with self.assertRaisesRegex(ValueError, "Invalid audio review"):
                listen_events(Services(["listener"]), AUDIO, 2, [])

    def test_role_only_is_empty_but_silence_inventory_is_valid(self):
        self.replies = [
            {"answer": "Window starts at 0.000s. assistant\n"},
            {"answer": '{"sounds":[]}'},
        ]
        trace = []
        self.assertEqual(listen_events(Services(["listener"]), AUDIO, 2, trace), [])
        self.assertIn("Empty audio review", trace[0]["error"])
        self.assertEqual(trace[0]["answer"], "Window starts at 0.000s. assistant\n")

    def test_fragment_then_complete_review_after_preamble(self):
        review = {
            "observations": "A sustained tone, without the requested instruments.",
            "scores": {"quality": 0.9, "alignment": 0.3, "aesthetics": 0.7},
            "action": "retry",
        }
        raw = "Window starts at 0.000s. itionally, the reason is clear.\n\n"
        raw += "```json\n" + json.dumps(review) + "\n```"
        self.replies = [{"answer": "Window starts at 0.000s. ent"}, {"answer": raw}]
        trace = []
        result = ask_audio(Services(["listener"]), AUDIO, "listen", _scores, trace)
        self.assertEqual(result, review)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[0]["audio"], self.requests[1]["audio"])
        self.assertEqual(self.requests[1]["question"], "listen" + REVIEW_RETRY)
        self.assertIn("error", trace[0])
        self.assertEqual(trace[1]["answer"], raw)
        self.assertTrue(trace[1]["json_after_preamble"])

    def test_standalone_object_needs_no_retry(self):
        raw = 'Window starts at 0.000s. Assistant: Here is my answer.\n{"sounds":[]}'
        self.replies = [{"answer": raw}]
        trace = []
        self.assertEqual(listen_events(Services(["listener"]), AUDIO, 2, trace), [])
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(trace[0]["answer"], raw)

    def test_never_pick_among_objects_or_accept_fragments(self):
        for raw in (
            'First reply\n{"sounds":[]}\n{"sounds":[]}',
            'First reply\n```json\n{"sounds":[]}\n```\nMore.',
            'First reply\n```json\n{"sounds":[]}',
            'Window starts at 30.000s.\n{"sounds":[]}',
            '[\n{"sounds":[]}',
            'scores:\n{"quality":1,"alignment":1,"aesthetics":1}',
            'First reply\n{"scores":{"quality":1,"quality":0},"sounds":[]}',
            'First reply\n{"value":1e999,"sounds":[]}',
            "ent",
        ):
            with self.subTest(raw=raw):
                self.replies = [{"answer": raw}] * 2
                trace = []
                with self.assertRaisesRegex(ValueError, "Invalid audio review"):
                    listen_events(Services(["listener"]), AUDIO, 2, trace)
                self.assertEqual(len(trace), 2)
                self.assertEqual([r["answer"] for r in trace], [raw] * 2)
                self.assertTrue(all("error" in r for r in trace))


class ReplicaPool(TestCase):
    def setUp(self):
        self.state = {
            u: dict(
                model="listener",
                ready=True,
                model_type="qwen3_omni_moe",
                model_name=f"replica-{i}",
            )
            for i, u in enumerate(URLS)
        }
        self.posted = []
        self.answers = {}
        self.env = {
            "AG_LISTENER_URLS": ",".join(URLS),
            "AG_LISTENER_URL": "http://127.0.0.1:8999",
        }
        for patcher in (
            mock.patch.dict(os.environ, self.env, clear=True),
            mock.patch("audiogenie.tools.os.getpid", return_value=300),
            mock.patch("audiogenie.tools.http", side_effect=self.send),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def send(self, url, data=None, **kwargs):
        base, route = url.rsplit("/", 1)
        if route == "health":
            response = self.state.get(base, RuntimeError("offline"))
        else:
            self.assertEqual(route, "listen")
            self.posted.append((base, data))
            response = self.answers.get(base, {"answer": base})
        if isinstance(response, Exception):
            raise response
        return response

    def test_round_robin_and_identity(self):
        os.environ["AG_LISTENER_URLS"] = " , ".join([URLS[0] + "/", *URLS])
        self.assertEqual(endpoint("listener"), URLS[0])
        services = Services(["listener"])
        self.assertEqual(services.listener_urls, URLS)
        for i in [0, 1, 2, 0]:
            self.assertEqual(services.listen(AUDIO, "judge"), URLS[i])
            self.assertEqual(
                services.listener_info,
                dict(
                    url=URLS[i], model_name=f"replica-{i}", model_type="qwen3_omni_moe"
                ),
            )
        self.assertEqual(services.candidates("listen"), ["listener"])

    def test_offset_clients(self):
        with mock.patch("audiogenie.tools.os.getpid", return_value=301):
            self.assertEqual(Services(["listener"]).listen(AUDIO, "judge"), URLS[1])

    def test_no_legacy_or_text_fallback_on_empty_pool(self):
        self.state[URLS[0]]["model_type"] = "qwen2_5_omni"
        self.state[URLS[1]]["model"] = "llm"
        self.state[URLS[2]].pop("model_type")
        services = Services(["listener"])
        self.assertNotIn("listener", services.available)
        self.assertEqual(services.listener_urls, [])
        with self.assertRaisesRegex(RuntimeError, "Qwen3-Omni"):
            services.listen(AUDIO, "judge")
        self.assertFalse(self.posted)

    def test_unhealthy_skipped_and_music_discovery_preserved(self):
        self.state[URLS[0]]["ready"] = False
        self.state[URLS[1]] = OSError("stopped")
        self.state[endpoint("InspireMusic")] = dict(model="InspireMusic", ready=True)
        services = discover("auto", ["listener"])
        self.assertEqual(services.candidates("music"), ["InspireMusic"])
        self.assertEqual(services.listener_urls, URLS[2:])
        self.assertEqual(services.available["listener"], URLS[2])
        self.assertEqual(services.listen(AUDIO, "judge"), URLS[2])

    def test_health_rechecked_on_reused_port(self):
        services = Services(["listener"])
        self.state[URLS[0]]["model_type"] = "qwen2_5_omni"
        self.assertEqual(services.listen(AUDIO, "judge"), URLS[1])
        self.assertEqual([url for url, _ in self.posted], URLS[1:2])

    def test_retry_same_request_and_record_actual_winner(self):
        self.answers[URLS[0]] = RuntimeError("stopped")
        self.answers[URLS[1]] = {"answer": "  "}
        services = Services(["listener"])
        self.assertEqual(services.listen(AUDIO, "judge"), URLS[2])
        self.assertEqual(
            self.posted,
            [(url, dict(audio=str(AUDIO.resolve()), question="judge")) for url in URLS],
        )
        self.assertEqual(services.listener_info["url"], URLS[2])
        self.assertEqual(services.listener_info["model_name"], "replica-2")

    def test_all_failed_bounded_and_no_stale_identity(self):
        self.answers = dict.fromkeys(URLS, RuntimeError("offline"))
        services = Services(["listener"])
        with self.assertRaisesRegex(RuntimeError, "All Qwen3-Omni replicas failed"):
            services.listen(AUDIO, "judge")
        self.assertEqual([url for url, _ in self.posted], URLS)
        self.assertEqual(services.listener_info, {})

    def test_concurrent_identity_belongs_to_requesting_thread(self):
        services = Services(["listener"])
        ready = Barrier(3)

        def run(i):
            answer = services.listen(AUDIO, str(i))
            ready.wait(timeout=5)
            return answer, services.listener_info["url"]

        with ThreadPoolExecutor(max_workers=3) as executor:
            self.assertCountEqual(
                list(executor.map(run, range(3))), [(u, u) for u in URLS]
            )

    def test_pool_rejects_nonlocal_or_malformed_member_before_discovery(self):
        for bad in (
            "",
            URLS[0] + ",https://example.org",
            URLS[0] + ",http://localhost:0",
            URLS[1] + "/path",
            "http://user@localhost:8320",
        ):
            with (
                self.subTest(bad=bad),
                mock.patch.dict(os.environ, AG_LISTENER_URLS=bad),
            ):
                with self.assertRaises(ValueError):
                    Services(["listener"])

    def test_single_listener_still_works(self):
        del os.environ["AG_LISTENER_URLS"]
        os.environ["AG_LISTENER_URL"] = URLS[1] + "/"
        self.state[URLS[1]]["model_type"] = "qwen2_5_omni"
        services = Services(["listener"])
        self.assertEqual(services.listener_urls, URLS[1:2])
        self.assertEqual(services.listen(AUDIO, "judge"), URLS[1])
        self.assertEqual(services.listener_info["model_type"], "qwen2_5_omni")

    def test_default_llm_discovery_and_custom_endpoints(self):
        with mock.patch(
            "audiogenie.tools.http", return_value={"data": [{"id": "Qwen3.8-27B"}]}
        ) as http:
            llm = PlannerLLM()
            self.assertEqual(llm.model, "Qwen3.8-27B")
            self.assertEqual(http.call_args.args[0], "http://127.0.0.1:8002/v1/models")
        os.environ["LLM_BASE_URL"] = "http://localhost:8100/v1/"
        self.assertEqual(PlannerLLM(model="custom").url, "http://localhost:8100/v1")
        self.assertEqual(
            PlannerLLM("http://localhost:8200/v1/", "custom").url,
            "http://localhost:8200/v1",
        )
