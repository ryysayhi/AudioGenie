"""Regression coverage for the observed multi-agent run failures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.pipeline import AudioGenieSystem
from audiogenie.plan import Event, Plan, write_events
from audiogenie.planning import refine
from audiogenie.review import clipping_info, local_description, speech_check
from audiogenie.search import search
from audiogenie.tools import discover


def answer(action="accept", **overrides):
    scores = dict(quality=0.94, alignment=0.93, aesthetics=0.82)
    scores.update(overrides)
    return json.dumps(
        dict(
            action=action,
            observations="piano arpeggios and soft strings",
            scores=scores,
            revised_prompt="delicate piano, intimate studio instrumental",
        )
    )


def generate(_, args, wav):
    sf.write(wav, np.sin(np.arange(16000) * 0.1) * 0.3, 16000)


class PaperFlow(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.services = mock.Mock(available={"listener", "MusicGen", "InspireMusic"})
        self.services.render.side_effect = generate
        self.services.candidates.side_effect = (
            lambda k: ["MusicGen", "InspireMusic"] if k == "music" else []
        )
        self.music = Event(
            "music_cue",
            "music",
            0,
            1,
            "piano",
            model_candidates=["MusicGen", "InspireMusic"],
            refined_inputs={
                "MusicGen": {"prompt": "minimal piano"},
                "InspireMusic": {"prompt": "strings and piano"},
            },
        )

    def test_high_scores_retry_never_overwrite_sibling_tool_prompt(self):
        self.services.listen.side_effect = [answer("retry"), answer("retry"), answer()]
        take = search(self.music, self.services, self.root, 42, 2, 3)
        calls = [
            (c.args[0], c.args[1]["prompt"])
            for c in self.services.render.call_args_list
        ]
        self.assertEqual(
            calls,
            [
                ("MusicGen", "minimal piano"),
                ("InspireMusic", "strings and piano"),
                ("MusicGen", "delicate piano, intimate studio instrumental"),
            ],
        )
        self.assertTrue(take["accepted"])
        self.assertIn("reviewer_retry", take["nodes"][1]["evaluation"]["issues"])

    def test_budget_exhaustion_distinguishes_fallback_from_failure(self):
        for idx, (strict, response, fallback) in enumerate(
            [
                (False, answer(quality=0.65), True),
                (True, answer(quality=0.65), False),
                (False, answer("retry"), False),
                (False, answer(alignment=0.2), False),
                (False, answer(aesthetics=0.4), False),
            ]
        ):
            folder = self.root / str(idx)
            self.services.listen.return_value = response
            ref = self.root / "plan.jsonl"
            write_events(ref, [self.music])
            llm = mock.Mock()
            llm.ask.return_value = {}
            result = AudioGenieSystem(llm, self.services, folder).run(
                plan=ref, max_siblings=1, allow_fallback=not strict
            )
            self.assertEqual(bool(result["fallback"]), fallback)
            self.assertEqual(bool(result["mixed"]), fallback)
            self.assertEqual(result["status"], "partial" if fallback else "failed")

    def test_missing_speech_and_removed_absolute_clocks(self):
        self.assertEqual(
            speech_check(
                "下午好。你带了什么？我带了两份手写的菜单。",
                "",
                "下午好你带了什么我带了两个收件的名单",
            ),
            "script_mismatch",
        )
        self.assertIsNone(speech_check("你好，世界。", "", "你好世界"))
        text = local_description(
            "At 00:05, peak around 00:06.5 (0:07-0:10). At 2.2s sustain for 2 seconds."
        )
        self.assertNotIn(":", text)
        self.assertNotIn("2.2", text)
        self.assertIn("2 seconds", text)

    def test_same_sign_flat_tops_ignore_long_gaps_and_alternating_peaks(self):
        for clipped in (False, True):
            wav = self.root / "sound.wav"
            samples = np.zeros(16000)
            samples[::500] = 1
            samples[200:240] = 1 if clipped else np.tile([1, -1], 20)
            sf.write(wav, samples, 16000)
            info = clipping_info(wav)
            self.assertEqual(info["clipping_risk"], clipped)
            self.assertEqual(info["flat_top_frames"], 40 if clipped else 1)

    def test_bounded_split_and_later_expert_observes_applied_gains(self):
        llm = mock.Mock()

        def respond(role, data):
            if "Specialize" in role and len(data["events"]) > 1:
                raise json.JSONDecodeError("missing colon", "{}", 0)
            if "adjust only" in role:
                return {"updates": [{"id": "wind", "volume_db": -89}]}
            return {}

        llm.ask.side_effect = respond
        events = [
            Event("wind", "sound_effect", 0, 1, "wind"),
            Event("door", "sound_effect", 0, 1, "door"),
            self.music,
        ]
        self.services.candidates.side_effect = {
            "sound_effect": ["MMAudio"],
            "music": ["MusicGen"],
        }.__getitem__
        trace = []
        plan = refine(llm, self.services, Plan(events, ""), {}, trace=trace)
        self.assertEqual(trace[0]["status"], "recovered")
        self.assertEqual(trace[0]["retried_individually"], ["wind", "door"])
        self.assertEqual(trace[-1]["request"]["data"]["events"][0]["volume_db"], -9)
        self.assertEqual([e.id for e in plan.events], ["wind", "door", "music_cue"])

    def test_auto_primary_offline_fallback_and_explicit_pair(self):
        def health(name, url, **_):
            return {"ready": True} if name != "MusicGen" else None

        with mock.patch("audiogenie.tools._healthy", side_effect=health):
            self.assertEqual(discover().candidates("music"), ["InspireMusic"])
        with mock.patch("audiogenie.tools._healthy", return_value={"ready": True}):
            self.assertEqual(discover().candidates("music"), ["MusicGen"])
            self.assertEqual(
                discover("both").candidates("music"), ["MusicGen", "InspireMusic"]
            )

    def test_parallel_search_preserves_order_and_seed(self):
        import threading

        barrier = threading.Barrier(3, timeout=10)

        def fake_search(event, services, folder, seed, *args, **kwargs):
            barrier.wait()
            return dict(wav=event.id, seed=seed, accepted=True)

        events = [Event(str(i), "music", i, i + 1, "piano") for i in range(3)]
        write_events(self.root / "input.jsonl", events)
        self.services.listener_urls = ["a", "b", "c"]
        planner = mock.Mock()
        planner.ask.return_value = {}
        with (
            mock.patch("audiogenie.pipeline.search", side_effect=fake_search),
            mock.patch("audiogenie.pipeline.media.mix", return_value={}),
        ):
            AudioGenieSystem(planner, self.services, self.root).run(
                plan=self.root / "input.jsonl"
            )
        output = json.loads((self.root / "stage3_output.json").read_text())
        self.assertEqual(
            [(k, v["seed"]) for k, v in output["results"].items()],
            [("0", 42), ("1", 45), ("2", 48)],
        )
