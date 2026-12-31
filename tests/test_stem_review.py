"""Regression fixtures for the seven fixed-plan runs, without model workers."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.plan import Event
from audiogenie.planning import apply_updates
from audiogenie.review import _target
from audiogenie.search import _condition_effect, search
from audiogenie.tools import Services


class StemReview(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Real serialization/discovery code and a fake transport. Mocking listen()
        # would miss a JSON str vs pathlib.Path bug on the final review.
        self.calls = []
        self.responses = []

        def request(url, data=None, **kwargs):
            self.calls.append(data)
            return {"answer": json.dumps(self.responses.pop(0))}

        http = mock.patch("audiogenie.tools.http", side_effect=request)
        http.start()
        self.addCleanup(http.stop)
        self.services = Services([])
        self.services.listener_urls = ["http://127.0.0.1:8320"]

        def generate(name, args, wav):
            sf.write(wav, np.sin(np.arange(16000) * 0.1) * 0.25, 16000)

        self.services.render = mock.Mock(side_effect=generate)
        self.speech = apply_updates(
            [
                Event(
                    "line",
                    "speech",
                    0,
                    1,
                    "Set behind the bicycle and market.",
                    text="慢点儿。",
                    language="zh",
                    instruction="用温暖的语气，语速自然。",
                )
            ],
            {},
            ["CosyVoice2"],
        )[0]
        self.rating = dict(
            observations="Clear, slightly flat",
            action="retry",
            scores=dict(quality=0.9, alignment=0.9, aesthetics=0.8),
        )
        self.check = dict(
            verdict="usable_delivery", confidence=0.93, evidence="clear voice"
        )

    def test_saved_string_path_and_real_listener_client(self):
        self.responses = [dict(transcript="慢点儿"), self.rating, self.check]
        take = search(self.speech, self.services, self.root, 42, 1, 1)
        self.assertEqual(take["fallback_reason"], "verified_delivery")
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(
            {c["audio"] for c in self.calls}, {str(Path(take["wav"]).resolve())}
        )
        self.assertNotIn("market", self.calls[1]["question"])
        self.assertNotIn("market", self.calls[2]["question"])
        self.responses = [dict(transcript="ok")]
        self.services.listen(take["wav"], "listen")
        self.assertEqual(self.calls[-1]["audio"], self.calls[0]["audio"])

    def test_delivery_marginal_alignment_requires_new_score(self):
        scores = dict(quality=0.9, alignment=0.6, aesthetics=0.7)
        for score, ok in [(0.7, True), (0.6, False), (None, False)]:
            decision = dict(self.check, alignment=score)
            self.responses = [
                dict(transcript="慢点儿"),
                dict(self.rating, scores=scores),
                dict(transcript="错句"),
                self.rating,
                decision,
                decision,
            ]
            take = search(self.speech, self.services, self.root, 42, 1, 2)
            self.assertEqual(take["fallback"], ok)
            self.assertFalse(take["accepted"])
            self.assertEqual(take["nodes"][2]["args"]["instruction"], "用温暖的语气")
            self.assertEqual(take["nodes"][1]["evaluation"]["scores"]["alignment"], 0.6)
            self.assertIn(self.speech.instruction, self.calls[-1]["question"])

    def test_score_ignores_accompanying_effects_and_retry_rewrites(self):
        music = Event(
            "music",
            "music",
            0,
            1,
            "Orchestra to accompany an explosion.",
            model_candidates=["MusicGen"],
            refined_inputs={"MusicGen": {"prompt": "Erhu and drums"}},
        )
        target = _target(music, {"prompt": "new genre"}, 0, 1, False)
        self.assertEqual(target["description"], "Erhu and drums")
        self.responses = [
            self.rating,
            dict(self.check, verdict="usable_stem", alignment=0.8),
        ]
        take = search(music, self.services, self.root, 42, 1, 1)
        self.assertTrue(take["fallback"])
        self.assertEqual(take["fallback_reason"], "verified_stem")
        self.assertNotIn("explosion", self.calls[-1]["question"])

    def test_gap_has_join_context_but_no_free_admission(self):
        gap = apply_updates(
            [Event("rail", "sound_effect", 0, 1, "approaching train")], {}, ["MMAudio"]
        )[0]
        for strict in [True, False]:
            self.calls.clear()
            self.responses = [self.rating, dict(self.check, verdict="reject")]
            take = search(
                gap,
                self.services,
                self.root,
                42,
                1,
                1,
                origin=replace(gap, end_time=10),
                allow_fallback=not strict,
            )
            self.assertIn("continues immediately", self.calls[0]["question"])
            self.assertEqual(len(self.calls), 1 if strict else 2)
            self.assertFalse(take["fallback"])
            self.assertFalse(take["accepted"])

    def test_exclusions_do_not_become_sources(self):
        for prompt in (
            "Rustling leaves before the train's arrival.",
            "Rustling leaves. No trains should be present.",
            "Rustling leaves, and no trains.",
        ):
            args = dict(prompt=prompt, negative_prompt="speech")
            _condition_effect(args)
            self.assertEqual(args["prompt"], "Rustling leaves.")
            self.assertIn("train", args["negative_prompt"])
            self.assertIn("speech", args["negative_prompt"])
        keep = dict(prompt="A clearing with no voices, only wind and leaves.")
        args = dict(keep)
        _condition_effect(args)
        self.assertEqual(args, keep)

    def test_effect_expert_gets_two_misses_but_cannot_score_or_move_the_event(self):
        cue = apply_updates(
            [Event("camp", "sound_effect", 0, 1, "Fire and metal")], {}, ["MMAudio"]
        )[0]
        miss = dict(
            self.rating,
            revised_prompt="Metal beside a roaring fire",
            scores=dict(quality=0.8, alignment=0.3, aesthetics=0.8),
        )
        expert = mock.Mock()
        for proposal, expected in [
            (
                dict(
                    prompt="Crackling logs with rattling steel",
                    duration=8,
                    video="ignored.mp4",
                    action="accept",
                ),
                "Crackling logs with rattling steel",
            ),
            ({"prompt": "Clear, slightly flat"}, miss["revised_prompt"]),
            (RuntimeError("unavailable"), miss["revised_prompt"]),
        ]:
            with self.subTest(proposal=proposal):
                expert.reset_mock()
                expert.ask.side_effect = [proposal]
                self.services.render.reset_mock()
                self.responses = [miss, miss, miss]
                take = search(cue, self.services, self.root, 11, 1, 3, expert=expert)
                self.assertFalse(take["accepted"])
                self.assertFalse(take["fallback"])
                self.assertEqual(self.services.render.call_count, 3)
                expert.ask.assert_called_once()
                packet = expert.ask.call_args.args[1]
                self.assertEqual(len(packet["previous"]), 2)
                last = take["nodes"][-1]
                self.assertEqual(
                    last["args"], dict(prompt=expected, duration=1, seed=13)
                )
                self.assertEqual(
                    last["expert_revision"]["applied"],
                    isinstance(proposal, dict) and "duration" in proposal,
                )
                self.assertIn("Fire and metal", self.calls[-1]["question"])
                self.assertNotIn("Crackling logs", self.calls[-1]["question"])
