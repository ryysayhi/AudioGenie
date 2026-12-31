"""Regression tests using synthetic takes and simulated listener feedback."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie import media
from audiogenie.plan import Event
from audiogenie.planning import apply_updates
from audiogenie.review import _target, clipping_info, signal_issues
from audiogenie.search import search


def rating(alignment=0.5, **fields):
    return json.dumps(
        dict(
            observations="An even opening followed by a change of source.",
            scores=dict(
                quality=0.9,
                alignment=alignment,
                aesthetics=0.6 if alignment < 0.7 else 0.9,
            ),
            action="retry" if alignment < 0.7 else "accept",
            **fields,
        )
    )


class ResidualRepairs(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.service = mock.Mock()
        self.service.candidates.return_value = []
        self.service.render.side_effect = self.render
        self.bed = apply_updates(
            [
                Event(
                    "bed",
                    "sound_effect",
                    0,
                    15,
                    "Gentle wind, fading out.",
                    volume_db=-17,
                )
            ],
            {},
            ["MMAudio"],
        )[0]
        self.line = apply_updates(
            [
                Event(
                    "line",
                    "speech",
                    0,
                    3,
                    "Male voice",
                    text="请把窗户打开吧！",
                    instruction="沿用相同男声，语速稍微放慢，结尾带一点笑意。",
                    speaker="narrator",
                )
            ],
            {},
            ["CosyVoice2"],
        )[0]
        self.exact = json.dumps({"transcript": "请把窗户打开吧"})
        self.approve = dict(
            verdict="usable_delivery",
            confidence=0.96,
            alignment=0.8,
            aesthetics=0.7,
            role_and_words_match=True,
            evidence="Every word is clear in the male voice.",
        )

    @staticmethod
    def render(name, args, wav):
        rate = 8000
        wave = np.random.default_rng(args["seed"]).uniform(
            -0.2, 0.2, round(rate * args["duration"])
        )
        wave[8 * rate :] = 0.75
        sf.write(wav, wave, rate, subtype="FLOAT")

    def test_background_scope_keeps_the_original_approved_cue(self):
        target = _target(self.bed, {"prompt": "Wrong retry"}, 0, 15, False)
        self.assertEqual(target["isolated_layer"], self.bed.description)
        self.assertNotIn("Wrong retry", str(target))
        self.assertNotIn("isolated_layer", _target(self.line, {}, 0, 2, False))

    def test_long_texture_needs_full_review_and_one_child(self):
        self.service.listen.side_effect = [
            rating(),
            rating(0.8, continuous_texture=True),
        ]
        take = search(self.bed, self.service, self.path, 42, 2, 3)
        self.assertTrue(take["accepted"])
        self.assertEqual(self.service.render.call_count, 1)
        _, parent, child = take["nodes"]
        self.assertEqual(
            (child["type"], child["parent"], child["action"]),
            ("refinement", 1, "sustain"),
        )
        self.assertTrue(child["args"]["fade_out"])
        self.assertIn("continuous_texture", self.service.listen.call_args.args[1])
        self.assertEqual(self.service.listen.call_args.args[0], Path(take["wav"]))
        samples, sr = sf.read(take["wav"])
        self.assertEqual(len(samples), 15 * sr)
        self.assertEqual(samples[-1], 0)
        self.assertLess(np.abs(samples).max(), 0.3)
        self.assertTrue((sf.read(parent["wav"])[0][8 * sr :] == 0.75).all())

    def test_bad_texture_cannot_fall_back_or_consume_sibling(self):
        for answer in (
            rating(0.9),
            rating(0.9, continuous_texture="true"),
            rating(0.9, continuous_texture=False),
            rating(0.6, continuous_texture=True),
        ):
            self.service.listen.side_effect = [
                rating(revised_prompt="gentle breeze"),
                answer,
                rating(),
            ]
            take = search(self.bed, self.service, self.path, 42, 3, 2)
            self.assertFalse(take["accepted"] or take["fallback"])
            self.assertEqual(
                [n["type"] for n in take["nodes"][1:]],
                ["generation", "refinement", "generation"],
            )
            self.assertEqual(take["nodes"][3]["args"]["prompt"], "gentle breeze")
            self.assertEqual(take["nodes"][3]["args"]["seed"], 43)

    def test_duration_gain_gap_quality_and_depth_guard_texture(self):
        for event, depth, origin, score in [
            (replace(self.bed, end_time=8), 2, None, 0.5),
            (replace(self.bed, end_time=18), 2, None, 0.5),
            (replace(self.bed, volume_db=-3), 2, None, 0.5),
            (self.bed, 2, self.bed, 0.5),
            (self.bed, 1, None, 0.5),
            (self.bed, 2, None, 0),
            (self.bed, 2, None, 0.3),
        ]:
            self.service.listen.side_effect = [rating(score)]
            take = search(event, self.service, self.path, 42, depth, 1, origin=origin)
            self.assertEqual(len(take["nodes"]), 2)

    def test_new_supervisor_cue_is_preserved_on_last_branch(self):
        expert = mock.Mock()
        self.service.listen.side_effect = [
            rating(revised_prompt="A single clank"),
            rating(revised_prompt="Multiple overlapping metallic swishes"),
            rating(0.8),
        ]
        take = search(
            replace(self.bed, end_time=2),
            self.service,
            self.path,
            57,
            1,
            3,
            expert=expert,
        )
        self.assertTrue(take["accepted"])
        expert.ask.assert_not_called()
        self.assertEqual(
            take["nodes"][3]["args"],
            dict(
                duration=2,
                seed=59,
                prompt="Multiple overlapping metallic swishes",
            ),
        )

    def test_repeated_exact_speech_only_reconsidered_with_new_scores(self):
        target = _target(self.line, {}, 0, 2, False)
        self.assertEqual(target["maximum_seconds"], 3)
        self.assertNotIn("requested_seconds", target)
        for changes, ok in [
            ({}, True),
            ({"confidence": 0.79}, False),
            ({"alignment": 0.69}, False),
            ({"aesthetics": 0.6}, False),
            ({"role_and_words_match": False}, False),
            ({"verdict": "reject"}, False),
        ]:
            check = json.dumps({**self.approve, **changes})
            self.service.listen.side_effect = [
                self.exact,
                rating(),
                json.dumps({"transcript": "结尾带一点笑意"}),
                rating(0.99),
                self.exact,
                rating(),
                check,
                check,
            ]
            take = search(self.line, self.service, self.path, 48, 2, 3)
            self.assertEqual(take["fallback"], ok)
            self.assertFalse(take["accepted"])
            self.assertEqual(take["nodes"][2]["args"]["instruction"], "语速稍微放慢")
            self.assertIn(
                "spoken_instruction", take["nodes"][2]["evaluation"]["issues"]
            )
            self.assertIn("delivery_check", take["nodes"][1])
            self.assertNotIn("delivery_check", take["nodes"][2])
            if ok:
                self.assertEqual(take["node"], 1)
                self.assertEqual(take["scores"]["alignment"], 0.5)
                self.assertEqual(take["fallback_reason"], "verified_delivery")

    def test_one_clean_reading_or_strict_never_enables_recovery(self):
        for second, enabled in [
            (self.exact, False),
            (json.dumps({"transcript": "请把窗户关上吧"}), True),
        ]:
            self.service.listen.reset_mock()
            self.service.listen.side_effect = [self.exact, rating(), second, rating()]
            take = search(
                self.line, self.service, self.path, 0, 1, 2, allow_fallback=enabled
            )
            self.assertFalse(take["accepted"] or take["fallback"])
            self.assertEqual(self.service.listen.call_count, 4)

    def test_lone_low_energy_click_cannot_pass_as_foreground_combo(self):
        clip = self.path / "short.wav"
        event = replace(self.bed, end_time=0.7, volume_db=-5)
        x = np.zeros(7000)
        x[999:1001] = 0.028
        sf.write(clip, x, 10000)
        info = media.signal_info(clip) | clipping_info(clip)
        self.assertGreater(info["peak_dbfs"], -36)
        self.assertIn("weak_foreground", signal_issues(event, info))
        self.assertNotIn(
            "weak_foreground", signal_issues(replace(event, volume_db=-24), info)
        )
        self.assertNotIn(
            "weak_foreground", signal_issues(replace(event, end_time=0.1), info)
        )
        x[999:1001] = 0.13
        sf.write(clip, x, 10000)
        info = media.signal_info(clip) | clipping_info(clip)
        self.assertNotIn("weak_foreground", signal_issues(event, info))
