"""Regression coverage for timing and ambience decisions, without model workers."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie import media
from audiogenie.dynamics import pass_anchor
from audiogenie.plan import Event
from audiogenie.search import _effect_revision, search


def rating(alignment=0.9, action="accept", **extra):
    return json.dumps(
        dict(
            observations="Steady loudness throughout.",
            scores=dict(quality=0.9, aesthetics=0.9, alignment=alignment),
            action=action,
            **extra,
        )
    )


def effect(description, duration, start=0):
    return Event(
        "fx",
        "sound_effect",
        start,
        start + duration,
        description,
        volume_db=-18,
        model_candidates=["MMAudio"],
        refined_inputs={"MMAudio": {"prompt": description}},
    )


class TestEffectTiming(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.service = mock.Mock()
        self.service.candidates.return_value = ["AudioSR"]
        self.service.render.side_effect = self.render
        self.expert = mock.Mock()
        self.expert.ask.return_value = {
            "layers": ["Wind rustling leaves.", "Faint bird calls."]
        }
        self.bed = effect("Quiet ambient wind and distant birds, fading out.", 12)

    @staticmethod
    def render(name, args, path):
        sr = 8000
        y = np.random.default_rng(args["seed"]).uniform(
            -0.05, 0.05, round(sr * args["duration"])
        )
        if "freewheel" in args.get("prompt", ""):
            y[8 * sr :] *= 5
        if "passing" in args.get("prompt", ""):
            y[-sr:] *= 2
        sf.write(path, y, sr, subtype="FLOAT")

    def take(self, event, ratings, *, siblings=3, **kwargs):
        self.service.listen.side_effect = ratings
        return search(
            event,
            self.service,
            self.root,
            41,
            3,
            siblings,
            expert=self.expert,
            **kwargs,
        )

    def test_denoise_flushes_without_moving_attacks_or_truncating_tails(self):
        for sr in (44100, 48000):
            x = np.zeros((sr // 10, 2))
            x[sr // 100, 0] = 0.75
            x[-sr // 100, 1] = 0.75
            src, dst = self.root / "in.wav", self.root / "out.wav"
            sf.write(src, x, sr, subtype="FLOAT")
            media.process(src, "denoise", dst)
            y, rate = sf.read(dst)
            self.assertEqual((len(y), rate), (4800, 48000))
            np.testing.assert_allclose(np.abs(y).argmax(axis=0), [480, 4320], atol=1)
            self.assertGreater(np.abs(y).max(axis=0).min(), 0.1)

    def test_internal_gap_uses_video_time_first_and_skips_repairs(self):
        goal = effect("Continuous chewing.", 0.1, 5.9)
        prior = replace(goal, start_time=0.5, end_time=11.5)
        window = mock.Mock()
        window.guided.return_value = (
            dict(duration=6, video="shot.mp4", seed=41, prompt="Chewing."),
            5.9,
        )
        take = self.take(
            goal,
            [rating(action="denoise"), rating()],
            origin=prior,
            retry_window=window,
        )
        self.assertTrue(take["accepted"])
        _, one, two = take["nodes"]
        self.assertEqual((one["fit"]["fit"], one["fit"]["offset"]), ("video_crop", 5.9))
        self.assertEqual(one["fit"]["duration"], 0.1)
        self.assertNotIn("video", two["args"])
        self.assertEqual(two["parent"], 0)
        self.assertIn(
            '"actions": ["accept", "retry"]', self.service.listen.call_args.args[1]
        )

    def test_internal_gap_rejects_a_short_high_scoring_clip(self):
        self.service.render.side_effect = lambda name, args, w: self.render(
            name, dict(args, duration=0.075), w
        )
        e = effect("Chewing", 0.1, 5.9)
        bad = self.take(
            e, [rating()], siblings=1, origin=replace(e, start_time=0, end_time=7)
        )
        self.assertIn("short_gap_underfill", bad["issues"])
        self.assertFalse(bad["accepted"] or bad["fallback"])

    def test_flat_prefix_keeps_original_timing_and_needs_another_review(self):
        e = effect("An engine grows louder.", 4.5, 0.5)
        origin = replace(e, end_time=10)
        result = self.take(e, [rating(0.3, "retry"), rating()], origin=origin)
        self.assertEqual(result["motion"], "rise")
        self.assertEqual(self.service.render.call_count, 1)
        node = result["nodes"][2]
        self.assertEqual(node["parent"], 1)
        self.assertGreater(node["args"]["after_delta_db"], 15)
        self.assertEqual(media.validate_wav(result["wav"]), 4.5)
        bad = self.take(
            e, [rating(0.3, "retry"), rating(0.9, "retry")], origin=origin, siblings=1
        )
        self.assertFalse(bad["accepted"] or bad["fallback"])

    def test_timed_pass_converts_scene_to_local_time_and_checks_decay(self):
        e = effect("Bicycle approaching and passing (around 00:09) then fades.", 6, 7)
        self.assertEqual(pass_anchor(e), 2)
        for text in (
            "passing at 00:09",
            "approaching and passing then fades at 00:02",
            "approaching and passing 00:09 then fades at 00:12",
        ):
            self.assertIsNone(pass_anchor(replace(e, description=text)))
        result = self.take(e, [rating(), rating()])
        self.assertEqual(result["motion"], "pass")
        self.assertEqual(
            result["nodes"][1]["evaluation"]["issues"], ["missing_pass_decay"]
        )
        self.assertIn(
            "around 2 seconds in this clip", self.service.listen.call_args.args[1]
        )
        y, sr = sf.read(result["wav"])
        self.assertLess(y[-sr // 2 :].std(), y[2 * sr : 2 * sr + sr // 2].std() * 0.5)

    def test_jump_at_text_join_is_rechecked_except_if_intentional(self):
        e = effect("Subtle continuous freewheel.", 15)
        take = self.take(e, [rating(), rating(continuous_texture=True)])
        self.assertEqual(
            take["nodes"][1]["evaluation"]["issues"], ["texture_level_jump"]
        )
        self.assertEqual(take["nodes"][2]["action"], "sustain")
        self.assertTrue(take["accepted"])
        loud = self.take(
            replace(e, description="Soft freewheel then suddenly louder."), [rating()]
        )
        self.assertEqual(loud["node"], 1)

    def test_two_layer_plan_spends_the_last_two_generation_slots(self):
        result = self.take(
            self.bed, [rating(0.3, "retry"), rating(continuous_texture=True)]
        )
        self.assertTrue(result["accepted"])
        _, _, node = result["nodes"]
        self.assertEqual(node["action"], "layers")
        self.assertEqual(self.service.listen.call_count, 2)
        self.assertEqual(
            [c.args[1]["seed"] for c in self.service.render.call_args_list],
            [41, 42, 43],
        )
        self.assertEqual(
            [c.args[1]["duration"] for c in self.service.render.call_args_list],
            [12, 8, 8],
        )
        self.assertEqual(len(node["layer_plan"]["layers"]), 2)
        self.assertEqual(self.service.listen.call_args.args[0], Path(result["wav"]))
        self.assertIn(self.bed.description, self.service.listen.call_args.args[1])
        samples, sr = sf.read(result["wav"])
        self.assertEqual(len(samples), sr * 12)
        self.assertEqual(samples[-1], 0)

    def test_approved_but_flat_take_still_needs_motion_review(self):
        event = effect("A rumble steadily crescendos in volume.", 4.5, 0.5)
        original = replace(event, start_time=0.5, end_time=10)
        take = self.take(event, [rating(), rating()], origin=original)
        self.assertEqual(take["motion"], "rise")
        self.assertEqual(take["nodes"][1]["evaluation"]["issues"], ["flat_motion"])
        self.assertEqual(self.service.render.call_count, 1)
        self.assertEqual(self.service.listen.call_count, 2)
        self.assertGreater(take["nodes"][2]["args"]["after_delta_db"], 14)
        # A pitch cue alone has no explicit loudness goal.
        take = self.take(
            effect("An approaching engine with increasing pitch.", 4), [rating()]
        )
        self.assertEqual(take["node"], 1)

    def test_layer_expert_only_sees_the_goal_and_can_reconsider_empty_output(self):
        self.expert.ask.side_effect = [
            {"layers": []},
            {"layers": ["Wind in leaves", "Scattered chirps"]},
        ]
        take = self.take(
            self.bed, [rating(0.2, "retry"), rating(continuous_texture=True)]
        )
        self.assertTrue(take["accepted"])
        plan = take["nodes"][-1]["layer_plan"]
        self.assertTrue(plan["applied"])
        self.assertEqual(plan["response"]["layers"], [])
        self.assertEqual(len(plan["self_review"]["response"]["layers"]), 2)
        self.assertEqual(self.service.render.call_count, 3)
        for call in self.expert.ask.call_args_list:
            self.assertEqual(call.args[1], {"approved_cue": self.bed.description})

    def test_prefix_repair_discards_loud_intrusion_and_requires_full_review(self):
        def render(name, args, path):
            self.render(name, args, path)
            y, sr = sf.read(path)
            y[5 * sr :] = 0.25
            sf.write(path, y, sr, subtype="FLOAT")

        self.service.render.side_effect = render
        miss = json.loads(rating(0.4, "retry"))
        miss["scores"]["quality"] = 0.6
        for approved in [True, False]:
            take = self.take(
                self.bed,
                [json.dumps(miss), rating(continuous_texture=approved)],
                siblings=1,
            )
            self.assertEqual(take["accepted"], approved)
            self.assertFalse(take.get("fallback"))
            child = take["nodes"][2]
            self.assertEqual(child["action"], "sustain")
            self.assertLess(child["args"]["prefix_seconds"], 5)
            y, sr = sf.read(child["wav"])
            self.assertLess(np.abs(y).max(), 0.1)
            self.assertEqual(len(y), sr * 12)

    def test_no_fallback_or_extra_budget_for_unverified_layers(self):
        result = self.take(self.bed, [rating(0.1, "retry"), rating()])
        self.assertFalse(result["accepted"] or result["fallback"])
        self.assertIn("unconfirmed_texture", result["issues"])
        self.assertEqual(self.service.render.call_count, 3)
        self.service.render.reset_mock()

        def render(name, args, path):
            if args["seed"] == 43:
                raise ValueError("missing detail")
            self.render(name, args, path)

        self.service.render.side_effect = render
        result = self.take(self.bed, [rating(0.1, "retry")])
        self.assertFalse(result["accepted"] or result["fallback"])
        self.assertEqual(self.service.render.call_count, 3)
        self.assertEqual(result["nodes"][-1]["error"], "missing detail")

    def test_invalid_plan_keeps_both_original_retries(self):
        for answer in (
            {"layers": []},
            {"layers": ["wind", "Wind!"]},
            ValueError("offline"),
        ):
            self.expert.ask.side_effect = [answer]
            take = self.take(
                self.bed,
                [
                    rating(0.3, "retry", revised_prompt="Wind rustling leaves."),
                    rating(0.2, "retry", revised_prompt="Wind and chirps."),
                    rating(),
                ],
            )
            self.assertFalse(take["nodes"][2]["layer_plan"]["applied"])
            self.assertEqual(
                take["nodes"][2]["args"]["prompt"], "Wind rustling leaves."
            )
            self.assertEqual(take["nodes"][3]["args"]["seed"], 43)
        self.expert.reset_mock()
        self.take(self.bed, [rating(0.1, "retry"), rating()], siblings=2)
        self.take(self.bed, [rating(0.1, "retry"), rating()], origin=self.bed)
        self.expert.ask.assert_not_called()

    def test_review_format_is_not_a_sound_source(self):
        e = effect("A layered mix of impacts and grunts.", 4)
        appended = " The sound should be dynamic, with multiple overlapping effects and no single dominant sound. The recording should be in mono, with no stereo panning, and should last for 4 seconds."
        self.assertEqual(
            _effect_revision(e, e.description + appended), (e.description, None)
        )
        note = " The sound should be dynamic and multi-layered, with clear separation between different effects and no distortion or clipping."
        self.assertEqual(
            _effect_revision(e, e.description + note), (e.description, None)
        )
        extra = e.description + " The sound should be dynamic, with two sharp impacts."
        self.assertEqual(_effect_revision(e, extra), (extra, None))
        mixed = "A whistle. The recording should be in mono, capturing the motion of the train."
        self.assertEqual(_effect_revision(e, mixed), (mixed, None))
        lofi = "A low-fidelity, mono recording of a crowd."
        self.assertIsNone(_effect_revision(e, lofi)[0])
        self.assertEqual(_effect_revision(effect("Lo-fi radio", 4), lofi), (lofi, None))
