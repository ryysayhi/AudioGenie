"""Search-budget and listening-scope checks for isolated effects."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie import ambience, media, review
from audiogenie.dynamics import timing_issue
from audiogenie.plan import Event
from audiogenie.review import _target, brief_sequence, ordered_actions
from audiogenie.search import _effect_revision, search
from audiogenie.sound_effect import VideoWindow
from audiogenie.tools import PlannerLLM


def effect(description, duration, prompt=None):
    return Event(
        "fx",
        "sound_effect",
        0,
        duration,
        description,
        volume_db=-18,
        model_candidates=["MMAudio"],
        refined_inputs={"MMAudio": {"prompt": prompt or description}},
    )


def verdict(alignment, action="retry", *, quality=0.9, **fields):
    return json.dumps(
        dict(
            observations="Rain patter.",
            scores=dict(alignment=alignment, quality=quality, aesthetics=0.9),
            action=action,
            **fields,
        )
    )


def planner_reply(body, finish="stop"):
    return {"choices": [{"message": {"content": body}, "finish_reason": finish}]}


class EffectRetries(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.services = mock.Mock()
        self.services.candidates.return_value = []
        self.services.render.side_effect = self.render
        self.expert = mock.Mock()
        self.expert.ask.return_value = {
            "layers": ["Steady rainfall.", "Distant chimes."]
        }
        self.bed = effect("Rain mixed with distant chimes.", 12)

    @staticmethod
    def render(name, args, path):
        samples = np.random.default_rng(args["seed"]).uniform(
            -0.1, 0.1, round(8000 * args["duration"])
        )
        sf.write(path, samples, 8000, subtype="FLOAT")

    def test_rejected_sustain_leaves_two_generation_slots_for_layers(self):
        self.services.listen.side_effect = [
            verdict(0.5, revised_prompt="Only rain."),
            verdict(0.6, continuous_texture=True),
            verdict(0.9, "accept", continuous_texture=True),
        ]
        take = search(
            self.bed, self.services, self.folder, 10, 2, 3, expert=self.expert
        )
        self.assertTrue(take["accepted"])
        self.assertEqual(
            [n["action"] for n in take["nodes"][1:]], ["generate", "sustain", "layers"]
        )
        self.assertEqual(
            self.expert.ask.call_args.args[1], {"approved_cue": self.bed.description}
        )
        self.assertEqual(
            [c.args[1]["seed"] for c in self.services.render.call_args_list],
            [10, 11, 12],
        )
        self.assertEqual(self.services.listen.call_args.args[0], Path(take["wav"]))

    def test_sustain_split_requires_an_eligible_background_retry(self):
        node = dict(
            action="sustain",
            args={},
            evaluation=dict(
                action="retry", issues=["quality", "aesthetics", "reviewer_retry"]
            ),
        )
        self.assertTrue(ambience.can_split(self.bed, node))
        for event in (
            effect("Rain.", 12),
            effect("Rain and chimes ambience.", 5),
            replace(self.bed, volume_db=-4),
        ):
            self.assertFalse(ambience.can_split(event, node))
        self.assertFalse(
            ambience.can_split(self.bed, dict(node, args={"video": "v.mp4"}))
        )
        node["evaluation"]["issues"].append("clipping_risk")
        self.assertFalse(ambience.can_split(self.bed, node))

    def test_last_short_retry_is_cropped_before_listening(self):
        event = effect("A single click.", 0.75)
        for origin, expected in [(None, 2.0), (replace(event, end_time=3), 1.0)]:
            self.services.listen.side_effect = [
                verdict(0.5),
                verdict(0.3, revised_prompt="A mechanical click."),
                verdict(0.9, "accept"),
            ]
            take = search(event, self.services, self.folder, 10, 1, 3, origin=origin)
            self.assertTrue(take["accepted"])
            nodes = take["nodes"][1:]
            self.assertEqual([n["args"]["duration"] for n in nodes], [1, 1, expected])
            self.assertEqual(nodes[-1]["args"]["prompt"], "A mechanical click.")
            self.assertEqual(nodes[-1]["fit"]["fit"], "energy_crop")
            listened = self.services.listen.call_args.args[0]
            self.assertEqual(sf.info(listened).duration, 0.75)

    def test_visual_cue_preserves_the_approved_sound_and_sequence(self):
        prompt = "A click followed by a chime."
        event = effect("A click and a chime as a car appears.", 1.5, prompt)
        target = _target(event, {"prompt": "An engine revs."}, 0, 1.5, False)
        self.assertEqual(target["isolated_layer"], prompt)
        self.assertEqual(target["description"], event.description)
        self.assertNotIn("engine", str(target))
        self.assertNotIn("isolated_layer", _target(event, {}, 0, 1.5, True))

    def test_short_series_keeps_its_duration_inside_a_longer_picture(self):
        cue = replace(
            effect("A series of hammer blows in a workshop.", 1.5, "Five strikes."),
            start_time=1,
            end_time=2.5,
        )
        self.services.listen.side_effect = [
            verdict(
                0.1, revised_prompt="Several blows, with a workshop ambient background."
            ),
            verdict(0.9, "accept"),
        ]
        take = search(
            cue,
            self.services,
            self.folder,
            7,
            1,
            3,
            retry_window=VideoWindow(self.folder / "scene.mp4", 0, 5),
        )
        final = take["nodes"][-1]
        self.assertEqual(final["args"]["prompt"], "Several blows, lasting 1.5 seconds.")
        self.assertEqual(final["args"]["duration"], 5)
        self.assertEqual(final["fit"]["offset"], 1)
        self.assertEqual(final["fit"]["duration"], 1.5)
        target = _target(cue, final["args"], 0, 1.5, False)
        self.assertEqual(target["description"], cue.description)
        self.assertNotIn("Five", str(target))
        self.assertIn("scope", target)

    def test_preserve_requested_backgrounds_and_other_components(self):
        goal = effect("Repeated taps with a background hum.", 1.0)
        text = "Tapping, with a quiet ambient background."
        self.assertEqual(_effect_revision(goal, text), (text, None))
        for text in ("Repeated taps, with a final thud.", "Clicks with birds."):
            self.assertEqual(
                _effect_revision(effect("A series of taps.", 1.5), text), (text, None)
            )

    def test_ordered_action_does_not_require_repeating_the_opening(self):
        cue = effect(
            "A latch as the door opens, followed by several knocks.",
            0.75,
            "One latch click followed by repeated knocks.",
        )
        self.assertTrue(ordered_actions(cue))
        self.assertFalse(brief_sequence(cue))
        prompt = cue.refined_inputs["MMAudio"]["prompt"]
        self.assertEqual(_target(cue, {}, 0, 0.75, False)["isolated_layer"], prompt)
        self.services.listen.side_effect = [
            verdict(0.2, revised_prompt=prompt),
            verdict(0.9, "accept"),
        ]
        result = search(
            cue,
            self.services,
            self.folder,
            4,
            1,
            3,
            retry_window=VideoWindow(self.folder / "scene.mp4", 0, 5),
        )
        self.assertEqual(result["nodes"][-1]["args"]["prompt"], prompt)
        self.assertEqual(result["nodes"][-1]["fit"]["fit"], "video_crop")

    def test_hyphenated_duration_is_not_appended_twice(self):
        cue = effect("A series of taps.", 1.3)
        prompt = "Quick taps in a 1.3-second clip."
        self.services.listen.side_effect = [
            verdict(0.2, revised_prompt=prompt),
            verdict(0.9, "accept"),
        ]
        result = search(
            cue,
            self.services,
            self.folder,
            4,
            1,
            3,
            retry_window=VideoWindow(self.folder / "scene.mp4", 0, 5),
        )
        self.assertEqual(result["nodes"][-1]["args"]["prompt"], prompt)

    def test_expert_can_separate_three_explicit_concurrent_sources(self):
        cue = effect("Ambient rain, a soft crowd murmur, and intermittent bells.", 12)
        prompts = ["Steady rainfall.", "Distant voices.", "Occasional bells."]
        self.expert.ask.return_value = {"layers": prompts}
        self.services.listen.return_value = verdict(
            0.9, "accept", continuous_texture=True
        )
        take = search(cue, self.services, self.folder, 50, 2, 3, expert=self.expert)
        self.assertTrue(take["accepted"])
        self.assertEqual(len(take["nodes"]), 2)
        plan = take["nodes"][1]["layer_plan"]
        self.assertEqual(plan["requested"], 3)
        self.assertEqual([layer["args"]["prompt"] for layer in plan["layers"]], prompts)
        self.assertEqual(
            [layer["args"]["seed"] for layer in plan["layers"]], [50, 51, 52]
        )
        self.assertEqual(self.services.render.call_count, 3)
        self.services.listen.assert_called_once()
        self.assertEqual(self.services.listen.call_args.args[0], Path(take["wav"]))
        self.assertEqual(sf.info(take["wav"]).duration, cue.duration)
        self.assertIn(cue.description, self.services.listen.call_args.args[1])
        for layer in plan["layers"]:
            self.assertTrue(-18 <= layer["gain_db"] <= 0)

    def test_recover_broken_layer_json_before_spending_any_render_slots(self):
        cue = effect("Ambient rain, bells, and distant, muffled crowd chatter.", 12)
        expert = PlannerLLM(provider="qwen", model="local")
        expert.json_mode = "auto"
        layers = ["Rain on leaves.", "Bells ringing.", "People talking quietly."]
        replies = [
            planner_reply('{"layers":???}'),
            planner_reply('{"layers":["' + "xx" * 40, "length"),
            planner_reply(json.dumps(dict(layers=layers, group_voice_layer=3))),
        ]
        self.services.listen.side_effect = [
            verdict(0.9, "accept", continuous_texture=True),
            verdict(0.8, "accept"),
        ]
        with mock.patch.object(expert, "_request", side_effect=replies) as wire:
            take = search(cue, self.services, self.folder, 10, 2, 3, expert=expert)
        self.assertTrue(take["accepted"])
        self.assertEqual(len(take["nodes"]), 2)
        node = take["nodes"][1]
        self.assertEqual(node["action"], "layers")
        self.assertEqual(node["args"]["prompts"], layers)
        plan = node["layer_plan"]
        self.assertTrue(plan["applied"])
        self.assertTrue(plan["layers"][2]["verify_source"])
        self.assertEqual(node["evaluation"]["layer_checks"][0]["index"], 2)
        calls = [call.args[1] for call in self.services.render.call_args_list]
        self.assertEqual([c["seed"] for c in calls], [10, 11, 12])
        attempts = plan["attempts"]
        self.assertEqual([a["json_object"] for a in attempts], [True, True, False])
        self.assertEqual(attempts[1]["finish_reason"], "length")
        self.assertIn("token limit", attempts[1]["error"])
        self.assertNotIn("error", attempts[2])
        requests = [call.args[1] for call in wire.call_args_list]
        self.assertEqual([r["max_tokens"] for r in requests], [512] * 3)
        self.assertNotIn("response_format", requests[2])
        self.assertFalse(requests[2]["chat_template_kwargs"]["enable_thinking"])
        for r in requests:
            self.assertEqual(
                json.loads(r["messages"][1]["content"]),
                {"approved_cue": cue.description},
            )

    def test_valid_json_with_garbage_layers_cannot_reach_audio_worker(self):
        expert = PlannerLLM(provider="qwen", model="local")
        expert.json_mode = "on"
        for invalid in ("Chimes " + "xy" * 20, "???", "RAIN!!!"):
            with self.subTest(invalid=invalid):
                trace = {}
                bad = planner_reply(json.dumps({"layers": ["Rain.", invalid]}))
                with mock.patch.object(
                    expert,
                    "_request",
                    side_effect=[
                        bad,
                        bad,
                        planner_reply('{"layers":["Rain.", "Chimes."]}'),
                    ],
                ) as wire:
                    prompts = ambience.propose(expert, self.bed, trace)
                self.assertEqual(prompts, ["Rain.", "Chimes."])
                self.assertEqual(wire.call_count, 3)
                self.assertIn("response_format", wire.call_args.args[1])
                self.assertEqual(sum("error" in a for a in trace["attempts"]), 2)

    def test_declined_split_and_persistent_errors_preserve_original_cue(self):
        expert = PlannerLLM(provider="qwen", model="local")
        cue = effect("Ambient rain, faint chimes, and distant chatter.", 12)
        self.services.listen.return_value = verdict(0.9, "accept")
        for raw, expected in [
            ('{"layers":[],"reason":"A single source."}', 1),
            ('{"layers":["Rain.","Chimes."]}', 3),
            ('{"layers":', 3),
        ]:
            self.services.render.reset_mock()
            with mock.patch.object(
                expert, "_request", return_value=planner_reply(raw)
            ) as wire:
                take = search(cue, self.services, self.folder, 4, 2, 3, expert=expert)
            self.assertEqual(wire.call_count, expected)
            self.assertEqual(self.services.render.call_count, 1)
            first = take["nodes"][1]
            self.assertEqual(first["action"], "generate")
            self.assertEqual(first["args"]["prompt"], cue.description)
            self.assertFalse(first["layer_plan"]["applied"])
            self.assertEqual(len(first["layer_plan"]["attempts"]), expected)

    def test_list_alone_cannot_spend_three_slots_or_override_video(self):
        cue = effect("Ambient rain, light, soft and distant.", 11)
        self.expert.ask.return_value = {"layers": [], "reason": "One source."}
        self.services.listen.return_value = verdict(0.9, "accept")
        take = search(cue, self.services, self.folder, 4, 1, 3, expert=self.expert)
        self.assertFalse(take["nodes"][1]["layer_plan"]["applied"])
        self.assertEqual(self.services.render.call_count, 1)
        self.expert.reset_mock()
        for slots, options in [
            (2, {}),
            (3, {"origin": cue}),
            (3, {"retry_window": mock.Mock()}),
        ]:
            result = search(
                cue,
                self.services,
                self.folder,
                4,
                1,
                slots,
                expert=self.expert,
                **options,
            )
            self.assertEqual(result["nodes"][1]["action"], "generate")
        self.expert.ask.assert_not_called()
        self.assertFalse(
            ambience.has_source_list(effect("Ambient rain, then birds, and bells.", 12))
        )

    def test_failed_three_layer_mix_cannot_be_a_fallback(self):
        cue = effect("Ambient rain, a soft crowd murmur, and intermittent bells.", 12)
        self.expert.ask.return_value = {"layers": ["Rain.", "Murmurs.", "Bells."]}
        self.services.listen.return_value = verdict(0.9, continuous_texture=False)
        result = search(cue, self.services, self.folder, 5, 2, 3, expert=self.expert)
        self.assertFalse(result["accepted"] or result["fallback"])
        self.assertEqual(self.services.render.call_count, 3)

    def test_split_a_continuous_layer_before_using_the_second_slot(self):
        for prompt, alignment in [
            ("A steady shower layered with the rustle of leaves.", 0.4),
            ("A continuous ticking punctuated by intermittent bells.", 0.3),
        ]:
            with self.subTest(prompt=prompt):
                self.services.render.reset_mock()
                self.services.listen.side_effect = [
                    verdict(alignment, quality=0.6),
                    verdict(0.9, "accept", continuous_texture=True),
                ]
                cue = effect("A quiet texture.", 14, prompt)
                take = search(
                    cue, self.services, self.folder, 20, 2, 3, expert=self.expert
                )
                self.assertTrue(take["accepted"])
                self.assertEqual(
                    [n["action"] for n in take["nodes"][1:]], ["generate", "layers"]
                )
                self.assertEqual(self.services.render.call_count, 3)
                self.assertEqual(
                    self.expert.ask.call_args.args[1], {"approved_cue": prompt}
                )
                self.assertEqual(sf.info(take["wav"]).duration, 14)
                if "punctuated" in prompt:
                    self.assertIn("parent object", self.expert.ask.call_args.args[0])

    def test_no_split_for_a_sequence_or_a_detail_invented_by_the_listener(self):
        node = dict(
            type="generation",
            action="generate",
            args={},
            evaluation=dict(
                action="retry",
                scores={"alignment": 0.3},
                issues=["alignment", "reviewer_retry"],
                revised_prompt="Steady buzz mixed with bells.",
            ),
        )
        for cue in [
            effect("Soft ambient rain followed by bells.", 12),
            effect(
                "A rolling suitcase.", 12, "Continuous rumble punctuated by clicks."
            ),
            effect("A soft bang.", 11, "Continuous rain."),
            effect("A soft bang.", 12, "A bang punctuated by a click."),
            replace(self.bed, volume_db=-8),
        ]:
            self.assertFalse(ambience.can_split(cue, node))
        self.assertFalse(
            ambience.can_split(self.bed, dict(node, args={"video": "source.mp4"}))
        )
        node["evaluation"]["issues"].append("clipping_risk")
        self.assertFalse(ambience.can_split(self.bed, node))

    def test_two_severe_short_misses_prompt_a_new_physical_cue(self):
        cue = effect("A small snap.", 0.8)
        self.expert.ask.return_value = {"prompt": "Dry twig breaking in two."}
        self.services.listen.side_effect = [
            verdict(0.0, revised_prompt="A short snap."),
            verdict(0.2, revised_prompt="A small snap in the air."),
            verdict(0.9, "accept"),
        ]
        take = search(cue, self.services, self.folder, 4, 1, 3, expert=self.expert)
        self.assertTrue(take["accepted"])
        last = take["nodes"][-1]
        self.assertEqual(last["expert_revision"]["trigger"], "severe_mismatch")
        self.assertEqual(last["args"]["prompt"], self.expert.ask.return_value["prompt"])
        self.assertEqual(last["args"]["duration"], 2.0)
        self.assertEqual(self.services.render.call_count, 3)
        self.assertEqual(sf.info(take["wav"]).duration, 0.8)
        self.assertIn(cue.description, self.services.listen.call_args.args[1])
        self.assertNotIn("twig", self.services.listen.call_args.args[1])

    def test_continuous_contact_does_not_require_a_sequence(self):
        cue = effect("A sliding drawer, continuous friction with soft creaks.", 12)
        self.assertNotIn("sequence", _target(cue, {}, 0, 12, False)["scope"])
        sequential = replace(cue, description="Continuous sliding then a hard stop.")
        self.assertIn("sequence", _target(sequential, {}, 0, 12, False)["scope"])
        self.services.listen.side_effect = [
            verdict(0.2, revised_prompt="Wood slides."),
            verdict(0.2, revised_prompt="More creaks."),
            verdict(0.9, "accept"),
        ]
        self.expert.ask.return_value = {"prompt": "Steady wooden scrape with creaks."}
        result = search(cue, self.services, self.folder, 7, 1, 3, expert=self.expert)
        self.assertTrue(result["accepted"])
        self.assertEqual(
            result["nodes"][-1]["expert_revision"]["trigger"], "moving_texture"
        )
        self.assertEqual(self.services.render.call_count, 3)

    def test_group_voices_are_checked_even_at_normal_gain(self):
        self.expert.ask.return_value = {
            "layers": ["Rain.", "Several people talking together.", "Bells."]
        }
        self.services.listen.side_effect = [
            verdict(0.9, "accept", continuous_texture=True),
            verdict(0.2),
        ]
        cue = effect("Ambient rain, crowd chatter, and bells.", 12)
        result = search(cue, self.services, self.folder, 4, 2, 3, expert=self.expert)
        self.assertEqual(result["issues"], ["unverified_layer"])
        node = result["nodes"][1]
        self.assertEqual(
            node["evaluation"]["layer_checks"][0]["reason"], "group_voices"
        )
        self.assertFalse(result["fallback"])
        self.assertEqual(self.services.render.call_count, 3)
        for i, call in enumerate(self.services.render.call_args_list):
            self.assertEqual("negative_prompt" in call.args[1], i == 1)

    def test_group_quality_recheck_uses_approved_context_and_original_solo(self):
        goal = "Ambient rain, muffled crowd chatter, and a ticking clock."
        cue = effect(goal, 12)
        solo = "Several people talking together by a door."
        self.expert.ask.return_value = {"layers": ["Rain.", solo, "Ticking."]}
        self.services.listen.side_effect = [
            verdict(0.8, "accept", continuous_texture=True),
            verdict(0.9, "accept", quality=0.65, feedback="First opinion."),
            verdict(0.8, "accept", group_voices=True, clean=True, confidence=0.9),
        ]
        take = search(cue, self.services, self.folder, 4, 2, 3, expert=self.expert)
        self.assertTrue(take["accepted"])
        self.assertEqual(self.services.render.call_count, 3)
        composite, first, second = self.services.listen.call_args_list
        self.assertNotEqual(composite.args[0], first.args[0])
        self.assertEqual(first.args[0], second.args[0])
        self.assertIn(goal, first.args[1])
        self.assertIn(goal, second.args[1])
        self.assertNotIn(solo, second.args[1])
        self.assertNotIn("First opinion", second.args[1])
        self.assertNotIn("0.65", second.args[1])
        check = take["nodes"][1]["evaluation"]["layer_checks"][0]
        self.assertEqual(len(check["reviews"]), 2)
        self.assertTrue(check["accepted"] and check["quality_check"]["resolved"])
        self.assertEqual(check["quality_check"]["criterion"], "quality")
        self.assertEqual(check["evaluation"]["issues"], ["quality"])
        self.assertEqual(check["evaluation"]["scores"]["quality"], 0.65)
        self.assertEqual(take["scores"]["alignment"], 0.8)

    def test_marginal_group_aesthetics_gets_one_independent_review_after_mix_passes(
        self,
    ):
        cue = effect("Ambient rain, quiet crowd chatter and bells.", 12)
        self.expert.ask.return_value = {
            "layers": ["Rain.", "Several people talking together.", "Bells."]
        }
        first = json.loads(verdict(0.8, "accept", quality=0.7))
        first["scores"]["aesthetics"] = 0.6
        for composite_ok, voices_ok in [(True, True), (True, False), (False, True)]:
            with self.subTest(composite=composite_ok, voices=voices_ok):
                self.services.reset_mock()
                self.services.listen.side_effect = [
                    verdict(0.9, "accept", continuous_texture=composite_ok),
                    json.dumps(first),
                    verdict(
                        0.8,
                        "accept",
                        group_voices=voices_ok,
                        clean=True,
                        confidence=0.8,
                    ),
                ]
                take = search(
                    cue, self.services, self.folder, 4, 2, 3, expert=self.expert
                )
                node = take["nodes"][1]
                check = node["evaluation"]["layer_checks"][0]
                self.assertEqual(self.services.render.call_count, 3)
                self.assertEqual(take["accepted"], composite_ok and voices_ok)
                self.assertFalse(take.get("fallback"))
                self.assertEqual(check["evaluation"]["issues"], ["aesthetics"])
                self.assertEqual(check["evaluation"]["scores"]["aesthetics"], 0.6)
                if not composite_ok:
                    self.assertNotIn("quality_check", check)
                    self.assertEqual(self.services.listen.call_count, 2)
                    continue
                self.assertEqual(check["quality_check"]["criterion"], "aesthetics")
                self.assertEqual(check["quality_check"]["resolved"], voices_ok)
                self.assertEqual(check["accepted"], voices_ok)
                self.assertEqual(
                    take["issues"], [] if voices_ok else ["unverified_layer"]
                )
                self.assertIsNone(review.group_recheck_criterion(check))
                _, solo, fresh = self.services.listen.call_args_list
                self.assertEqual(fresh.args[0], solo.args[0])
                self.assertNotIn("0.6", fresh.args[1])
                self.assertIn("naturalness", fresh.args[1])

    def test_implicit_composite_accept_cannot_reopen_a_failed_layer(self):
        cue = effect("Ambient rain, distant crowd chatter and bells.", 12)
        self.expert.ask.return_value = {
            "layers": ["Rain.", "Several people talking together.", "Bells."]
        }
        composite = json.loads(verdict(0.9, "accept", continuous_texture=True))
        del composite["action"]
        self.services.listen.side_effect = [
            json.dumps(composite),
            verdict(0.8, "accept", quality=0.65),
        ]
        take = search(cue, self.services, self.folder, 4, 2, 3, expert=self.expert)
        self.assertEqual(self.services.listen.call_count, 2)
        self.assertEqual(take["issues"], ["unverified_layer"])
        self.assertFalse(take["accepted"] or take["fallback"])

    def test_group_quality_dispute_cannot_excuse_noise_wrong_sources_or_bad_scores(
        self,
    ):
        first = json.loads(verdict(0.8, "accept", quality=0.65))
        evaluation = dict(first, issues=["quality"], parts=[first])
        second = json.loads(
            verdict(0.8, "accept", group_voices=True, clean=True, confidence=0.9)
        )
        for change in [
            dict(action="retry"),
            dict(action=None),
            dict(observations=""),
            dict(group_voices=False),
            dict(group_voices="true"),
            dict(clean=False),
            dict(confidence=0.5),
            *[dict(scores={**second["scores"], k: 0.65}) for k in review.CRITERIA],
        ]:
            with self.subTest(change=change):
                check = dict(evaluation=evaluation, reviews=[])
                self.services.listen.return_value = json.dumps({**second, **change})
                self.assertFalse(
                    review._recheck_group_quality(
                        self.services, "raw.wav", "Murmurs", check
                    )
                )
                self.assertFalse(check["quality_check"]["resolved"])
        self.services.listen.side_effect = RuntimeError("offline")
        check = dict(evaluation=evaluation, reviews=[])
        self.assertFalse(
            review._recheck_group_quality(self.services, "raw.wav", "Murmurs", check)
        )
        self.assertEqual(check["quality_check"]["error"], "offline")

    def test_group_quality_recheck_requires_an_explicit_marginal_accept(self):
        first = json.loads(verdict(0.8, "accept", quality=0.65))
        missing = review._scores({k: v for k, v in first.items() if k != "action"})
        for change in [
            dict(action="retry"),
            dict(parts=[missing]),
            dict(issues=["quality", "clipping_risk"]),
            dict(issues=["alignment"]),
            dict(issues=["aesthetics", "quality"]),
            dict(
                issues=["aesthetics"],
                scores=dict(quality=0.8, alignment=0.7, aesthetics=0.59),
            ),
            dict(
                issues=["aesthetics"],
                scores=dict(quality=0.8, alignment=0.6, aesthetics=0.65),
            ),
            dict(
                issues=["aesthetics"],
                scores=dict(quality=0.7, alignment=0.7, aesthetics=0.7),
            ),
            dict(scores={**first["scores"], "quality": 0.4}),
        ]:
            evaluation = dict(first, issues=["quality"], parts=[first])
            evaluation.update(change)
            check = dict(evaluation=evaluation, reviews=[])
            self.assertFalse(
                review._recheck_group_quality(
                    self.services, "raw.wav", "Murmurs", check
                )
            )
            self.assertNotIn("quality_check", check)
        self.services.listen.assert_not_called()

    def test_rejected_mix_still_checks_group_voice_without_rescuing_it(self):
        cue = effect(
            "Ambient river near an orchestra playing on another track.",
            12,
            "Ambient river, murmuring hikers, and chimes.",
        )
        original = ["Flowing stream.", "Indistinct syllables and breathing.", "Chimes."]
        self.expert.ask.return_value = {"layers": original, "group_voice_layer": 2}
        self.services.listen.side_effect = [
            verdict(0.3, continuous_texture=False),
            verdict(0.9, "accept"),
        ]
        take = search(cue, self.services, self.folder, 4, 2, 3, expert=self.expert)
        node = take["nodes"][1]
        plan = node["layer_plan"]
        self.assertEqual(plan["group_voice_layer"], 2)
        self.assertEqual(plan["response"]["layers"], original)
        self.assertEqual(self.services.render.call_count, 3)
        voice = plan["layers"][1]
        self.assertTrue(voice["verify_source"])
        self.assertIn("negative_prompt", voice["args"])
        self.assertIn("talking", voice["args"]["prompt"])
        self.assertNotIn("breathing", voice["args"]["prompt"])
        composite, solo = self.services.listen.call_args_list
        self.assertIn(cue.refined_inputs["MMAudio"]["prompt"], composite.args[1])
        self.assertNotIn("orchestra", composite.args[1])
        self.assertEqual(solo.args[0], Path(voice["wav"]))
        self.assertEqual(
            node["evaluation"]["layer_checks"][0]["evaluation"]["issues"], []
        )
        self.assertIn("alignment", node["evaluation"]["issues"])
        self.assertFalse(take["accepted"] or take["fallback"])

    def test_group_prompt_is_recognized_even_with_an_incorrect_or_missing_index(self):
        cue = effect("Ambient river, crowd murmur, and chimes.", 12)
        layers = ["Stream.", "A group producing soft syllables.", "Chimes."]
        for idx in (None, 1, 99, True):
            trace = {}
            self.expert.ask.return_value = {"layers": layers, "group_voice_layer": idx}
            prompts = ambience.propose(self.expert, cue, trace, count=3)
            self.assertEqual(trace["group_voice_layer"], 2)
            self.assertIn("talking", prompts[1])
            self.assertEqual(prompts[0::2], layers[0::2])

    def test_role_only_murmur_clarifies_simultaneous_voices_and_still_needs_review(
        self,
    ):
        cue = effect("Ambient river, distant hikers murmuring and chimes.", 12)
        raw = "Distant murmurs of hikers speaking indistinctly by a bridge."
        layers = ["Flowing river.", raw, "Soft chimes."]
        self.expert.ask.return_value = {"layers": layers, "group_voice_layer": 2}
        self.services.listen.side_effect = [
            verdict(0.9, "accept", continuous_texture=True),
            verdict(0.0, "retry"),
        ]
        take = search(cue, self.services, self.folder, 4, 2, 3, expert=self.expert)
        node = take["nodes"][1]
        plan = node["layer_plan"]
        self.assertEqual(plan["response"]["layers"][1], raw)
        self.assertEqual(self.services.render.call_count, 3)
        sent = [call.args[1] for call in self.services.render.call_args_list]
        self.assertEqual([a["prompt"] for a in sent[::2]], layers[::2])
        self.assertEqual([a["seed"] for a in sent], [4, 5, 6])
        self.assertIn("negative_prompt", sent[1])
        prompt = sent[1]["prompt"]
        self.assertTrue(prompt.startswith("Distant"))
        self.assertIn("voices of several hikers", prompt)
        self.assertIn("at the same time", prompt)
        self.assertTrue(prompt.endswith("by a bridge."))
        self.assertEqual(
            plan["group_voice_revision"],
            dict(original=raw, prompt=prompt, reason="simultaneous_voices"),
        )
        self.assertEqual(self.services.listen.call_count, 2)
        self.assertIn(cue.description, self.services.listen.call_args_list[0].args[1])
        self.assertFalse(take["accepted"] or take["fallback"])

    def test_murmur_preserves_clear_group_single_speaker_and_non_speech(self):
        for original in (
            "Several people talking quietly together.",
            "Murmurs of a single hiker speaking quietly.",
            "Distant murmur of water over rocks.",
        ):
            cue = effect("Ambient rain, chimes and " + original, 12)
            layers = ["Rain.", original, "Chimes."]
            self.expert.ask.return_value = {"layers": layers}
            trace = {}
            self.assertEqual(ambience.propose(self.expert, cue, trace, count=3), layers)
            self.assertNotIn("group_voice_revision", trace)
            if "people" not in original:
                self.assertNotIn("group_voice_layer", trace)

    def test_severe_rewrite_failure_keeps_listener_prompt_and_timing(self):
        cue = effect("Single snap.", 0.5)
        self.expert.ask.return_value = {}
        self.services.listen.side_effect = [
            verdict(0.1),
            verdict(0.0, revised_prompt="One dry click."),
            verdict(0.1),
        ]
        take = search(cue, self.services, self.folder, 4, 1, 3, expert=self.expert)
        self.assertFalse(take["accepted"] or take["fallback"])
        self.assertEqual(take["nodes"][-1]["args"]["prompt"], "One dry click.")
        self.assertFalse(take["nodes"][-1]["expert_revision"]["applied"])
        self.assertEqual(sf.info(take["nodes"][-1]["wav"]).duration, 0.5)

    def test_extension_removes_a_premature_fade_and_leaves_the_original_untouched(self):
        source, out = self.folder / "source.wav", self.folder / "extended.wav"
        rate = 8000
        rng = np.random.default_rng(9)
        x = rng.uniform(-0.1, 0.1, (15 * rate, 2))
        x[5 * rate : 8 * rate] = 0
        x[8 * rate :] = 0.8
        sf.write(source, x, rate, subtype="FLOAT")
        original = source.read_bytes()
        meta = media.sustain_texture(source, out, fade_out=True)
        y, sr = sf.read(out)
        self.assertEqual((y.shape, sr), (x.shape, rate))
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(meta["prefix_seconds"], 5)
        self.assertEqual(meta["trimmed_tail_seconds"], 2.8)
        self.assertEqual(meta["fade_seconds"], 1.5)
        self.assertEqual(len(meta["extensions"]), len(meta["joins"]))
        self.assertLess(np.abs(y).max(), 0.3)
        self.assertTrue((y[-1] == 0).all())
        self.assertLess(y[-rate // 4 :].std(), y[-rate : -rate // 2].std() / 5)
        self.assertGreater(y[:-rate].reshape(70, -1).std(axis=1).min(), 0.02)
        np.testing.assert_allclose(y[: 4 * rate], x[: 4 * rate], atol=1e-6)

    def test_short_pause_keeps_the_prefix_and_the_tail_is_not_an_exact_loop(self):
        rate = 8000
        x = np.random.default_rng(6).normal(0, 0.05, rate * 10)
        x[7 * rate : 7 * rate + rate // 4] = 0
        raw, out = self.folder / "raw.wav", self.folder / "repaired.wav"
        sf.write(raw, x, rate)
        meta = media.sustain_texture(raw, out)
        self.assertEqual(meta["prefix_seconds"], 7.8)
        self.assertEqual(meta["trimmed_tail_seconds"], 0)
        y, _ = sf.read(out)
        lag = round(meta["joins"][0] * rate)
        self.assertLess(abs(np.corrcoef(y[:-lag], y[lag:])[0, 1]), 0.2)

    def test_faded_texture_does_not_repeat_a_click_at_its_edge(self):
        rate = 16000
        x = np.random.default_rng(23).normal(0, 0.02, (8 * rate, 1))
        x[5 * rate :] = 0
        edge = int(4.5 * rate)
        x[edge : edge + 8] = 0.85
        prefix = media._texture_prefix(x, rate)
        self.assertGreaterEqual(len(prefix), 4 * rate)
        self.assertLess(len(prefix), edge)
        np.testing.assert_array_equal(prefix, x[: len(prefix)])

    def test_listener_band_correction_is_bounded_and_never_boosts_a_detail(self):
        detail = {"rms": 0.1, "listener_rms": 0.1}
        for retained, correction in (
            (1.0, 0),
            (0.9, 0),
            (0.6, 4.437),
            (0.3, 6),
            (0, 0),
        ):
            bed = {"rms": 0.1, "listener_rms": retained * 0.1}
            layer = detail.copy()
            level = ambience._detail_offset(bed, layer)
            self.assertAlmostEqual(level, -6 - correction, places=3)
            self.assertAlmostEqual(
                layer.get("band_correction_db", 0), correction, places=3
            )
        self.assertEqual(
            ambience._detail_offset(
                {"rms": 0.1, "listener_rms": 0.05}, {"rms": 0.1, "listener_rms": 0.02}
            ),
            -6,
        )

    def test_overpowering_detail_cannot_mask_the_bed(self):
        def render(name, args, path):
            gain = {4: 0.01, 5: 0.02, 6: 0.5}[args["seed"]]
            t = np.arange(8000 * 8) / 8000
            sf.write(path, gain * np.sin(2 * np.pi * 240 * t), 8000, subtype="FLOAT")

        self.services.render.side_effect = render
        trace = {}
        ambience.render(
            self.services,
            ["a", "b", "c"],
            4,
            self.folder / "layers.wav",
            11,
            False,
            trace,
        )
        levels = [20 * np.log10(p["rms"]) + p["gain_db"] for p in trace["layers"]]
        for level in levels[1:]:
            self.assertAlmostEqual(level - levels[0], -6, places=3)

    def test_loud_wrong_source_cannot_hide_under_a_passing_mix(self):
        def render(name, args, path):
            amp = 0.45 if args["seed"] == 3 else 0.01
            x = np.random.default_rng(args["seed"]).uniform(-amp, amp, 64000)
            sf.write(path, x, 8000, subtype="FLOAT")

        self.services.render.side_effect = render
        cue = effect("Ambient rain, distant traffic, and a crowd.", 12)
        self.expert.ask.return_value = {"layers": ["Rain.", "Cars.", "A crowd."]}
        for ok in [True, False]:
            self.services.listen.reset_mock()
            self.services.listen.side_effect = [
                verdict(0.9, "accept", continuous_texture=True),
                verdict(0.9, "accept") if ok else verdict(0.1),
            ]
            result = search(
                cue, self.services, self.folder, 1, 1, 3, expert=self.expert
            )
            self.assertEqual(result["accepted"], ok)
            self.assertEqual(self.services.listen.call_count, 2)
            last = result["nodes"][-1]
            self.assertEqual(last["evaluation"]["layer_checks"][0]["index"], 2)
            self.assertEqual(
                self.services.listen.call_args.args[0],
                Path(last["layer_plan"]["layers"][2]["wav"]),
            )
            if not ok:
                self.assertIn("unverified_layer", result["issues"])
                self.assertFalse(result["fallback"])

    def test_abnormal_dc_is_filtered_before_computing_layer_balance(self):
        def render(name, args, path):
            t = np.arange(8 * 8000) / 8000
            bias = 0.15 if args["seed"] == 5 else 0
            sf.write(
                path, bias + 0.05 * np.sin(2 * np.pi * 400 * t), 8000, subtype="FLOAT"
            )

        self.services.render.side_effect = render
        trace = {}
        out = self.folder / "layers.wav"
        ambience.render(self.services, ["a", "b"], 5, out, 10, False, trace)
        bed, detail = trace["layers"]
        self.assertAlmostEqual(sf.read(bed["wav"])[0].mean(), 0.15, places=5)
        self.assertIn("highpass_hz", bed)
        self.assertNotIn("highpass_hz", detail)
        self.assertLess(abs(sf.read(out)[0].mean()), 0.001)
        self.assertAlmostEqual(detail["gain_db"], -6, delta=0.1)

    def test_continuous_bed_with_a_dropout_cannot_reenter_as_a_backup(self):
        cue = effect("Rain and chimes.", 12, "Continuous rain, fading out at the end.")
        wav = self.folder / "bed.wav"
        node = dict(
            model="MMAudio",
            action="generate",
            args={},
            wav=wav,
            evaluation=dict(issues=["reviewer_retry"]),
        )
        self.render("MMAudio", {"seed": 1, "duration": 12}, wav)
        samples, sr = sf.read(wav)
        samples[7 * sr : 8 * sr] = 0
        sf.write(wav, samples, sr, subtype="FLOAT")
        self.assertEqual(timing_issue(cue, node, None), "texture_level_jump")
        self.assertGreater(node["timing_check"]["level_step_db"], 24)
        self.assertIsNone(timing_issue(effect("A chime, then rain.", 12), node, None))
        self.assertIsNone(timing_issue(cue, dict(node, args={"video": "v.mp4"}), None))
        samples[7 * sr : 8 * sr] = samples[:sr]
        samples[7 * sr : 7 * sr + 100] = 0
        sf.write(wav, samples, sr, subtype="FLOAT")
        self.assertIsNone(timing_issue(cue, node, None))
