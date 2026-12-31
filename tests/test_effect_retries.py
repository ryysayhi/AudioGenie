"""Search-budget and listening-scope checks for isolated effects."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie import ambience
from audiogenie.dynamics import timing_issue
from audiogenie.plan import Event
from audiogenie.review import _target
from audiogenie.search import search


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


def verdict(alignment, action="retry", **fields):
    return json.dumps(
        dict(
            observations="Rain patter.",
            scores=dict(alignment=alignment, quality=0.9, aesthetics=0.9),
            action=action,
            **fields,
        )
    )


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
