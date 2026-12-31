"""V2A recovery when the blind listener describes a clear cue but labels it unclear."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.plan import Event
from audiogenie.sound_effect import REVIEW, VERIFY, review_window, subtract


def heard(kind="unclear", sound="Shrill repeated caws", start=0.25, end=4.75):
    return dict(kind=kind, sound=sound, start=start, end=end)


def inventory(*rows):
    return json.dumps(dict(sounds=rows))


def proposed(**options):
    row = dict(
        id="bird",
        index=0,
        start=1,
        end=3,
        quality=0.9,
        confidence=0.85,
        evidence="A piercing chirp with a long tail",
    )
    return json.dumps(dict(covered=[dict(row, **options)]))


def checked(verdict="same", confidence=0.86):
    return json.dumps(
        dict(
            checks=[
                dict(
                    pair=0,
                    verdict=verdict,
                    confidence=confidence,
                    evidence="Short high cries give way to a resonant screech",
                )
            ]
        )
    )


class CategoryReview(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.wav = self.folder / "window.wav"
        self.rate = 8000
        self.x = (
            np.random.default_rng(0).uniform(-0.1, 0.1, self.rate * 5).astype("float32")
        )
        sf.write(self.wav, self.x, self.rate, subtype="FLOAT")
        self.event = Event("bird", "sound_effect", 1, 3, "echoing bird cry")
        self.initial = inventory(heard())
        self.reclassified = inventory(heard("effect", self.event.description, 1, 2.5))

    def review(self, *answers):
        self.services = mock.Mock()
        self.services.listen.side_effect = answers
        self.log = {}
        return review_window(
            self.services,
            self.wav,
            [self.event],
            5,
            5,
            0.8,
            self.log,
            clip_dir=self.folder / "saved-review",
        )

    def test_blind_second_pass_preserves_the_two_clocks_and_needs_local_evidence(self):
        spans = self.review(self.initial, self.reclassified, proposed(), checked())
        first, second, proposal, local = self.log["reviews"]
        self.assertTrue(second["category_pass"])
        self.assertEqual(second["window_interval"], [0.25, 4.75])
        self.assertNotIn("bird", second["question"])
        self.assertNotIn("caws", second["question"])
        self.assertIn("4.5", second["question"])
        self.assertEqual(first["answer"], self.initial)
        self.assertEqual(self.log["unclear_observations"][0]["kind"], "unclear")
        observation = json.loads(proposal["question"].removeprefix(REVIEW))["sounds"][0]
        self.assertEqual((observation["start"], observation["end"]), (1.25, 2.75))
        self.assertEqual(local["window_interval"], [1.25, 2.75])
        for item in (second, local):
            wav = Path(item["wav"])
            self.assertEqual(wav.parent, self.folder / "saved-review")
            a, b = item["window_interval"]
            np.testing.assert_array_equal(
                sf.read(wav)[0], self.x[round(a * self.rate) : round(b * self.rate)]
            )
        pair = json.loads(local["question"].removeprefix(VERIFY))[0]
        self.assertEqual((pair["start"], pair["end"]), (0, 1.5))
        (span,) = spans
        self.assertEqual(span["local_review"], "reclassified")
        self.assertEqual((span["start"], span["end"]), (6.25, 7.75))
        gaps = subtract(
            [Event("bird", "sound_effect", 6, 8, "echoing bird cry")], spans
        )
        self.assertEqual(
            [(e.start_time, e.end_time) for e in gaps], [(6, 6.25), (7.75, 8)]
        )

    def test_skip_empty_generic_unrelated_and_contaminated_windows(self):
        for observations in (
            [],
            [heard(sound="background noise")],
            [heard(sound="unclear")],
            [heard("unclear", start=3, end=5)],
            [heard(), heard("speech")],
            [heard("singing")],
            [heard("music")],
            [heard(sound="female singing")],
        ):
            with self.subTest(observations=observations):
                self.assertFalse(self.review(inventory(*observations)))
                self.assertEqual(self.services.listen.call_count, 1)

    def test_no_category_promotion_without_an_explicit_clean_effect(self):
        for second in (
            inventory(),
            inventory(heard(end=4)),
            inventory({"sound": "high caws", "start": 0, "end": 1}),
            inventory(heard("effect", "background noise", 0, 2)),
            inventory(heard("effect", "speech", 0, 2)),
            inventory(heard("effect", start=0, end=3), heard("music", start=1, end=2)),
            inventory(heard("speech", start=0, end=2)),
        ):
            with self.subTest(second=second):
                self.assertFalse(self.review(self.initial, second))
                self.assertEqual(self.services.listen.call_count, 2)
                self.assertIn("bird", self.log["rejected"])

    def test_malformed_contamination_timing_prevents_promotion(self):
        second = inventory(heard("effect", end=2), heard("singing", end=11))
        self.assertFalse(self.review(self.initial, second, second))
        self.assertEqual(self.services.listen.call_count, 3)
        self.assertIn("Incomplete category inventory", self.log["warnings"][0])

    def test_score_and_independent_confirmation_remain_binding(self):
        for remaining in (
            [proposed(quality=0.69)],
            [proposed(confidence=0.79)],
            [proposed(), checked("different")],
            [proposed(), checked(confidence=0.79)],
            [proposed(), checked("contaminated")],
        ):
            with self.subTest(remaining=remaining):
                self.assertFalse(
                    self.review(self.initial, self.reclassified, *remaining)
                )
                self.assertEqual(self.services.listen.call_count, len(remaining) + 2)

    def test_recheck_only_one_interval_and_bound_format_retries(self):
        first = inventory(heard(start=1, end=1.5), heard(start=2, end=4))
        self.assertFalse(self.review(first, "broken", "invalid"))
        self.assertEqual(self.services.listen.call_count, 3)
        self.assertNotIn("error", self.log)
        self.assertIn("Category listen failed", self.log["warnings"][0])
        for review in self.log["reviews"][1:]:
            self.assertEqual(review["window_interval"], [2, 4])
            self.assertTrue(review["category_pass"])
        self.assertFalse(self.review(first, RuntimeError("offline")))
        self.assertEqual(self.services.listen.call_count, 2)
        self.assertIn("offline", self.log["warnings"][0])
        self.assertNotIn("error", self.log)
