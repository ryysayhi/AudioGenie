"""A neighboring confirmation can request a re-listen, never cover another window."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.plan import Event, Plan
from audiogenie.sound_effect import OPENING, VERIFY, SoundEffectExpert


def sound(label, start=0, end=5, kind="effect"):
    return dict(sound=label, start=start, end=end, kind=kind)


def proposal(start):
    return json.dumps(
        dict(
            covered=[
                dict(
                    id="pass",
                    index=0,
                    start=start,
                    end=5,
                    quality=0.9,
                    confidence=0.95,
                    evidence="A pulsing whistle",
                )
            ]
        )
    )


def check(verdict, evidence="A rumble swells and gets brighter", **extra):
    row = dict(pair=0, verdict=verdict, evidence=evidence, confidence=0.91)
    return json.dumps(dict(checks=[dict(row, **extra)]))


def blind(*sounds, trend="rising"):
    return json.dumps(
        dict(
            level_change=trend,
            sounds=sounds or [sound("Rising low whir", end=4.5)],
        )
    )


class OpeningReview(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.rate = 8000
        self.x = np.random.default_rng(0).uniform(-0.5, 0.5, self.rate * 5)
        self.x = (self.x * np.geomspace(0.025, 1, len(self.x))).astype("float32")
        self.event = Event(
            "pass",
            "sound_effect",
            0.5,
            10,
            "A train approaches and swells. At 00:05, a clattering rush follows.",
        )
        self.first = [
            json.dumps(dict(sounds=[sound("Unchanging electronic tone")])),
            proposal(0.5),
            check("different"),
        ]
        self.second = [
            json.dumps(dict(sounds=[sound("Mechanical knocking")])),
            proposal(0),
            check("compatible", "A forceful metallic rushing sound"),
        ]

    def run_review(self, *extra):
        service = mock.Mock(available={"MMAudio", "listener"})
        service.render.side_effect = lambda name, args, wav: sf.write(
            wav, self.x, self.rate, subtype="FLOAT"
        )
        service.listen.side_effect = [*self.first, *self.second, *extra]
        self.expert = SoundEffectExpert(service, self.out)
        with mock.patch(
            "audiogenie.sound_effect.media.clip", side_effect=lambda *args: args[-1]
        ):
            pending, segments = self.expert.video_first([self.event], "v.mp4", 10, 42)
        self.assertEqual(service.render.call_count, 2)
        self.assertEqual(
            service.listen.call_count, len(self.first + self.second) + len(extra)
        )
        saved = self.out / "pending.jsonl"
        if pending:
            self.assertEqual(Plan.read(saved).events, pending)
        else:
            self.assertEqual(saved.read_text(), "")
        self.log, self.later = json.loads((self.out / "v2a.json").read_text())
        return pending, segments

    def test_opening_hears_only_its_own_samples_and_updates_retry_exclusions(self):
        pending, segments = self.run_review(blind(), check("same"))
        self.assertFalse(pending)
        self.assertEqual([t["start_time"] for t in segments], [0, 5])
        self.assertEqual(
            [w.accepted for w in self.expert.retry_windows], [((0.5, 5),), ((5, 10),)]
        )
        self.assertEqual(segments[0]["wav_file"], self.log["wav"])
        self.assertEqual(len(self.later["reviews"]), 3)
        (span,) = self.log["accepted"]
        self.assertEqual(span["local_review"], "opening")
        self.assertEqual(span["evidence"], "Rising low whir")
        self.assertEqual(span["verification"]["verdict"], "same")
        self.assertIn("disputed", self.log["rejections"][0])
        self.assertNotIn("pass", self.log["rejected"])
        self.assertGreater(self.log["opening_check"]["level_change_db"], 8)
        independent, local = self.log["reviews"][-2:]
        self.assertEqual(independent["question"], OPENING + "4.5")
        for request in (independent, local):
            self.assertTrue(request["opening_pass"])
            self.assertEqual(request["window_interval"], [0.5, 5])
            np.testing.assert_array_equal(sf.read(request["wav"])[0], self.x[4000:])
            for hint in (
                "Unchanging",
                "knocking",
                "pulsing",
                "Rising low",
                "clattering",
            ):
                self.assertNotIn(hint, request["question"])
        pair = json.loads(local["question"].removeprefix(VERIFY))[0]
        self.assertEqual(pair["action"], "A train approaches and swells.")
        self.assertNotIn("require_direct_match", pair)
        self.assertNotIn("observation", pair)
        self.assertEqual((pair["start"], pair["end"]), (0, 4.5))

    def test_high_confidence_compatible_motion_can_cover_the_opening(self):
        pending, segments = self.run_review(
            blind(), check("compatible", confidence=0.9)
        )
        self.assertFalse(pending)
        span = segments[0]["accepted"][0]
        self.assertEqual(span["verification"]["verdict"], "compatible")
        self.assertEqual((span["start"], span["end"]), (0.5, 5))
        self.assertTrue(self.log["opening_check"]["accepted"])

    def test_narrower_match_does_not_credit_the_missing_attack(self):
        pending, segments = self.run_review(
            blind(sound("A whir", start=2, end=4.5)),
            check("partial", start=0.5, end=2.5),
        )
        self.assertEqual([(e.start_time, e.end_time) for e in pending], [(0.5, 3)])
        self.assertEqual(segments[0]["accepted"][0]["start"], 3)
        self.assertEqual(self.log["reviews"][-1]["window_interval"], [2.5, 5])
        self.assertIs(self.expert.residual_origins["pass"], self.event)

    def test_no_credit_without_new_independent_support(self):
        for replies in [
            [blind(trend="steady")],
            [blind(sound("Voice", 0, 4.5, "speech"))],
            [blind(sound("Taps", 0, 3))],
            [blind(), check("contaminated")],
            [blind(), check("compatible", confidence=0.89)],
            [blind(), check("compatible", evidence="Rising low whir")],
            [blind(), check("compatible", start=0, end=2)],
            [blind(), check("same", confidence=0.79)],
            [blind(), check("same", evidence="Rising low whir")],
            [blind(), check("partial", start=0, end=2)],
            [blind(), RuntimeError("listener unavailable")],
            ["broken", "broken"],
        ]:
            with self.subTest(replies=replies):
                pending, segments = self.run_review(*replies)
                self.assertEqual(
                    [(e.start_time, e.end_time) for e in pending], [(0.5, 5)]
                )
                self.assertEqual(len(segments), 1)
                self.assertEqual(segments[0]["start_time"], 5)
                self.assertFalse(self.log["opening_check"]["accepted"])
                self.assertFalse(self.log["accepted"])

    def test_do_not_reconsider_contamination_or_a_failed_continuation(self):
        for left, right in [
            ("contaminated", "same"),
            ("different", "different"),
            ("same", "same"),
        ]:
            with self.subTest(left=left, right=right):
                self.first[-1] = check(left)
                self.second[-1] = check(right)
                self.run_review()
                self.assertNotIn("opening_check", self.log)

    def test_no_extra_calls_without_a_physical_change(self):
        self.x.fill(0.1)
        self.run_review()
        self.assertNotIn("opening_check", self.log)
