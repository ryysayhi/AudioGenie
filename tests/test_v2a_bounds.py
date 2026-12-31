"""Bounded Foley claims on two clocks, using real samples and scripted listener replies."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.plan import Event, Plan
from audiogenie.sound_effect import (
    REVIEW,
    VERIFY,
    SoundEffectExpert,
    confirmed,
    review_window,
    subtract,
)


def heard(start=0, end=5.9, label="chewing", kind="effect"):
    return dict(start=start, end=end, sound=label, kind=kind)


def claim(**fields):
    return dict(
        dict(
            id="eat",
            index=0,
            start=0,
            end=5.9,
            quality=0.9,
            confidence=0.95,
            evidence="Wet rhythmic sounds",
        ),
        **fields,
    )


def judgment(verdict="same", **fields):
    row = dict(
        pair=0, verdict=verdict, confidence=0.85, evidence="Repeated soft crunches"
    )
    return json.dumps({"checks": [dict(row, **fields)]})


class V2ABounds(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.wav = self.out / "window.wav"
        self.rate = 8000
        self.x = np.random.default_rng(0).uniform(-0.2, 0.2, self.rate * 6)
        self.x = self.x.astype("float32")
        sf.write(self.wav, self.x, self.rate, subtype="FLOAT")
        self.services = mock.Mock(available={"MMAudio", "listener"})
        self.event = Event("eat", "sound_effect", 0.5, 6, "chewing")

    def run_review(self, events, *answers, offset=0):
        self.services.listen.side_effect = answers
        self.log = {}
        return review_window(self.services, self.wav, events, offset, 6, 0.8, self.log)

    def test_crunch_small_overshoots_check_exact_samples_on_each_window(self):
        spans = []
        for a, b, offset, end in [(0.5, 6, 0, 5.9), (0, 5.5, 6, 5.5)]:
            event = Event("eat", "sound_effect", a, b, "chewing")
            spans.extend(
                self.run_review(
                    [event],
                    json.dumps({"sounds": [heard()]}),
                    json.dumps({"covered": [claim()]}),
                    judgment(),
                    offset=offset,
                )
            )
            last = self.log["reviews"][-1]
            self.assertEqual(last["window_interval"], [a, end])
            audio, rate = sf.read(last["wav"])
            np.testing.assert_array_equal(
                audio, self.x[round(rate * a) : round(rate * end)]
            )
            pair = json.loads(last["question"].removeprefix(VERIFY))[0]
            self.assertEqual((pair["start"], pair["end"]), (0, end - a))
        self.assertEqual(
            [(s["start"], s["end"]) for s in spans], [(0.5, 5.9), (6, 11.5)]
        )
        self.assertTrue(all(s["local_review"] == "plan_boundary" for s in spans))
        whole = Event("eat", "sound_effect", 0.5, 11.5, "chewing")
        origins = {}
        (gap,) = subtract([whole], spans, origins=origins)
        self.assertEqual((gap.start_time, gap.end_time), (5.9, 6))
        self.assertIs(origins[gap.id], whole)

    def test_reject_unverified_or_excessive_overshoot_and_weak_claims(self):
        for event, proposal in [
            (self.event, claim()),
            (Event("eat", "sound_effect", 0.51, 6, "chewing"), claim()),
            (
                Event("eat", "sound_effect", 1, 1.2, "chewing"),
                claim(start=0.8, end=1.2),
            ),
            (self.event, claim(quality=0.69)),
            (self.event, claim(confidence=0.79)),
            (self.event, claim(evidence="")),
        ]:
            with self.subTest(event=event, proposal=proposal):
                reject = []
                result = confirmed(
                    {"covered": [proposal]},
                    [event],
                    0,
                    6,
                    0.8,
                    [heard()],
                    rejected=reject,
                )
                self.assertFalse(result)
                self.assertTrue(reject)
                if proposal == claim() and event != self.event:
                    self.assertIn("outside", reject[0]["reason"])

    def test_quiet_or_contaminated_excerpt_cannot_be_accepted_by_label(self):
        self.x[self.rate // 2 :] = 0
        sf.write(self.wav, self.x, self.rate, subtype="FLOAT")
        self.assertFalse(
            self.run_review(
                [self.event],
                json.dumps({"sounds": [heard()]}),
                json.dumps({"covered": [claim()]}),
            )
        )
        self.assertIn("No audible signal", self.log["rejected"]["eat"])
        self.assertEqual(len(self.log["reviews"]), 2)

    def test_large_overshoot_rechecks_only_the_actual_overlap_without_prior_cues(self):
        event = Event("cry", "sound_effect", 1.1, 2.8, "echoing bird cry")
        cue = "High caws followed by a sustained electronic tone"
        proposal = claim(
            id="cry", end=2.8, evidence="Rapid attacks and a resonant tail"
        )
        spans = self.run_review(
            [event],
            json.dumps({"sounds": [heard(0, 4.8, cue, "unclear")]}),
            json.dumps({"sounds": [heard(0, 4.8, cue)]}),
            json.dumps({"covered": [proposal]}),
            judgment("same", evidence="Three sharp rising whistles ending in a trill"),
            offset=5,
        )
        (span,) = spans
        self.assertEqual((span["start"], span["end"]), (6.1, 7.8))
        self.assertEqual(span["local_review"], "boundary_overlap")
        self.assertEqual(self.log["boundary_check"]["id"], "cry")
        self.assertIn("outside", self.log["rejections"][0]["reason"])
        self.assertFalse(self.log["rejected"])
        review = self.log["reviews"][-1]
        self.assertEqual(review["window_interval"], [1.1, 2.8])
        np.testing.assert_array_equal(sf.read(review["wav"])[0], self.x[8800:22400])
        pair = json.loads(review["question"].removeprefix(VERIFY))[0]
        self.assertEqual((pair["start"], pair["end"]), (0, 1.7))
        self.assertEqual(pair["action"], event.description)
        self.assertTrue(pair["require_direct_match"])
        for value in (cue, proposal["evidence"], "0.95"):
            self.assertNotIn(value, review["question"])

    def test_large_overshoot_needs_fresh_direct_evidence_and_can_only_shrink(self):
        event = Event("eat", "sound_effect", 1, 3, "chewing")
        answers = [
            json.dumps({"sounds": [heard()]}),
            json.dumps({"covered": [claim(end=3)]}),
        ]
        for reply in (
            judgment("compatible"),
            judgment("contaminated"),
            judgment(confidence=0.79),
            judgment(evidence=claim()["evidence"]),
            judgment(evidence=event.description),
            judgment("partial", start=0, end=2.8),
            RuntimeError("offline"),
        ):
            with self.subTest(reply=reply):
                self.assertFalse(self.run_review([event], *answers, reply))
                self.assertEqual(len(self.log["reviews"]), 3)
                self.assertIn("outside", self.log["rejected"]["eat"])
        spans = self.run_review(
            [event], *answers, judgment("partial", start=0.25, end=1.5), offset=5
        )
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(6.25, 7.5)])
        whole = Event("eat", "sound_effect", 6, 8, "chewing")
        self.assertEqual(
            [(e.start_time, e.end_time) for e in subtract([whole], spans)],
            [(6, 6.25), (7.5, 8)],
        )

    def test_no_overlap_recovery_for_weak_copied_contaminated_or_mistimed_claims(self):
        event = Event("eat", "sound_effect", 1, 3, "chewing")
        proposal = claim(end=3)
        for observations, row in [
            ([heard()], claim(end=3, quality=0.69)),
            ([heard()], claim(end=3, confidence=0.79)),
            ([heard()], claim(end=3, evidence="chewing")),
            ([heard()], claim(end=2)),
            ([heard()], claim(end=1.2)),
            ([heard()], claim(start=0.7, end=1.4)),
            ([heard(start=0.2)], proposal),
            ([heard(end=2.95)], proposal),
            ([heard(), heard(2, 2.1, "words", "speech")], proposal),
            ([heard(), heard(1.2, 1.5, "notes", "music")], proposal),
        ]:
            with self.subTest(observations=observations, row=row):
                self.assertFalse(
                    self.run_review(
                        [event],
                        json.dumps({"sounds": observations}),
                        json.dumps({"covered": [row]}),
                    )
                )
                self.assertEqual(len(self.log["reviews"]), 2)
                self.assertNotIn("boundary_check", self.log)

    def test_one_boundary_check_per_window_across_batches_after_regular_matches(self):
        events = [Event(str(i), "sound_effect", 1, 3, "chewing") for i in range(5)]
        answers = [
            json.dumps({"sounds": [heard()]}),
            json.dumps({"covered": [claim(id="0", end=3, confidence=0.85)]}),
        ]
        spans = self.run_review(
            events,
            *answers,
            json.dumps({"covered": [claim(id="4", end=3)]}),
            judgment(),
            offset=5,
        )
        self.assertEqual([s["id"] for s in spans], ["4"])
        self.assertEqual(len(self.log["reviews"]), 4)
        self.assertEqual(self.log["boundary_check"]["id"], "4")
        # A lower-confidence in-bounds claim reserves the observation first.
        spans = self.run_review(
            events,
            *answers,
            json.dumps({"covered": [claim(id="4", start=1, end=3, confidence=0.81)]}),
            offset=5,
        )
        self.assertEqual([s["id"] for s in spans], ["4"])
        self.assertNotIn("boundary_check", self.log)
        self.assertEqual(len(self.log["reviews"]), 3)

    def test_recheck_disjoint_clean_ranges_and_isolate_a_failed_review(self):
        spans = self.run_review(
            [self.event],
            json.dumps(
                {
                    "sounds": [
                        heard(),
                        heard(2, 3, "notes", "music"),
                        heard(3, 4, "words", "speech"),
                    ]
                }
            ),
            json.dumps({"covered": [claim()]}),
            judgment("partial", start=0.3, end=1.2),
            RuntimeError("listener failed"),
            offset=6,
        )
        self.assertEqual(
            [r["window_interval"] for r in self.log["reviews"][2:]],
            [[0.5, 2], [4, 5.9]],
        )
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(6.8, 7.7)])
        self.assertIn("listener failed", self.log["error"])

    def test_quiet_layer_is_blind_and_needs_independent_confirmation(self):
        events = [
            Event("bed", "sound_effect", 0, 6, "distant chirps", volume_db=-22),
            Event("passing", "sound_effect", 0.5, 6, "high-speed train", volume_db=-2),
        ]
        spans = self.run_review(
            events,
            json.dumps({"sounds": [heard(0, 6, "sustained horn")]}),
            json.dumps(
                {
                    "sounds": [
                        heard(0, 6, "sustained horn"),
                        heard(0.1, 1.6, "distant chirps"),
                    ]
                }
            ),
            json.dumps(
                {
                    "covered": [
                        claim(
                            id="bed",
                            index=1,
                            start=0.1,
                            end=1.6,
                            evidence="Thin whistles",
                        )
                    ]
                }
            ),
            judgment(
                "compatible", evidence="A series of light, irregular pitched tweets"
            ),
        )
        second, proposal, last = self.log["reviews"][1:]
        self.assertTrue(second["quiet_pass"])
        for text in ("distant chirps", "high-speed train", "sustained horn"):
            self.assertNotIn(text, second["question"])
        observations = json.loads(proposal["question"].removeprefix(REVIEW))["sounds"]
        self.assertEqual(
            [(o["index"], o["sound"]) for o in observations],
            [(0, "sustained horn"), (1, "distant chirps")],
        )
        self.assertEqual(last["window_interval"], [0.1, 1.6])
        self.assertEqual([s["id"] for s in spans], ["bed"])

    def test_optional_listen_failure_does_not_erase_the_first_inventory(self):
        events = [
            self.event,
            Event("bed", "sound_effect", 0, 6, "rustling", volume_db=-20),
        ]
        spans = self.run_review(
            events,
            json.dumps({"sounds": [heard()]}),
            RuntimeError("secondary listen failed"),
            json.dumps({"covered": [claim(start=0.5)]}),
        )
        self.assertEqual([s["id"] for s in spans], ["eat"])
        self.assertIn("secondary listen failed", self.log["warnings"][0])
        self.assertNotIn("error", self.log)

    def test_split_gap_origins_survive_to_planning_without_altering_pending(self):
        protected = Event("eat_part1", "sound_effect", 0, 0.5, "crunch")
        events = [protected, self.event]
        self.services.render.side_effect = lambda _, args, wav: sf.write(
            wav, self.x, self.rate
        )
        self.services.listen.side_effect = [
            json.dumps({"sounds": [heard()]}),
            json.dumps({"covered": [claim()]}),
            judgment("same", start=1, end=2),
        ]
        expert = SoundEffectExpert(self.services, self.out)
        pending, segments = expert.video_first(events, "in.mp4", 6, 42)
        self.assertEqual(pending, Plan.read(self.out / "pending.jsonl").events)
        self.assertEqual(pending, subtract(events, segments[0]["accepted"]))
        self.assertEqual(
            [e.id for e in pending], ["eat_part1", "eat_part2", "eat_part3"]
        )
        self.assertEqual(
            expert.residual_origins, {"eat_part2": self.event, "eat_part3": self.event}
        )
        self.assertEqual(
            [(e.start_time, e.end_time) for e in pending],
            [(0, 0.5), (0.5, 1.5), (2.5, 6)],
        )
        expert.video_first(events, None, 6, 42)
        self.assertEqual(expert.residual_origins, {})
