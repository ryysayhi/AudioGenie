"""Blind-listening prompts and IDs must not manufacture matching evidence."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.plan import Event, Plan
from audiogenie.sound_effect import (
    LISTEN,
    REVIEW,
    VERIFY,
    SoundEffectExpert,
    review_window,
    subtract,
)


def heard(*labels):
    return json.dumps(
        {"sounds": [dict(start=0, end=1, sound=label) for label in labels]}
    )


def match(index, evidence="Soft irregular patter", **overrides):
    return dict(
        dict(
            id="rain",
            index=index,
            start=0,
            end=1,
            quality=0.9,
            confidence=0.95,
            evidence=evidence,
        ),
        **overrides,
    )


def claimed(*matches):
    return json.dumps({"covered": matches, "rejected": {}})


def check(verdict="same", **keywords):
    return dict(
        dict(
            pair=0,
            verdict=verdict,
            confidence=0.9,
            evidence="Repeated fast hollow taps with long ringing",
        ),
        **keywords,
    )


def judgments(*checks):
    return json.dumps(dict(checks=checks))


@mock.patch(
    "audiogenie.sound_effect.clipping_info", new=lambda _: {"clipping_risk": False}
)
@mock.patch(
    "audiogenie.sound_effect.media.signal_info", return_value=dict(peak_dbfs=-20)
)
class V2AEvidence(TestCase):
    def setUp(self):
        self.events = [Event("rain", "sound_effect", 0, 1, "steady rain")]
        self.services = mock.Mock(available={"MMAudio", "listener"})
        self.log = {}

    def review(self, *replies):
        self.services.listen.side_effect = replies
        return review_window(
            self.services, Path("clip.wav"), self.events, 0, 1, 0.8, self.log
        )

    def test_prompts_use_field_definitions_only(self, _signal):
        for literal in (
            "brief acoustic evidence",
            "what was heard",
            "0.0",
            "0.1",
            "0.2",
            "0.5",
            "0.9",
        ):
            self.assertNotIn(literal, LISTEN + REVIEW)
        self.assertTrue(LISTEN.startswith("Listen without"))
        self.assertTrue(REVIEW.startswith("Listen again to this WAV"))

    def test_invalid_inventory_reheard_then_matched(self, _signal):
        result = self.review(
            heard(" BRIEF  acoustic evidence. "),
            heard("steady rain"),
            claimed(match(0)),
        )
        self.assertEqual([s["id"] for s in result], ["rain"])
        self.assertIn("error", self.log["reviews"][0])
        self.assertEqual(len(self.log["reviews"]), 3)

    def test_preserve_original_indices_and_reject_copied_evidence(self, _signal):
        result = self.review(
            heard("brief acoustic evidence", "steady rain"),
            claimed(match(0), match(1, " What was heard!"), match(1)),
        )
        self.assertEqual([s["index"] for s in result], [1])
        sent = json.loads(self.log["reviews"][1]["question"].removeprefix(REVIEW))
        self.assertEqual(
            sent["sounds"], [dict(index=1, start=0, end=1, sound="steady rain")]
        )

    def test_no_reused_index_and_no_lowered_score_thresholds(self, _signal):
        result = self.review(
            heard("sound description", "steady rain"),
            claimed(match(0), match(1, confidence=0.79), match(1, quality=0.69)),
        )
        self.assertFalse(result)
        self.assertIn("rain", self.log["rejected"])

    def test_all_match_placeholders_request_one_recheck(self, _signal):
        result = self.review(
            heard("steady rain"),
            claimed(match(0, "what was heard")),
            claimed(match(0, "evidence")),
        )
        self.assertFalse(result)
        self.assertEqual(len(self.log["reviews"]), 3)
        self.assertIn("rain", self.log["rejected"])
        self.assertIn("error", self.log["reviews"][-1])
        self.assertNotIn("error", self.log)

    def test_all_inventory_placeholders_leave_original_pending(self, _signal):
        self.services.listen.return_value = heard("brief acoustic evidence", "...")
        with (
            TemporaryDirectory() as tmp,
            mock.patch("audiogenie.sound_effect.media.validate_wav", return_value=1),
        ):
            out = Path(tmp)
            pending, mix = SoundEffectExpert(self.services, out).video_first(
                self.events, "in.mp4", 1, 42
            )
            self.assertEqual(pending, self.events)
            self.assertFalse(mix)
            self.assertEqual(Plan.read(out / "pending.jsonl").events, self.events)
            self.assertEqual(self.services.listen.call_count, 2)
            record = json.loads((out / "v2a.json").read_text())[0]
            self.assertFalse(record["accepted"])
            self.assertNotIn("error", record)
            self.assertIn("rain", record["rejected"])

    def test_rejects_verbatim_and_long_near_copies(self, _signal):
        plan = "A busy outdoor market full of shoppers, footsteps and continuous crowd chatter."
        self.events = [Event("rain", "sound_effect", 0, 1, plan)]
        for copy in (plan, plan.upper().replace(",", " "), plan.replace("busy ", "")):
            with self.subTest(copy=copy):
                self.assertFalse(
                    self.review(heard("engine idling"), claimed(match(0, copy)))
                )
                self.assertIn("repeats", self.log["rejected"]["rain"])
                self.assertEqual(len(self.log["reviews"]), 2)
                self.assertNotIn("error", self.log)

    def test_blind_class_labels_and_generic_noise_do_not_cover_effects(self, _signal):
        for label in ("music", "female singing", "background noise", "speech"):
            with self.subTest(label=label):
                self.assertFalse(self.review(heard(label)))
                self.assertIn(label, self.log["rejected"]["rain"])
                self.assertNotIn("error", self.log)
                self.assertEqual(len(self.log["reviews"]), 1)

    def test_subtract_only_overlap_with_music_and_singing(self, _signal):
        inventory = json.dumps(
            dict(
                sounds=[
                    dict(start=0, end=1, kind="effect", sound="steady rain"),
                    dict(
                        start=0.2,
                        end=0.5,
                        kind="music",
                        sound="rhythmic instrumental notes",
                    ),
                    dict(start=0.4, end=0.7, kind="singing", sound="pitched vocal"),
                ]
            )
        )
        spans = self.review(inventory, claimed(match(0), match(1), match(2)))
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(0, 0.2), (0.7, 1)])
        self.assertEqual(
            [(e.start_time, e.end_time) for e in subtract(self.events, spans)],
            [(0.2, 0.7)],
        )
        self.assertEqual(len(self.log["rejections"]), 4)
        self.assertFalse(self.log["rejected"])

    def test_bad_cross_source_association_compared_on_original_wav(self, _signal):
        self.events = [Event("people", "sound_effect", 0, 1, "busy crowd at a market")]
        for label in ("water flowing", "engine idling"):
            with self.subTest(label=label):
                self.assertFalse(
                    self.review(
                        heard(label),
                        claimed(
                            match(
                                0,
                                "Many voices and chatter",
                                id="people",
                                start=0.1,
                                end=0.8,
                            )
                        ),
                        judgments(
                            check(
                                "different", evidence="Continuous low drone, no voices"
                            )
                        ),
                    )
                )
                self.assertIn("different", self.log["rejected"]["people"])
                reviews = self.log["reviews"]
                self.assertEqual([r["wav"] for r in reviews], ["clip.wav"] * 3)
                payload = json.loads(reviews[-1]["question"].removeprefix(VERIFY))
                self.assertEqual(
                    payload,
                    [
                        dict(
                            pair=0,
                            start=0.1,
                            end=0.8,
                            observation=label,
                            action=self.events[0].description,
                        )
                    ],
                )
                self.assertNotIn("Many voices", reviews[-1]["question"])

    def test_pair_id_and_local_clock_bind_verification(self, _signal):
        self.events.append(Event("tap", "sound_effect", 0.2, 0.5, "woodpecker"))
        self.services.listen.side_effect = [
            heard("Low rustling", "high knocks"),
            claimed(
                match(0),
                match(
                    1,
                    id="tap",
                    evidence="A short series of hard hits",
                    start=0.2,
                    end=0.5,
                ),
            ),
            judgments(
                check("same", pair=1, confidence=0.82), check("uncertain", pair=0)
            ),
        ]
        spans = review_window(
            self.services, Path("clip.wav"), self.events, 5, 1, 0.8, self.log
        )
        self.assertEqual(
            [
                (s["id"], s["index"], s["start"], s["end"], s["confidence"])
                for s in spans
            ],
            [("tap", 1, 5.2, 5.5, 0.82)],
        )
        self.assertEqual(spans[0]["verification"]["pair"], 1)
        self.assertIn("uncertain", self.log["rejected"]["rain"])

    def test_broad_inventory_is_checked_on_local_audio_only(self, _signal):
        events = [
            Event("hit", "sound_effect", 0.5, 1.5, "a hard impact"),
            Event("roll", "sound_effect", 2, 3, "rolling on felt"),
            Event("tap", "sound_effect", 4, 5, "a quiet tap"),
        ]
        self.services.listen.side_effect = [
            json.dumps({"sounds": [dict(start=0, end=5, sound="rapid clacking")]}),
            claimed(
                match(0, id="hit", start=0.5, end=1),
                match(0, id="roll", start=2, end=3),
                match(0, id="tap", start=4, end=5),
            ),
            judgments(check("same")),
            judgments(check("different")),
        ]
        data = np.zeros(5 * 8000, dtype="float32")
        data[4200] = 0.5
        data[16100] = 0.8
        with TemporaryDirectory() as tmp:
            wav = Path(tmp) / "test.wav"
            sf.write(wav, data, 8000, subtype="FLOAT")
            dest = Path(tmp) / "new" / "v2a"
            spans = review_window(
                self.services, wav, events, 8, 5, 0.8, self.log, clip_dir=dest
            )
            self.assertEqual(list(wav.parent.glob("*.wav")), [wav])
            self.assertEqual(
                [(s["id"], s["start"], s["end"]) for s in spans], [("hit", 8.5, 9)]
            )
            self.assertIn("different", self.log["rejected"]["roll"])
            self.assertIn("No audible signal", self.log["rejected"]["tap"])
            first, second = self.log["reviews"][2:]
            for review, a, b in ((first, 0.5, 1), (second, 2, 3)):
                self.assertEqual(review["window_interval"], [a, b])
                self.assertEqual(Path(review["wav"]).parent, dest)
                clip, rate = sf.read(review["wav"])
                np.testing.assert_array_equal(clip, data[int(a * rate) : int(b * rate)])
                pair = json.loads(review["question"].removeprefix(VERIFY))[0]
                self.assertEqual((pair["start"], pair["end"]), (0, b - a))
            np.testing.assert_array_equal(sf.read(wav)[0], data)

    def test_fail_closed_for_unreliable_verification(self, _signal):
        for checks in (
            [],
            [check(pair=True)],
            [check(), check()],
            [check(confidence=0.79)],
            [check(evidence="evidence")],
            [check(evidence="steady rain")],
            [check(evidence="sharp ticks")],
            [check("contaminated")],
        ):
            with self.subTest(checks=checks):
                self.assertFalse(
                    self.review(
                        heard("sharp ticks"), claimed(match(0)), judgments(*checks)
                    )
                )
                self.assertIn("rain", self.log["rejected"])
                self.assertNotIn("error", self.log)

    def test_plausible_foley_keeps_acoustic_cues_without_a_source_guess(self, _signal):
        label = (
            "Rapid percussive clicks, resembling a mechanical typewriter or a ratchet, "
            "with brief metallic resonance and short decay."
        )
        sound = (
            "Rapid percussive clicks, with brief metallic resonance and short decay."
        )
        event = Event("hit", "sound_effect", 0, 1, "billiard balls clattering")
        self.services.listen.side_effect = [
            heard(label),
            claimed(match(0, "multiple sharp attacks", id="hit")),
            judgments(
                check(
                    "compatible",
                    evidence="irregular tight impacts with a short ringing tail",
                )
            ),
        ]
        with TemporaryDirectory() as tmp:
            wav = Path(tmp) / "cue.wav"
            x = np.zeros(8000)
            x[[800, 1480, 1700]] = 0.4
            sf.write(wav, x, 8000)
            spans = review_window(self.services, wav, [event], 0, 1, 0.8, self.log)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["verification"]["verdict"], "compatible")
        self.assertFalse(subtract([event], spans))
        self.assertEqual(self.log["observations"][0]["sound"], label)
        for row in self.log["reviews"][1:]:
            self.assertIn(sound, row["question"])
            self.assertNotIn("typewriter", row["question"])

    def test_partial_fits_both_clocks_without_taking_the_missing_action(self, _signal):
        self.services.listen.side_effect = [
            json.dumps({"sounds": [dict(start=0, end=5, sound="sharp taps")]}),
            claimed(match(0, "several hard plastic strikes", id="hit", start=2, end=3)),
            judgments(check("partial", start=0.125, end=0.625)),
        ]
        with TemporaryDirectory() as tmp:
            wav = Path(tmp) / "window.wav"
            x = np.zeros(40000)
            x[18000] = 0.4
            sf.write(wav, x, 8000)
            event = Event("hit", "sound_effect", 2, 3, "hard impact then rolling")
            spans = review_window(self.services, wav, [event], 8, 5, 0.8, self.log)
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(10.125, 10.625)])
        whole = Event("hit", "sound_effect", 10, 11, event.description)
        pending = subtract([whole], spans)
        self.assertEqual(
            [(e.start_time, e.end_time) for e in pending], [(10, 10.125), (10.625, 11)]
        )

    def test_weak_or_unbounded_substitutions_are_rejected(self, _signal):
        with TemporaryDirectory() as tmp:
            wav = Path(tmp) / "window.wav"
            x = np.zeros(8000)
            x[1400] = 0.4
            sf.write(wav, x, 8000)
            for answer in (
                check("compatible", confidence=0.79),
                check("compatible", evidence=""),
                check("different"),
                check("uncertain"),
                check("contaminated"),
                check("partial"),
                check("partial", start=0.1, end=0.1),
                check("partial", start=0, end=1),
                check("partial", start=0.1, end=1.2),
                check("partial", start=0.6, end=0.9),
                check("compatible", start=0.7, end=0.8),
            ):
                with self.subTest(answer=answer):
                    self.services.listen.side_effect = [
                        heard("percussive clicks"),
                        claimed(match(0)),
                        judgments(answer),
                    ]
                    self.assertFalse(
                        review_window(
                            self.services, wav, self.events, 0, 1, 0.8, self.log
                        )
                    )

    def test_partial_acceptance_does_not_disable_unrelated_video_retries(self, _signal):
        event = Event("hit", "sound_effect", 0, 1, "billiard impacts")
        later = Event("roll", "sound_effect", 1, 2, "rolling")
        self.services.listen.side_effect = [
            json.dumps({"sounds": [dict(start=0, end=2, sound="sharp taps")]}),
            claimed(match(0, "a succession of impacts", id="hit")),
            judgments(check("compatible")),
        ]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.services.render.side_effect = lambda _, args, wav: sf.write(
                wav, np.ones(16000) * 0.2, 8000
            )
            expert = SoundEffectExpert(self.services, out)
            pending, mix = expert.video_first([event, later], "in.mp4", 2, 42)
            self.assertEqual(pending, [later])
            self.assertEqual(Plan.read(out / "pending.jsonl").events, [later])
            self.assertEqual(mix[0]["covers"], ["hit"])
            self.assertIsNotNone(expert.retry_window(later, pending))
            self.assertIsNone(expert.retry_window(event, []))
            overlap = Event("tap", "sound_effect", 0.9, 1.2, "tap")
            self.assertIsNone(expert.retry_window(overlap, []))

    def test_service_error_during_verification_preserves_other_matches(self, _signal):
        self.events.append(Event("clap", "sound_effect", 0, 1, "clap"))
        spans = self.review(
            heard("rustling", "clap"),
            claimed(match(0), match(1, id="clap", evidence="sharp clap")),
            RuntimeError("listener offline"),
        )
        self.assertEqual([s["id"] for s in spans], ["clap"])
        self.assertIn("listener offline", self.log["error"])
        self.assertIn("listener offline", self.log["rejected"]["rain"])
