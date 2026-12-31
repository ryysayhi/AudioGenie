"""Motion refinement must preserve time, channels, and the original recording."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import soundfile as sf

from audiogenie.dynamics import motion_direction, shape_motion
from audiogenie.plan import Event


class TestDynamics(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "take.wav"
        self.target = self.source.with_name("edit.wav")
        self.rate = 4000
        self.samples = np.sin(np.arange(4 * self.rate) * 0.25).astype("float32") * 0.8
        sf.write(self.source, self.samples, self.rate, subtype="FLOAT")
        self.event = Event("car", "sound_effect", 0, 4, "An engine grows louder.")
        self.node = dict(
            type="generation",
            model="MMAudio",
            args={},
            wav=str(self.source),
            evaluation=dict(
                action="retry",
                observations="Engine rumble with steady loudness and timbre.",
                issues=["alignment", "reviewer_retry"],
                scores=dict(quality=0.9, aesthetics=0.8, alignment=0.3),
            ),
        )

    def test_only_unambiguous_motion_of_the_current_slot(self):
        full = replace(
            self.event, end_time=8, description="An engine approaches and recedes."
        )
        self.assertIsNone(motion_direction(full, self.node, None))
        self.assertEqual(motion_direction(self.event, self.node, full), "rise")
        tail = replace(self.event, start_time=4, end_time=8, description="由近及远")
        self.assertEqual(motion_direction(tail, self.node, full), "fall")
        gap = replace(self.event, start_time=1)
        self.assertIsNone(motion_direction(gap, self.node, full))
        for description in (
            "A steady motor at constant volume.",
            "A slow crescendo followed by a bang.",
            "A hum with a rising pitch.",
            "Wind with a fade out at the end.",
            "No crescendo.",
        ):
            event = replace(self.event, description=description)
            self.assertIsNone(motion_direction(event, self.node, None), description)

    def test_bad_source_or_unrelated_defect_cannot_be_repaired(self):
        report = self.node["evaluation"]
        for updates in (
            dict(scores=dict(report["scores"], alignment=0.0)),
            dict(scores=dict(report["scores"], aesthetics=0.6)),
            dict(issues=[*report["issues"], "quality"]),
            dict(observations="Steady electronic static instead of an engine."),
            dict(action="AudioSep"),
        ):
            node = dict(self.node, evaluation=dict(report, **updates))
            self.assertIsNone(motion_direction(self.event, node, None))
        for updates in (
            dict(model="CosyVoice2"),
            dict(type="refinement"),
            dict(args={"video": "clip.mp4"}),
        ):
            node = dict(self.node, **updates)
            self.assertIsNone(motion_direction(self.event, node, None))
        speech = replace(self.event, audio_type="speech")
        self.assertIsNone(motion_direction(speech, self.node, None))

    def test_measured_motion_and_silent_gaps_prevent_a_second_ramp(self):
        for ramp in (
            np.linspace(0.2, 1, len(self.samples)),
            np.linspace(1, 0.2, len(self.samples)),
            np.r_[np.ones(self.rate), np.zeros(self.rate * 2), np.ones(self.rate)],
            np.zeros_like(self.samples),
        ):
            sf.write(self.source, self.samples * ramp, self.rate, subtype="FLOAT")
            self.assertIsNone(motion_direction(self.event, self.node, None))

    def test_ramp_preserves_stereo_timing_and_never_boosts(self):
        stereo = np.stack([self.samples, -self.samples], axis=1)
        sf.write(self.source, stereo, self.rate, subtype="FLOAT")
        original = self.source.read_bytes()
        for direction, sign in [("rise", 1), ("fall", -1)]:
            metadata = shape_motion(self.source, self.target, direction)
            json.dumps(metadata, allow_nan=False)
            self.assertEqual(metadata["direction"], direction)
            self.assertLess(abs(metadata["before_delta_db"]), 0.1)
            self.assertGreater(metadata["after_delta_db"] * sign, 14)
            audio, rate = sf.read(self.target)
            self.assertEqual(rate, self.rate)
            self.assertEqual(audio.shape, stereo.shape)
            self.assertTrue(np.all(np.abs(audio) <= np.abs(stereo)))
            np.testing.assert_array_equal(np.sign(audio), np.sign(stereo))
            np.testing.assert_array_equal(audio[:, 0], -audio[:, 1])
            self.assertEqual(self.source.read_bytes(), original)

    def test_invalid_repairs_do_not_write(self):
        with self.assertRaises(ValueError):
            shape_motion(self.source, self.source, "rise")
        with self.assertRaises(ValueError):
            shape_motion(self.source, self.target, "other")
        self.samples[50] = np.nan
        sf.write(self.source, self.samples, self.rate, subtype="FLOAT")
        with self.assertRaises(ValueError):
            shape_motion(self.source, self.target, "fall")
        self.assertFalse(self.target.exists())
