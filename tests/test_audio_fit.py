import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie import media
from audiogenie.plan import Event


def event(kind, seconds, start=0.0):
    return Event("t", kind, start, start + seconds, "test", volume_db=0)


class TestAudioFit(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / "source.wav"
        self.target = self.folder / "fitted.wav"

    def write(self, samples, rate=16000):
        sf.write(self.source, samples, rate, subtype="FLOAT")

    def test_signal_metrics_across_blocks_and_quiet_channels(self):
        data = np.zeros((150000, 2))
        data[70000:80000, 1] = 2**-25
        self.write(data)
        info = media.signal_info(self.source)
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["duration"], 150000 / 16000)
        self.assertEqual(info["leading_silence"], 70000 / 16000)
        self.assertEqual(info["trailing_silence"], 70000 / 16000)
        self.assertAlmostEqual(info["peak_dbfs"], 20 * math.log10(2**-25))
        self.assertAlmostEqual(
            info["rms_dbfs"], 20 * math.log10(np.sqrt(np.mean(data**2)))
        )
        self.assertEqual(media.validate_wav(self.source), info["duration"])

    def test_bad_waveforms_are_rejected_consistently(self):
        for bad in (
            np.array([]),
            np.zeros(12),
            np.array([0.1, np.nan]),
            np.array([np.inf]),
        ):
            self.write(bad)
            for check in (media.signal_info, media.validate_wav):
                with self.subTest(bad=bad, check=check), self.assertRaises(ValueError):
                    check(self.source)

    def test_fits_without_copying_or_padding(self):
        self.write(np.ones(3200) * 0.02)
        for kind in ("speech", "music", "song", "sound_effect"):
            fit = media.fit_take(self.source, self.target, event(kind, 0.2, start=2.2))
            self.assertEqual(fit["wav"], str(self.source))
            self.assertEqual(fit["fit"], "original")
            self.assertFalse(self.target.exists())
        short = media.fit_take(self.source, self.target, event("speech", 0.8))
        self.assertEqual(short["duration"], 0.2)
        self.assertEqual(short["requested_duration"], 0.8)
        self.assertFalse(self.target.exists())

    def test_isolated_impact_keeps_attack_decay_and_stereo(self):
        data = np.zeros((16000, 2), dtype="float32")
        data[10:50] = 0.001
        data[12000:12003, 0] = [0.9, -0.4, 0.1]
        data[12000:12003, 1] = -data[12000:12003, 0]
        self.write(data)
        raw = self.source.read_bytes()
        target_event = event("sound_effect", 0.2, start=1.5)
        fit = media.fit_take(self.source, self.target, target_event)
        self.assertEqual(self.source.read_bytes(), raw)
        self.assertEqual(fit["fit"], "energy_crop")
        self.assertEqual(fit["wav"], str(self.target))
        self.assertEqual(fit["source_duration"], 1.0)
        self.assertEqual(fit["duration"], 0.2)
        self.assertAlmostEqual(fit["offset"], 0.75 - 0.015)
        result, rate = sf.read(fit["wav"])
        offset = round(fit["offset"] * rate)
        np.testing.assert_array_equal(result, data[offset : offset + 3200])
        self.assertFalse((self.folder / "second.wav").exists())
        again = media.fit_take(self.target, self.folder / "second.wav", target_event)
        self.assertEqual(again["fit"], "original")
        self.assertEqual(again["wav"], fit["wav"])
        json.dumps(fit, allow_nan=False)

    def test_energy_outweighs_one_loud_sample(self):
        data = np.zeros(16000)
        data[400] = 0.99
        data[12800:] = 0.15
        self.write(data)
        fit = media.fit_take(self.source, self.target, event("sound_effect", 0.2))
        self.assertGreaterEqual(fit["offset"], 0.799)
        fitted, _ = sf.read(self.target)
        self.assertGreaterEqual(np.sum(fitted**2), np.sum(data[12800:] ** 2) * 0.995)

    def test_a_complete_early_attack_wins_a_close_energy_comparison(self):
        sr = 8000
        # The later texture has slightly more energy than the first transient.
        hit = np.zeros(sr)
        hit[200:1000] = np.linspace(0.8, 0.0, 800)
        bed = np.full(sr, np.sqrt(np.mean(hit**2)) * 1.04)
        self.write(np.r_[hit, bed], sr)
        goal = event("sound_effect", 1)
        fit = media.fit_take(self.source, self.target, goal, prefer_attack=True)
        self.assertEqual((fit["fit"], fit["offset"]), ("attack_crop", 0.0))
        np.testing.assert_array_equal(sf.read(self.target)[0], hit.astype("float32"))
        ordinary = media.fit_take(self.source, self.target, goal)
        self.assertEqual(ordinary["fit"], "energy_crop")
        # An energy crop allows up to 15 ms of lead-in. Video is sample locked.
        self.assertGreaterEqual(ordinary["offset"], 0.985)
        video = media.fit_take(
            self.source, self.target, goal, prefer_attack=True, video_offset=1
        )
        self.assertEqual((video["fit"], video["offset"]), ("video_crop", 1.0))

    def test_attack_preference_cannot_displace_a_stronger_or_sustained_sound(self):
        sr = 8000
        for level, tail in [(0.2, 0.0), (0.1, 0.095)]:
            x = np.full(2 * sr, level)
            x[:sr] = tail
            x[:20] = 0.5
            self.write(x, sr)
            result = media.fit_take(
                self.source, self.target, event("sound_effect", 1), prefer_attack=True
            )
            self.assertEqual(result["fit"], "energy_crop")
            self.assertGreaterEqual(result["offset"], 0.985)
            ordinary = media.fit_take(self.source, self.target, event("sound_effect", 1))
            self.assertEqual(result["offset"], ordinary["offset"])

    def test_music_and_song_keep_the_beginning(self):
        data = np.zeros(16000)
        data[300] = 0.5
        data[8000] = 0.95
        self.write(data)
        for kind in ("music", "song"):
            fit = media.fit_take(self.source, self.target, event(kind, 0.25))
            self.assertEqual(fit["fit"], "crop")
            self.assertEqual(fit["offset"], 0)
            self.assertEqual(fit["duration"], 0.25)
            np.testing.assert_array_equal(sf.read(fit["wav"])[0], data[:4000])

    def test_video_crop_does_not_use_a_different_picture_or_overwrite_source(self):
        self.write(np.full(16000, 0.1))
        before = self.source.read_bytes()
        fx = event("sound_effect", 0.25)
        for offset in (0.8, -0.1, float("nan")):
            with self.assertRaises(ValueError):
                media.fit_take(self.source, self.target, fx, video_offset=offset)
        with self.assertRaises(ValueError):
            media.fit_take(self.source, self.source, fx, video_offset=0)
        with self.assertRaises(ValueError):
            media.fit_take(
                self.source, self.target, event("speech", 0.25), video_offset=0.1
            )
        self.assertEqual(self.source.read_bytes(), before)

    def test_long_speech_preserves_pitch_and_is_not_sped_up_twice(self):
        signal = 0.2 * np.sin(2 * np.pi * 440 * np.arange(32000) / 16000)
        self.write(np.column_stack((signal, signal)))
        speech = event("speech", 0.5, start=0.25)
        fit = media.fit_take(self.source, self.target, speech)
        self.assertEqual(fit["tempo"], 4.0)
        self.assertEqual(fit["fit"], "tempo")
        self.assertLessEqual(fit["duration"], speech.duration)
        self.assertGreater(fit["duration"], speech.duration * 0.9)
        audio, rate = sf.read(fit["wav"])
        self.assertEqual(fit["duration"], len(audio) / rate)
        peak = np.argmax(np.abs(np.fft.rfft(audio[:, 0]))) * rate / len(audio)
        self.assertAlmostEqual(peak, 440, delta=4)
        segment = {**vars(speech), "wav_file": fit["wav"]}
        with mock.patch.object(media, "ffmpeg", wraps=media.ffmpeg) as render:
            final = media.mix([segment], 1.0, self.folder)
        self.assertNotIn("atempo=", str(render.call_args_list))
        mixed, mix_rate = sf.read(final["audio"])
        self.assertEqual(mix_rate, rate)
        start = round(mix_rate * speech.start_time)
        np.testing.assert_allclose(mixed[start : start + len(audio)], audio, atol=2e-7)

    def test_trim_preserves_short_onsets_and_quiet_audio(self):
        data = np.zeros(16000)
        data[320] = 2**-25
        data[12000:13000] = 2**-25
        self.write(data)
        media.process(self.source, "trim", self.target)
        np.testing.assert_array_equal(sf.read(self.target)[0], data[160:])
        self.assertAlmostEqual(media.signal_info(self.target)["leading_silence"], 0.01)

    def test_alias_cannot_overwrite_the_source(self):
        self.write(np.ones(16000))
        self.target.symlink_to(self.source)
        for target in (self.source, self.target):
            with self.assertRaises(ValueError):
                media.fit_take(self.source, target, event("sound_effect", 0.1))
        self.assertEqual(media.validate_wav(self.source), 1)
