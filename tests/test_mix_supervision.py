"""Offline regression coverage for signal-only mix decisions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

import numpy as np
import soundfile as sf

from audiogenie import media
from audiogenie.mix_supervision import (
    LOCAL_DUCK,
    MAX_BOOST,
    MAX_DUCK,
    MAX_EFFECT_DUCK,
    MAX_TRUE_PEAK,
    Stem,
    _balance,
    _effect_fades,
    _joins,
    render,
)


def signal(frames, amplitude=0.1):
    x = np.random.default_rng(frames).uniform(-amplitude, amplitude, (frames, 2))
    return x.astype("float32")


class MixSupervision(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_sustained_fill_into_video_across_both_edges(self):
        rate = 48000
        # The video recording contains a masked gap for the text fill.
        v = dict(
            audio_type="sound_effect",
            accepted=[
                dict(id="train", start=0, end=0.5, volume_db=0),
                dict(id="train", start=2.5, end=3, volume_db=0),
            ],
        )
        video = signal(rate * 3, 0.02) * media._gain(v, 0, rate * 3, rate)
        fill = dict(id="train_part1", audio_type="sound_effect")
        source = signal(rate * 2, 0.5)
        path = self.folder / "mix.wav"
        trace = json.loads(
            render(
                [Stem(v, 0, video), Stem(fill, rate // 2, source)],
                3 * rate,
                rate,
                path,
                supervised=True,
            ).read_text()
        )
        self.assertEqual(len(trace["joins"]), 2)
        for decision in trace["joins"]:
            self.assertEqual(decision["reason"], "sustained_level_jump")
            self.assertLess(abs(decision["mix_after_step_db"]), 5)
            self.assertGreater(abs(decision["mix_before_step_db"]), 24)
        data, sr = sf.read(path)
        self.assertEqual(data.shape, (3 * sr, 2))
        self.assertLessEqual(trace["after"]["true_peak_dbtp"], MAX_TRUE_PEAK)

    def test_transient_or_different_event_cannot_trigger_level_matching(self):
        rate = 4000
        v = Stem(
            dict(accepted=[dict(id="bed", start=0, end=1)], audio_type="sound_effect"),
            0,
            signal(rate, 0.006),
        )
        transient = np.zeros((rate * 2, 2), dtype="float32")
        transient[5] = 0.99
        events = [
            Stem(dict(id="bed", audio_type="sound_effect"), rate, transient),
            Stem(dict(id="different", audio_type="sound_effect"), rate, signal(rate)),
            Stem(
                dict(id="bed_part2", audio_type="sound_effect"), rate, signal(rate // 4)
            ),
        ]
        before = [s.pcm.copy() for s in events]
        decisions = _joins([v, *events], rate)
        self.assertEqual([d["reason"] for d in decisions], ["transient", "short_event"])
        for stem, raw in zip(events, before):
            np.testing.assert_array_equal(stem.pcm, raw)

    def test_short_internal_fill_uses_both_video_neighbors_even_after_filter_delay(
        self,
    ):
        rate = 4000
        left = Stem(
            dict(audio_type="sound_effect", accepted=[dict(id="bed", start=0, end=1)]),
            0,
            signal(rate, 0.009),
        )
        right = Stem(
            dict(
                audio_type="sound_effect", accepted=[dict(id="bed", start=1.1, end=2.1)]
            ),
            4400,
            signal(rate, 0.01),
        )
        event = dict(id="bed_part2", audio_type="sound_effect", end_time=1.1)
        for n in (400, 300):
            raw = signal(n, 0.2)
            stem = Stem(event, rate, raw.copy())
            start, end = _joins([left, stem, right], rate)
            for d in (start, end):
                self.assertEqual(d["reason"], "short_gap_level_jump")
                self.assertGreater(d["before_delta_db"], 20)
                self.assertLess(abs(d["before_delta_db"] + d["correction_db"]), 5)
            self.assertEqual(end.get("tail_gap_s", 0), (400 - n) / rate)
            self.assertEqual(start["correction_db"], end["correction_db"])
            np.testing.assert_allclose(
                stem.pcm, raw * 10 ** (start["correction_db"] / 20), atol=1e-7
            )
        # One neighbor is insufficient, and a real burst between two matching
        # neighbors must keep its attack even without a high crest factor.
        hit = np.zeros((400, 2), dtype="float32")
        hit[170:230] = 0.5
        for raw, neighbors in ((signal(400), [left]), (hit, [left, right])):
            stem = Stem(event, rate, raw.copy())
            self.assertTrue(
                all(d["correction_db"] == 0 for d in _joins([*neighbors, stem], rate))
            )
            np.testing.assert_array_equal(stem.pcm, raw)

    def test_loud_motion_edge_adjusts_whole_fill_without_reversing_envelope(self):
        rate = 4000
        for motion, edge, start, anchor in (
            ("rise", "end", 0, 2),
            ("fall", "start", 1, 0),
        ):
            video = Stem(
                dict(
                    audio_type="sound_effect",
                    accepted=[dict(id="fx", start=anchor, end=anchor + 1)],
                ),
                anchor * rate,
                signal(rate, 0.01),
            )
            ramp = np.linspace(0.03, 0.35, rate * 2, dtype="float32")
            raw = np.column_stack([ramp, ramp])
            if motion == "fall":
                raw = raw[::-1]
            stem = Stem(
                dict(id="fx", audio_type="sound_effect", motion=motion),
                start * rate,
                raw.copy(),
            )
            (decision,) = _joins([video, stem], rate)
            self.assertEqual(decision["side"], edge)
            self.assertLess(decision["correction_db"], -10)
            np.testing.assert_allclose(
                stem.pcm, raw * 10 ** (decision["correction_db"] / 20), atol=1e-7
            )

    def test_preserve_natural_motion_without_a_repair_tag(self):
        rate = 4000
        for early in (True, False):
            anchor = 0 if early else 2
            video = Stem(
                dict(
                    audio_type="sound_effect",
                    accepted=[dict(id="pass", start=anchor, end=anchor + 1)],
                ),
                anchor * rate,
                signal(rate, 0.01),
            )
            raw = signal(2 * rate) * np.linspace(0.1, 1, 2 * rate)[:, None]
            if early:
                raw = raw[::-1]
            event = dict(id="pass", audio_type="sound_effect")
            stem = Stem(event, rate if early else 0, raw.copy())
            (decision,) = _joins([video, stem], rate)
            self.assertLess(decision["correction_db"], -10)
            np.testing.assert_allclose(
                stem.pcm, raw * 10 ** (decision["correction_db"] / 20), atol=1e-7
            )
            # A static fill still gets a short edge-only adjustment.
            flat = signal(2 * rate)
            stem = Stem(event, rate if early else 0, flat.copy())
            _joins([video, stem], rate)
            far = -1 if early else 0
            np.testing.assert_array_equal(stem.pcm[far], flat[far])

    def test_duck_pauses_recover_without_retiming(self):
        rate = 4000
        background = signal(4 * rate, 0.4)
        voice = signal(3 * rate, 0.03)
        voice[rate : 2 * rate] = 0
        stems = [
            Stem(dict(audio_type="music"), 0, background.copy()),
            Stem(dict(id="quiet", audio_type="speech"), rate // 2, voice.copy()),
        ]
        result, diagnostics = _balance(stems, background.shape, rate)
        d = diagnostics[0]
        self.assertGreater(d["after_margin_db"], d["before_margin_db"] + 10)
        self.assertEqual((d["start"], d["end"]), (0.5, 3.5))
        np.testing.assert_array_equal(result[: rate // 3], background[: rate // 3])
        np.testing.assert_array_equal(
            result[2 * rate : 2 * rate + 400], background[2 * rate : 2 * rate + 400]
        )
        np.testing.assert_array_equal(result[-rate // 4 :], background[-rate // 4 :])

    def test_overlapping_speakers_duck_the_bed_once(self):
        rate = 4000
        background = signal(2 * rate, 0.8)
        voice = signal(rate, 0.008)
        stems = [
            Stem(dict(audio_type="sound_effect"), 0, background.copy()),
            Stem(dict(id="a", audio_type="speech"), 0, voice.copy()),
            Stem(dict(id="b", audio_type="speech"), 0, -voice.copy()),
        ]
        result, diagnostics = _balance(stems, background.shape, rate)
        self.assertEqual([d["duck_db"] for d in diagnostics], [12.0, 12.0])
        np.testing.assert_allclose(
            result[:rate], background[:rate] * 10 ** (-12 / 20), atol=1e-7
        )

    def test_severe_masking_lifts_syllables_not_peaks_or_pauses(self):
        rate = 4000
        backing = signal(rate, 0.8)
        voice = signal(rate, 0.008)
        voice[rate // 2 : 3 * rate // 4] = 0
        voice[rate // 4] = [0.05, -0.03]
        stem = Stem(dict(audio_type="speech", volume_db=2), 0, voice.copy())
        _, (d,) = _balance(
            [Stem(dict(audio_type="music"), 0, backing), stem], backing.shape, rate
        )
        self.assertGreater(d["syllable_lift_rms_db"], 0)
        self.assertLessEqual(d["syllable_lift_rms_db"], 6.001)
        self.assertEqual(d["voice_gain_db"], MAX_BOOST)
        self.assertEqual(d["max_duck_db"], MAX_DUCK)
        self.assertLessEqual(
            np.max(abs(stem.pcm)), np.max(abs(voice)) * 10 ** (MAX_BOOST / 20) + 1e-7
        )
        self.assertFalse(stem.pcm[rate // 2 : 3 * rate // 4].any())

    def test_short_loud_effect_dips_only_under_overlapping_speech(self):
        rate = 4000
        backing = np.full((4 * rate, 2), 0.002, dtype="float32")
        backing[rate : rate + 800] = 0.16
        voice = np.full_like(backing, 0.06)
        voice[2 * rate : 3 * rate] = 0
        stem = Stem(dict(audio_type="speech", volume_db=-1), 0, voice)
        result, (d,) = _balance(
            [Stem(dict(audio_type="music"), 0, backing), stem], backing.shape, rate
        )
        self.assertEqual(d["duck_db"], 0)
        self.assertEqual(d["max_duck_db"], LOCAL_DUCK)
        self.assertGreater(d["after_margin_db"], d["before_margin_db"])
        np.testing.assert_array_equal(
            result[2 * rate : 3 * rate], backing[2 * rate : 3 * rate]
        )
        self.assertEqual(d["syllable_lift_rms_db"], 0)

    def test_masked_final_words_use_local_headroom_without_changing_clear_words(self):
        rate = 4000
        voice = np.full((3 * rate, 2), 0.1, dtype="float32")
        voice[rate : 2 * rate] = 0
        voice[2 * rate :] = 0.025
        backing = np.full_like(voice, 0.02)
        backing[2 * rate :] = 0.14
        stem = Stem(dict(audio_type="speech", volume_db=0), 0, voice.copy())
        _, (d,) = _balance(
            [Stem(dict(audio_type="music"), 0, backing), stem], backing.shape, rate
        )
        self.assertGreater(
            d["min_voiced_margin_db"], d["min_voiced_margin_before_lift_db"] + 5
        )
        expected = voice * 10 ** (d["voice_gain_db"] / 20)
        np.testing.assert_array_equal(stem.pcm[: 2 * rate], expected[: 2 * rate])
        self.assertAlmostEqual(float(stem.pcm.max()), float(expected.max()), places=6)
        self.assertLessEqual(
            float(stem.pcm[-rate:].max()), float(expected[-rate:].max()) * 2
        )

    def test_persistently_masked_announcement_retains_overall_level_correction(self):
        rate = 4000
        voice = np.full((rate, 2), 0.0055, dtype="float32")
        voice[:1200] = 0.036
        voice[50] = 0.15
        backing = np.full_like(voice, 0.5)
        stem = Stem(dict(audio_type="speech", volume_db=0), 0, voice.copy())
        _, (d,) = _balance(
            [Stem(dict(audio_type="music"), 0, backing), stem], backing.shape, rate
        )
        self.assertGreater(d["syllable_lift_rms_db"], 3)
        self.assertGreater(d["after_margin_db"], -1)
        self.assertAlmostEqual(
            float(stem.pcm.max()), float(voice.max()) * 10 ** (MAX_BOOST / 20), places=6
        )

    def test_loud_effect_inside_a_pause_does_not_trigger_syllable_lift(self):
        rate = 4000
        voice = signal(3 * rate)
        voice[rate : 2 * rate] = 0
        fx = np.full_like(voice, 0.001)
        fx[rate : 2 * rate] = 0.35
        stem = Stem(dict(audio_type="speech", volume_db=0), 0, voice.copy())
        _, (d,) = _balance(
            [Stem(dict(audio_type="sound_effect"), 0, fx), stem], fx.shape, rate
        )
        self.assertEqual(d["syllable_lift_rms_db"], 0)
        self.assertFalse(stem.pcm[rate : 2 * rate].any())

    def test_only_bright_competition_uses_extra_headroom_on_weak_words(self):
        rate = 16000
        t = np.arange(2 * rate) / rate
        voice = np.repeat(
            (0.1 * np.sin(2 * np.pi * 1200 * t))[:, None], 2, axis=1
        ).astype("float32")
        voice[rate:] *= 0.21
        gains = []
        for frequency in (200, 1400):
            fx = np.repeat(
                (0.1 * np.sin(2 * np.pi * frequency * t))[:, None], 2, axis=1
            ).astype("float32")
            fx[:rate] *= 0.01
            stem = Stem(dict(audio_type="speech", volume_db=0), 0, voice.copy())
            _, (d,) = _balance(
                [Stem(dict(audio_type="sound_effect"), 0, fx), stem], fx.shape, rate
            )
            boosted = voice * 10 ** (d["voice_gain_db"] / 20)
            np.testing.assert_array_equal(stem.pcm[:rate], boosted[:rate])
            self.assertAlmostEqual(
                float(stem.pcm.max()), float(boosted.max()), places=6
            )
            self.assertEqual(bool(d.get("midband_masked_blocks")), frequency == 1400)
            gains.append(d["max_syllable_lift_db"])
        self.assertEqual(gains, [6, 9])

    def test_dominant_effect_yields_only_during_masked_foreground_words(self):
        rate = 16000
        t = np.arange(3 * rate) / rate

        def tone(frequency, amplitude):
            x = amplitude * np.sin(2 * np.pi * frequency * t)
            return np.stack([x, x], axis=1).astype("float32")

        voice = tone(1200, 0.005)[rate // 2 : -rate // 2]
        voice[rate // 2 : rate] = 0
        fx = tone(1800, 0.6)
        music = tone(400, 0.04)

        def mix(kind):
            stems = [
                Stem(dict(id="chime", audio_type=kind), 0, fx.copy()),
                Stem(dict(audio_type="music"), 0, music.copy()),
                Stem(dict(audio_type="speech", volume_db=0), rate // 2, voice.copy()),
            ]
            out, (review,) = _balance(stems, fx.shape, rate)
            np.testing.assert_array_equal(stems[0].pcm, fx)
            np.testing.assert_array_equal(stems[1].pcm, music)
            return out, review

        old, baseline = mix("music")
        new, decision = mix("sound_effect")
        duck = decision["effect_duck"]
        self.assertEqual(duck["id"], "chime")
        self.assertEqual(duck["depth_db"], MAX_EFFECT_DUCK)
        self.assertEqual(duck["windows"], [[0.5, 1.0], [1.5, 2.5]])
        self.assertGreater(duck["midband_drop_db"], 6)
        self.assertAlmostEqual(duck["before_margin_db"], baseline["after_margin_db"])
        # The overall margin includes the unchanged, loud pause. Check the
        # improvement on spoken blocks and preserve the pause sample for sample.
        self.assertGreater(decision["after_margin_db"], baseline["after_margin_db"])
        self.assertGreater(
            decision["min_voiced_margin_db"], baseline["min_voiced_margin_db"] + 5
        )
        for part in (
            slice(0, rate // 2),
            slice(rate, rate * 3 // 2),
            slice(-rate // 2, None),
        ):
            np.testing.assert_array_equal(new[part], old[part])
        # Smooth onset in the first few samples despite immediate competition.
        delta = np.abs(old - new)
        self.assertLess(delta[rate // 2 : rate // 2 + 5].max(), delta.max() * 0.02)
        # Only the named effect changes underneath the line.
        center = slice(3 * rate // 4, 7 * rate // 8)
        drop = 1 - 10 ** (-MAX_EFFECT_DUCK / 20)
        np.testing.assert_allclose(
            old[center] - new[center],
            fx[center] * (10 ** (-MAX_DUCK / 20) * drop),
            atol=1e-7,
        )

    def test_effect_duck_requires_isolation_and_a_dominant_speech_band_masker(self):
        rate = 16000
        voice = signal(rate, 0.005)
        loud = signal(rate, 0.6)
        fx = dict(audio_type="sound_effect")
        for gain, others, options, overlap in (
            (-12, [], {}, False),
            (0, [Stem(dict(audio_type="music"), 0, loud.copy())], {}, False),
            (0, [], dict(accepted=[]), False),
            (0, [], {}, True),
        ):
            speech = dict(audio_type="speech", volume_db=gain)
            stems = [
                Stem(dict(fx, **options), 0, loud.copy()),
                Stem(speech, 0, voice.copy()),
                *others,
            ]
            if overlap:
                stems.append(Stem(speech, 0, voice.copy()))
            _, diagnostics = _balance(stems, voice.shape, rate)
            self.assertTrue(all("effect_duck" not in d for d in diagnostics))

    def test_background_dialogue_preserves_distance(self):
        rate = 4000
        backing = signal(rate, 0.4)
        voice = signal(rate, 0.08)
        stem = Stem(dict(audio_type="speech", volume_db=-13), 0, voice)
        _, (d,) = _balance(
            [Stem(dict(audio_type="music"), 0, backing), stem], backing.shape, rate
        )
        self.assertLess(d["after_margin_db"], 0)
        self.assertGreater(d["after_margin_db"], d["before_margin_db"])
        self.assertEqual(d["max_duck_db"], d["duck_db"])
        self.assertEqual(d["syllable_lift_rms_db"], 0)

    def test_legacy_import_and_video_mask_never_duplicate_a_sample(self):
        rate = 48000
        path = self.folder / "source.wav"
        raw = signal(rate, 0.1)
        sf.write(path, raw, rate, subtype="FLOAT")
        original = path.read_bytes()
        s = dict(
            audio_type="sound_effect",
            start_time=0,
            end_time=1,
            wav_file=str(path),
            volume_db=0,
            accepted=[
                dict(id="a", start=0.25, end=0.75, volume_db=-6),
                dict(id="b", start=0.3, end=0.6, volume_db=0),
            ],
        )
        legacy = media.mix([s], 1, self.folder, supervised=False)
        old, sr = sf.read(legacy["audio"])
        self.assertEqual(sr, rate)
        np.testing.assert_allclose(old[16000:25000], raw[16000:25000], atol=2e-7)
        self.assertFalse(old[:10000].any())
        self.assertFalse(old[-10000:].any())
        self.assertEqual(
            json.loads(Path(legacy["mix_trace"]).read_text())["mode"], "legacy"
        )
        new = media.mix([s], 1, self.folder)
        np.testing.assert_array_equal(sf.read(new["audio"])[0], old)
        self.assertEqual(original, path.read_bytes())

    def test_sparse_peak_remains_at_same_frame_with_true_peak_headroom(self):
        rate = 48000
        x = np.zeros((rate * 2, 2), dtype="float32")
        x[20000] = [1, -1]
        path = self.folder / "mix.wav"
        info = json.loads(
            render(
                [Stem(dict(audio_type="sound_effect"), 0, x)],
                len(x),
                rate,
                path,
                supervised=True,
            ).read_text()
        )
        self.assertLessEqual(info["after"]["true_peak_dbtp"], MAX_TRUE_PEAK)
        recorded = sf.read(path)[0]
        self.assertEqual(np.argmax(abs(recorded[:, 0])), 20000)
        self.assertAlmostEqual(recorded[20000, 0], -recorded[20000, 1], places=6)
        self.assertTrue(info["master"]["peak_limited"])

    def test_subsecond_loudness_gate(self):
        path = self.folder / "short.wav"
        x = signal(2400)
        info = json.loads(
            render(
                [Stem(dict(audio_type="sound_effect"), 0, x)],
                len(x),
                48000,
                path,
                supervised=True,
            ).read_text()
        )
        self.assertIsNone(info["after"]["lufs"])
        self.assertEqual(info["master"]["gain_db"], 0)

    def test_quiet_effect_lift_keeps_peak_timing_stereo_and_headroom(self):
        sr = 48000
        t = np.arange(sr * 3)
        tone = 0.008 * np.sin(2 * np.pi * 400 * t / sr)
        tone[[sr, 2 * sr]] = [0.78, -0.65]
        raw = np.column_stack([tone, -tone]).astype("float32")
        for kind in ("sound_effect", "music"):
            with self.subTest(kind=kind):
                path = self.folder / (kind + ".wav")
                info = json.loads(
                    render(
                        [Stem(dict(audio_type=kind), 0, raw.copy())],
                        len(raw),
                        sr,
                        path,
                        supervised=True,
                    ).read_text()
                )
                master = info["master"]
                self.assertEqual("quiet_effect_lift" in master, kind == "sound_effect")
                y, _ = sf.read(path)
                self.assertEqual(np.argmax(abs(y[:, 0])), sr)
                np.testing.assert_allclose(y[:, 0], -y[:, 1], atol=2e-7)
                self.assertLessEqual(info["after"]["true_peak_dbtp"], MAX_TRUE_PEAK)
                linear = raw * 10 ** (master["gain_db"] / 20)
                np.testing.assert_allclose(
                    y[[sr, 2 * sr]], linear[[sr, 2 * sr]], atol=2e-7
                )
                extra = 20 * np.log10(y[: sr // 2].std() / linear[: sr // 2].std())
                self.assertAlmostEqual(
                    extra, 4 if kind == "sound_effect" else 0, delta=0.1
                )

    def test_effect_edges_are_smoothed_in_place_on_the_supervised_timeline(self):
        rate = 48000
        raw = np.tile(np.array([0.25, -0.125], dtype="float32"), (rate // 4, 1))
        start, end = 3000, 3000 + len(raw)
        for supervised in (False, True):
            path = self.folder / "mix.wav"
            trace = json.loads(
                render(
                    [Stem(dict(id="fx", audio_type="sound_effect"), start, raw.copy())],
                    rate,
                    rate,
                    path,
                    supervised=supervised,
                ).read_text()
            )
            out, _ = sf.read(path)
            self.assertFalse(out[:start].any() or out[end:].any())
            if not supervised:
                self.assertNotIn("effect_fades", trace)
                np.testing.assert_array_equal(out[start:end], raw)
                continue
            self.assertEqual(
                [(d["id"], d["side"], d["frames"]) for d in trace["effect_fades"]],
                [("fx", "start", 48), ("fx", "end", 144)],
            )
            self.assertFalse(out[[start, end - 1]].any())
            self.assertLess(np.abs(np.diff(out, axis=0)).max(), 0.01)
            np.testing.assert_array_equal(out[start + 48 : end - 144], raw[48:-144])
            np.testing.assert_allclose(out[:, 1], -0.5 * out[:, 0], atol=2e-7)

    def test_effect_fades_preserve_edge_impulses_bursts_and_short_cues(self):
        rate = 48000
        fx = dict(audio_type="sound_effect")
        hit = np.zeros((rate, 2), dtype="float32")
        hit[:, 0] = 0.05  # A sustained channel must not hide a hit in the other.
        hit[0, 1] = 0.8
        hit[-96:, 1] = -0.8
        short = signal(180)
        for raw in (hit, short):
            stem = Stem(fx, 0, raw.copy())
            self.assertEqual(_effect_fades([stem], rate), [])
            np.testing.assert_array_equal(stem.pcm, raw)

    def test_fades_skip_masked_video_other_domains_and_already_soft_edges(self):
        raw = signal(4800)
        for meta in (
            dict(audio_type="sound_effect", accepted=[dict(id="fx")]),
            dict(audio_type="music"),
            dict(audio_type="song"),
            dict(audio_type="speech"),
        ):
            stem = Stem(meta, 0, raw.copy())
            self.assertEqual(_effect_fades([stem], 48000), [])
            np.testing.assert_array_equal(stem.pcm, raw)
        raw[[0, -1]] = 0
        stem = Stem(dict(audio_type="sound_effect"), 0, raw.copy())
        self.assertEqual(_effect_fades([stem], 48000), [])
        np.testing.assert_array_equal(stem.pcm, raw)
