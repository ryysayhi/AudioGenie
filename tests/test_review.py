"""Verify audio supervision with synthetic waveforms and mocked transcripts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.pipeline import AudioGenieSystem
from audiogenie.plan import Event, Plan, write_events
from audiogenie.planning import apply_updates, refine
from audiogenie.review import _scores, ask_audio, evaluate, requested_fade, speech_check
from audiogenie.search import search
from audiogenie.sound_effect import (
    SoundEffectExpert,
    VideoWindow,
    review_window,
    subtract,
)


def output(data):
    return "Window starts at 0.000s. " + json.dumps(data, ensure_ascii=False)


def rating(alignment=1, action="accept"):
    return output(
        dict(
            observations="a dry click",
            action=action,
            scores=dict(quality=1, alignment=alignment, aesthetics=1),
        )
    )


def samples(wav, duration=1, amplitude=0.1):
    data = np.random.default_rng(3).uniform(
        -amplitude, amplitude, round(duration * 16000)
    )
    sf.write(wav, data, 16000, subtype="FLOAT")


class EndingReview(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "long.wav"
        self.event = Event("bed", "sound_effect", 0, 10, "Rain fading out at the end.")
        self.audio = np.random.default_rng(5).normal(0, 0.1, 160000).astype("float32")
        self.audio[-16000:] *= np.linspace(1, 0, 16000)
        self.rating = dict(
            observations="Steady patter.",
            feedback="Rain matches but there is no fade-out at the end.",
            scores=dict(quality=0.8, alignment=0.7, aesthetics=0.8),
            action="retry",
        )
        self.verdict = dict(
            verdict="gradual_fade",
            clean=True,
            evidence="The sound recedes.",
            confidence=0.9,
        )

    def rate(self, **kwargs):
        sf.write(self.path, self.audio, 16000, subtype="FLOAT")
        self.trace = []
        services = mock.Mock()
        services.listen.side_effect = [output(self.rating), output(self.verdict)]
        return evaluate(
            services,
            self.event,
            self.path,
            [],
            inputs={},
            trace=self.trace,
            folder=self.folder,
            **kwargs,
        )

    def test_tail_has_measured_levels_without_the_full_review(self):
        result = self.rate()
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["scores"], self.rating["scores"])
        self.assertEqual(result["action"], "retry")
        self.assertTrue(result["fade_check"]["resolved"])
        self.assertEqual(result["fade_check"]["offset"], 7)
        self.assertNotIn(self.rating["feedback"], self.trace[1]["question"])
        tail, rate = sf.read(self.trace[1]["wav"])
        np.testing.assert_array_equal(tail, self.audio[-3 * rate :])
        levels = 10 * np.log10(np.mean(tail.reshape(6, -1) ** 2, axis=1))
        self.assertEqual(result["fade_check"]["levels_dbfs"], levels.round(1).tolist())
        self.assertIn(str(levels.round(1).tolist()), self.trace[1]["question"])
        self.assertEqual(result["fade_check"]["rate_hz"], 16000)

    def test_no_tail_check_if_mono_listener_cannot_hear_the_fade(self):
        stationary = np.random.default_rng(7).normal(0, 0.003, len(self.audio))
        self.audio = np.column_stack((stationary + self.audio, stationary - self.audio))
        self.assertNotIn("fade_check", self.rate())
        self.assertEqual(len(self.trace), 1)

    def test_requested_fade_excludes_negated_directions(self):
        for cue in ("without a fade out", "do not fade out", "不要淡出"):
            self.assertFalse(requested_fade(cue))
        for cue in ("Fades out with the other tracks.", "fade-out", "渐弱。"):
            self.assertTrue(requested_fade(cue))

    def test_other_defects_and_layer_checks_are_never_overridden(self):
        for kwargs in ({"texture_repair": True}, {"layer_plan": {"layers": []}}):
            self.assertIn("reviewer_retry", self.rate(**kwargs)["issues"])
            self.assertEqual(len(self.trace), 1)
        for feedback in (
            "Also missing the roof taps. No fade-out.",
            "Too loud.",
            "Noisy. No fade-out.",
        ):
            self.rating["feedback"] = feedback
            self.assertEqual(self.rate()["issues"], ["reviewer_retry"])
            self.assertEqual(len(self.trace), 1)
        self.rating["feedback"] = "Rain does not fade out."
        self.rating["scores"]["alignment"] = 0.6
        self.assertIn("alignment", self.rate()["issues"])
        self.assertEqual(len(self.trace), 1)

    def test_cutoffs_and_unrequested_fades_skip_the_tail_review(self):
        for goal in (
            "Rain.",
            "Rain without a fade-out.",
            "Rain fading out then thunder.",
        ):
            self.event = Event("bed", "sound_effect", 0, 10, goal)
            self.assertEqual(self.rate()["issues"], ["reviewer_retry"])
            self.assertEqual(len(self.trace), 1)
        self.event = Event("bed", "sound_effect", 0, 10, "Rain fading out.")
        self.audio[-16000:] = 0
        self.assertEqual(self.rate()["issues"], ["reviewer_retry"])
        self.assertEqual(len(self.trace), 1)

    def test_measured_decline_cannot_substitute_for_omni_confirmation(self):
        for change in (
            dict(confidence=0.5),
            dict(verdict="reject"),
            dict(clean=False),
            dict(evidence=""),
        ):
            with mock.patch.dict(self.verdict, change):
                result = self.rate()
                self.assertIn("reviewer_retry", result["issues"])
                self.assertIn("unconfirmed_fade", result["issues"])
                self.assertFalse(result["fade_check"]["resolved"])


class AudioSupervision(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wav = self.root / "input.wav"
        self.services = mock.Mock(available={"listener", "MMAudio", "CosyVoice2"})
        self.services.candidates.side_effect = lambda kind: {
            "sound_effect": ["MMAudio"],
            "speech": ["CosyVoice2"],
        }.get(kind, [])
        self.services.render.side_effect = lambda name, args, wav: samples(
            wav, args["duration"]
        )
        self.click = Event("late_click", "sound_effect", 2.2, 2.4, "button tap at 2.2s")

    def test_blind_evidence_limits_partial_match_and_invalidates_late_click(self):
        samples(self.wav, 5)
        events = [
            Event("early", "sound_effect", 0, 1.5, "clicking"),
            self.click,
            Event("other", "sound_effect", 0, 1, "wind"),
            Event("reuse", "sound_effect", 0, 1, "clicking"),
        ]
        sounds = [
            dict(sound="clicking", start=0, end=1.125),
            dict(sound="wind", start=1, end=10),
        ]

        def match(key, a, b, quality):
            return dict(
                id=key,
                index=0,
                start=a,
                end=b,
                quality=quality,
                confidence=0.92,
                evidence="clicking",
            )

        self.services.listen.side_effect = [
            output({"sounds": sounds}),
            output(
                {
                    "covered": [
                        match("early", 0, 1.5, 0.91),
                        match("late_click", 2.2, 2.4, 0.99),
                        match("other", 0, 1, 0.3),
                        match("reuse", 0, 1, 0.8),
                    ]
                }
            ),
        ]
        log = {}
        spans = review_window(self.services, self.wav, events, 0, 5, 0.8, log)
        self.assertEqual(
            [(s["id"], s["start"], s["end"]) for s in spans], [("early", 0, 1.125)]
        )
        self.assertEqual(subtract(events, spans)[0].start_time, 1.125)
        self.assertEqual(set(log["rejected"]), {"other", "late_click", "reuse"})
        self.assertIn("already used", log["rejected"]["reuse"])
        self.assertNotIn("late_click", log["reviews"][0]["question"])
        self.assertEqual(
            [call.args[0] for call in self.services.listen.call_args_list],
            [self.wav] * 2,
        )

    def test_clip_local_clock_and_bounded_retry(self):
        self.services.listen.side_effect = ["not JSON", rating(0.5, "trim"), rating()]
        event = apply_updates([self.click], {}, ["MMAudio"])[0]
        take = search(event, self.services, self.root, 12, 3, 2)
        self.assertTrue(take["accepted"])
        self.assertEqual([n["parent"] for n in take["nodes"]], [None, 0, 0])
        self.assertEqual(take["nodes"][1]["fit"]["source_duration"], 1)
        self.assertEqual(take["nodes"][1]["fit"]["duration"], 0.2)
        self.assertIn("error", take["nodes"][1]["reviews"][0])
        for call in self.services.listen.call_args_list:
            prompt = call.args[1]
            self.assertNotIn("2.2", prompt)
            self.assertNotIn("timeline_offset", prompt)
            self.assertNotIn("late_click", prompt)
        self.assertEqual(str(self.services.listen.call_args.args[0]), take["wav"])

    def test_near_silence_blocks_perfect_scores(self):
        samples(self.wav, amplitude=0.0006)
        self.services.listen.return_value = rating()
        result = evaluate(
            self.services,
            self.click,
            self.wav,
            [],
            inputs={},
            trace=[],
            folder=self.root,
        )
        self.assertEqual(result["issues"], ["near_silence"])
        self.assertEqual(sum(result["scores"].values()), 3)

    def test_omni_space_in_score_key_is_not_a_second_opinion(self):
        raw = rating(0.3, "retry").replace('"aesthetics"', '" aesthetics "')
        self.services.listen.return_value = raw
        trace = []
        report = ask_audio(self.services, self.wav, "rate", _scores, trace)
        self.assertEqual(
            report["scores"], {"quality": 1, "alignment": 0.3, "aesthetics": 1}
        )
        self.assertEqual(report["action"], "retry")
        self.assertEqual(trace[0]["answer"], raw)
        self.services.listen.assert_called_once()

    def test_conflicting_scores_are_never_silently_overwritten(self):
        raw = rating().replace('"aesthetics": 1', '"aesthetics": 1, " aesthetics": 0')
        self.services.listen.return_value = raw
        with self.assertRaisesRegex(ValueError, "Conflicting score keys"):
            ask_audio(self.services, self.wav, "rate", _scores, [])
        self.assertEqual(self.services.listen.call_count, 2)

    def test_guided_retry_listens_to_exact_interval_and_keeps_source(self):
        event = apply_updates([self.click], {}, ["MMAudio"])[0]
        window = VideoWindow(self.root / "source.mp4", 2, 5)

        def render(name, args, wav):
            audio = np.zeros(round(args["duration"] * 16000))
            if "video" in args:
                audio[4000] = 0.1  # Inside 0.2–0.4 on the source window clock.
                audio[32000] = 0.9  # Much louder, belongs to a different action.
            else:
                audio[5] = 0.3
            sf.write(wav, audio, 16000, subtype="FLOAT")

        self.services.render.side_effect = render
        self.services.listen.side_effect = [rating(0.2, "retry"), rating()]
        take = search(event, self.services, self.root, 42, 2, 3, retry_window=window)
        self.assertTrue(take["accepted"])
        first, second = take["nodes"][1:]
        self.assertNotIn("video", first["args"])
        self.assertEqual(second["args"]["video"], str(window.path))
        self.assertTrue(second["args"]["prompt"])
        self.assertEqual(second["args"]["negative_prompt"], "music, speech, singing")
        self.assertEqual(second["args"]["duration"], 3)
        self.assertEqual(second["fit"]["fit"], "video_crop")
        self.assertAlmostEqual(second["fit"]["offset"], 0.2)
        clip, sr = sf.read(take["wav"])
        self.assertEqual(len(clip), round(0.2 * sr))
        self.assertEqual(np.argmax(clip), 800)
        self.assertAlmostEqual(max(clip), 0.1)
        self.assertAlmostEqual(max(sf.read(second["fit"]["source_wav"])[0]), 0.9)
        self.assertEqual(str(self.services.listen.call_args.args[0]), take["wav"])

    def test_guided_retry_only_for_unmatched_single_effect_window(self):
        expert = SoundEffectExpert(self.services, self.root)
        event = self.click
        events = [event]
        self.services.listen.return_value = output({"sounds": []})
        pending, segments = expert.video_first(events, self.root / "in.mp4", 5, 42)
        self.assertEqual(pending, events)
        self.assertFalse(segments)
        self.assertIsNotNone(expert.retry_window(event, events))
        other = Event("other", "sound_effect", 2.1, 2.3, "rolling")
        self.assertIsNone(expert.retry_window(event, [event, other]))
        crossing = Event("cross", "sound_effect", 4.5, 5.5, "clack")
        self.assertIsNone(expert.retry_window(crossing, [crossing]))
        expert.video_first(events, self.root / "in.mp4", 5, 42, enabled=False)
        self.assertIsNone(expert.retry_window(event, events))

    def test_video_retry_failure_does_not_spend_an_extra_attempt(self):
        event = apply_updates([self.click], {}, ["MMAudio"])[0]
        window = VideoWindow(self.root / "in.mp4", 2, 5)

        def render(name, args, wav):
            if "video" in args:
                raise RuntimeError("failed guided render")
            samples(wav)

        self.services.render.side_effect = render
        self.services.listen.side_effect = [rating(0.2, "retry"), rating()]
        take = search(event, self.services, self.root, 42, 1, 3, retry_window=window)
        self.assertTrue(take["accepted"])
        self.assertEqual(self.services.render.call_count, 3)
        self.assertIn("failed guided render", take["nodes"][2]["error"])
        self.assertNotIn("video", take["nodes"][3]["args"])

    def test_short_foreground_signal_overrides_high_scores_and_retries(self):
        event = Event("strike", "sound_effect", 0, 1, "a sharp impact", volume_db=-5)
        event = apply_updates([event], {}, ["MMAudio"])[0]

        def render(name, args, path):
            wave = np.zeros(int(16000 * args["duration"]), dtype="float32")
            if args["seed"] == 42:
                wave[120:400] = 0.006
            elif args["seed"] == 43:
                wave[-120:-40] = 0.30
            else:
                wave[500:700] = 0.4
            sf.write(path, wave, 16000, subtype="FLOAT")

        self.services.render.side_effect = render
        self.services.listen.return_value = rating()
        result = search(event, self.services, self.root, 42, 3, 3)
        weak, late, good = result["nodes"][1:]
        self.assertEqual(weak["evaluation"]["issues"], ["weak_foreground"])
        self.assertEqual(late["evaluation"]["issues"], ["late_onset"])
        self.assertEqual([n["args"]["duration"] for n in (weak, late, good)], [1, 2, 2])
        self.assertTrue(result["accepted"])
        self.assertEqual(good["fit"]["duration"], 1)

    def test_quiet_background_allowed_and_bad_foreground_not_mixed(self):
        self.services.render.side_effect = lambda name, args, path: samples(
            path, args["duration"], amplitude=0.003
        )
        self.services.listen.return_value = rating()
        for gain, accepted in [(-5, False), (-24, True)]:
            event = Event("noise", "sound_effect", 0, 1, "soft rustle", volume_db=gain)
            event = apply_updates([event], {}, ["MMAudio"])[0]
            take = search(event, self.services, self.root, 42, 1, 1)
            self.assertEqual(take["accepted"], accepted)
            self.assertFalse(take.get("fallback"))

    def test_blind_transcript_beats_perfect_scores(self):
        script = "桌上还有两杯茶。"
        direction = "保持相同男声，语速平稳轻柔。"
        line = Event(
            "spoken_line",
            "speech",
            7.5,
            10.5,
            "narrator",
            text=script,
            instruction=direction,
        )
        self.services.listen.side_effect = [
            output({"transcript": direction + script}),
            rating(),
        ]
        event = apply_updates([line], {}, ["CosyVoice2"])[0]
        take = search(event, self.services, self.root, 42, 3, 1)
        self.assertEqual(take["issues"], ["spoken_instruction"])
        self.assertFalse(take["accepted"])
        self.assertNotIn(script, self.services.listen.call_args_list[0].args[1])
        self.assertIsNone(speech_check(script, direction, "桌上还有两杯茶"))
        self.assertEqual(speech_check(script, direction, "好"), "script_mismatch")

    def test_short_direction_retry_after_hearing_instruction(self):
        line = Event(
            "line",
            "speech",
            0,
            1,
            "voice",
            text="你好",
            instruction="请用低沉男声，语气自然",
        )
        event = apply_updates([line], {}, ["CosyVoice2"])[0]
        self.services.listen.side_effect = [
            output({"transcript": line.instruction}),
            rating(),
            output({"transcript": "你好"}),
            rating(),
        ]
        take = search(event, self.services, self.root, 42, 3, 2)
        self.assertTrue(take["accepted"])
        first, second = (c.args[1] for c in self.services.render.call_args_list)
        self.assertEqual(first["instruction"], line.instruction)
        self.assertEqual(second["instruction"], "请用低沉男声")
        self.assertEqual(first["text"], second["text"])
        self.assertIn(line.instruction, self.services.listen.call_args.args[1])

    def test_wrong_script_retries_with_style_and_keeps_full_review_target(self):
        direction = "保持相同男声，语速平稳轻柔，在桌上二字后稍作停顿，尾音放轻。"
        params = dict(
            text="桌上还有两杯茶。", speaker="narrator", instruction=direction
        )
        line = Event(
            "spoken_line",
            "speech",
            0,
            3,
            "narrator",
            model_candidates=["CosyVoice2"],
            refined_inputs={"CosyVoice2": params},
        )
        self.services.listen.side_effect = [
            output({"transcript": "柜子里有一本书"}),
            rating(),
            output({"transcript": params["text"]}),
            rating(),
        ]
        take = search(line, self.services, self.root, 48, 1, 2)
        self.assertTrue(take["accepted"])
        self.assertEqual(take["node"], 2)
        self.assertEqual(take["nodes"][1]["evaluation"]["issues"], ["script_mismatch"])
        self.assertEqual(
            take["nodes"][2]["args"],
            dict(params, instruction="语速平稳轻柔", duration=3, seed=49),
        )
        self.assertIn(direction, self.services.listen.call_args.args[1])
        self.assertEqual(params["instruction"], direction)

    def test_out_of_range_inventory_is_rechecked(self):
        samples(self.wav)
        self.services.listen.side_effect = [
            output({"sounds": [dict(start=0, end=10, sound="wind")]}),
            output({"sounds": []}),
        ]
        log = {}
        clip = Event("wind", "sound_effect", 0, 1, "wind")
        self.assertFalse(review_window(self.services, self.wav, [clip], 0, 1, 0.8, log))
        self.assertIn("error", log["reviews"][0])
        self.assertEqual(len(log["reviews"]), 2)

    def test_blind_script_failure_survives_broken_scores(self):
        line = Event(
            "spoken_line",
            "speech",
            0,
            3,
            "narrator",
            text="桌上还有两杯茶。",
            instruction="保持相同男声，语速平稳轻柔，在桌上二字后稍作停顿，尾音放轻。",
        )
        event = apply_updates([line], {}, ["CosyVoice2"])[0]
        self.services.listen.side_effect = [
            output({"transcript": "保持相同男声，语速平稳轻柔，在桌上二字后。"}),
            "ent",
            "itions:",
            output({"transcript": line.text}),
            rating(),
        ]
        take = search(event, self.services, self.root, 48, 1, 2)
        self.assertTrue(take["accepted"])
        first, second = take["nodes"][1:]
        self.assertEqual(first["reviews"][0]["script_issue"], "spoken_instruction")
        self.assertIn("error", first)
        self.assertNotIn("evaluation", first)
        self.assertEqual(second["args"]["instruction"], "语速平稳轻柔")

    def test_long_recording_takes_worst_dimension(self):
        samples(self.wav, 31)
        self.services.listen.side_effect = [rating(), rating(0.2)]
        event = Event("ambience", "sound_effect", 8, 39, "wind")
        report = evaluate(
            self.services, event, self.wav, [], inputs={}, trace=[], folder=self.root
        )
        self.assertEqual(report["scores"]["alignment"], 0.2)
        self.assertEqual([p["duration"] for p in report["parts"]], [15.5] * 2)
        self.assertEqual(report["issues"], ["alignment"])

    def test_expert_cannot_repeatedly_turn_down_speech(self):
        events = [
            self.click,
            Event("line", "speech", 0, 2, "voice", text="hello", volume_db=0),
        ]
        llm = mock.Mock()
        llm.ask.return_value = {
            "updates": [dict(id=e.id, volume_db=-16) for e in events]
        }
        trace = []
        out = refine(llm, self.services, Plan(events, ""), {}, trace=trace)
        self.assertEqual([e.volume_db for e in out.events], [-9, -3])
        self.assertEqual(
            [e.model_candidates for e in out.events], [["MMAudio"], ["CosyVoice2"]]
        )
        self.assertEqual(trace[-1]["applied_db"], {"line": -3.0})

    def test_alignment_zero_never_reaches_mixer(self):
        planner = mock.Mock()
        planner.ask.return_value = {}
        self.services.listen.side_effect = [rating(0, "denoise"), rating()]
        plan = self.root / "input.jsonl"
        write_events(plan, [self.click, Event("ok", "sound_effect", 0, 1, "wind")])
        out = AudioGenieSystem(planner, self.services, self.root).run(
            plan=plan, max_siblings=1
        )
        self.assertEqual(out["unresolved"], ["late_click"])
        self.assertEqual(out["status"], "partial")
        self.assertEqual(
            Plan.read(self.root / "unresolved.jsonl").events[0].id, "late_click"
        )
        mix = json.loads((self.root / "stage3_mix_segments.json").read_text())
        self.assertEqual([s["id"] for s in mix], ["ok"])
        self.assertTrue(Path(out["mixed"]["audio"]).is_file())

    def test_repeated_invalid_omni_scores_never_fall_back_to_text_or_mix(self):
        planner = mock.Mock()
        planner.ask.return_value = {}
        self.services.listen.return_value = rating(True)
        plan = self.root / "input.jsonl"
        write_events(plan, [self.click])
        out = AudioGenieSystem(planner, self.services, self.root).run(
            plan=plan, max_siblings=1
        )
        self.assertEqual(out["status"], "failed")
        self.assertFalse(out["mixed"])
        self.assertFalse((self.root / "final_mixed_audio.wav").exists())
        self.assertEqual(self.services.listen.call_count, 2)
        self.assertEqual(planner.ask.call_count, 3)
