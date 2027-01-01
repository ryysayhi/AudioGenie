import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie import AudioGenieSystem, Plan, media
from audiogenie.planning import apply_updates
from audiogenie.search import search
from audiogenie.serve import make_server
from audiogenie.sound_effect import SoundEffectExpert, confirmed, subtract, windows
from audiogenie.tools import PlannerLLM, Services, parse_object


def event(key="rain", start=0, end=2, kind="sound_effect", **kw):
    return dict(
        id=key, audio_type=kind, start_time=start, end_time=end, description=key, **kw
    )


def heard(key, a, b, score=0.95):
    return dict(
        id=key, start=a, end=b, confidence=score, quality=0.9, index=0, evidence=key
    )


def decision(*matches):
    return dict(covered=list(matches))


def stub_wav(out, seconds=2):
    # Deterministic noise, no external assets.
    sf.write(
        out, np.random.default_rng(2).normal(0, 0.02, round(16000 * seconds)), 16000
    )


class AudioModel:
    def __init__(self):
        self.calls = []
        self.reports = iter([])

    def generate(self, args, out):
        self.calls.append(args)
        stub_wav(out, args["duration"])

    def listen(self, path, question):
        assert media.validate_wav(path) > 0
        if "Listen without" in question:
            data = {
                "sounds": [
                    {
                        "start": 0,
                        "end": media.validate_wav(path),
                        "sound": "rain",
                    },
                    {"start": 0.9, "end": 1.1, "sound": "clap"},
                ]
            }
        elif "Listen again to this WAV" in question:
            data = decision(
                heard("rain", 0, 2),
                dict(heard("clap", 0.9, 1.1), index=1),
                heard("voice", 0, 1),
                heard("distant", 0, 1, 0.25),
            )
        elif "Transcribe verbatim" in question:
            data = {"transcript": self.calls[-1]["text"]}
        else:
            data = dict(
                observations="Clear audio",
                **next(
                    self.reports,
                    {"scores": {"quality": 1, "alignment": 0.9, "aesthetics": 0.9}},
                ),
            )
        return "Window starts at 0.000s. " + json.dumps(data)


class StubLLM:
    def __init__(self, events=None):
        self.events = events
        self.roles = []

    def ask(self, role, data, media=()):
        self.roles.append(role)
        if "audio planner" in role or "planning supervisor" in role:
            return {"events": self.events, "visual_caption": "a field"}
        assert "Foley pass" not in role and "audio supervisor" not in role
        return {"updates": []}


class DirectServices:
    available = {"MMAudio", "CosyVoice2", "listener", "Auffusion"}

    def __init__(self):
        self.model = AudioModel()

    def candidates(self, kind):
        return {"sound_effect": ["MMAudio", "Auffusion"], "speech": ["CosyVoice2"]}.get(
            kind, []
        )

    def render(self, name, args, wav):
        self.model.generate(args, wav)

    def listen(self, *args):
        return self.model.listen(*args)


class PlanningTests(TestCase):
    def test_roundtrip(self):
        rows = [
            event(
                "voice",
                kind="speech",
                text="你好",
                instruction="开心",
                volume_db=0,
                model_candidates=["CosyVoice2"],
                refined_inputs={"CosyVoice2": {"instruction": "开心"}},
            )
        ]
        e = Plan.parse(rows).events[0]
        self.assertEqual(e.volume_db, 0)
        self.assertEqual(Plan.parse({"audio_seg": rows}).events, [e])
        for bad in (
            [event(end=-1)],
            [event(end="NaN")],
            [event(), event()],
            [event("../bad")],
            [event(kind="unknown")],
            [event(start=10, end=12)],
        ):
            with self.assertRaises(ValueError):
                Plan.parse(bad, 2)

    def test_partial_patch_locked_fields(self):
        plan = Plan.parse(
            [
                event(
                    "line",
                    kind="speech",
                    text="Hi!",
                    instruction="quiet",
                    refined_inputs={"CosyVoice2": {"speaker": "A"}},
                )
            ]
        )
        update = {
            "updates": [
                dict(
                    id="line",
                    model_candidates=["Fake", "FireRedTTS"],
                    refined_inputs={
                        "CosyVoice2": {
                            "text": "changed",
                            "instruction": "louder",
                            "video": "bad",
                        }
                    },
                )
            ]
        }
        e = apply_updates(plan.events, update, ["FireRedTTS", "CosyVoice2"])[0]
        self.assertEqual(e.model_candidates, ["CosyVoice2", "FireRedTTS"])
        self.assertEqual(
            e.refined_inputs["CosyVoice2"],
            dict(speaker="A", text="Hi!", instruction="quiet"),
        )
        self.assertEqual(e.refined_inputs["FireRedTTS"], dict(text="Hi!"))

    def test_nested_cosy_voice_and_immutable_script(self):
        legacy = event(
            "old",
            kind="speech",
            refined_inputs={
                "CosyVoice2": {"target_text": "Hello", "voice_style": "very soft"}
            },
        )
        patch = {
            "updates": [
                {
                    "id": "old",
                    "refined_inputs": {
                        "CosyVoice2": {"text": "altered", "instruction": "loud"}
                    },
                }
            ]
        }
        e = apply_updates(Plan.parse([legacy]).events, patch, ["CosyVoice2"])[0]
        self.assertEqual(
            e.refined_inputs["CosyVoice2"], dict(text="Hello", instruction="very soft")
        )

    def test_nonfinite_feedback_never_passes_json_validation(self):
        for value in ["NaN", "Infinity", "1e999"]:
            with self.assertRaises(ValueError):
                parse_object('{"quality":' + value + "}")

    def test_interval_mask_on_later_video_shot(self):
        segment = {
            "start_time": 8,
            "accepted": [
                dict(start=8.25, end=8.8, volume_db=-12),
                dict(start=8.4, end=8.6, volume_db=-6),
                dict(start=8.4, end=8.6, volume_db=-6),
            ],
        }
        gain = media._gain(segment, 8000, 1000, 1000).ravel()
        self.assertFalse(gain[:250].any())
        self.assertFalse(gain[800:].any())
        self.assertAlmostEqual(gain[300], 10 ** (-12 / 20))
        self.assertAlmostEqual(gain[500], 10 ** (-6 / 20))
        self.assertAlmostEqual(gain[700], 10 ** (-12 / 20))

    def test_model_discovery(self):
        with mock.patch(
            "audiogenie.tools.http",
            side_effect=[
                {"data": [{"id": "another-model"}]},
                {"choices": [{"message": {"content": '{"ok":1}'}}]},
            ],
        ) as call:
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(PlannerLLM().ask("plan", {}), {"ok": 1})
            payload = call.call_args.args[1]
            self.assertEqual(payload["model"], "another-model")
            self.assertNotIn("chat_template_kwargs", payload)
        self.assertEqual(parse_object('<think>no</think>{"a":"中"}'), {"a": "中"})

    def test_invalid_or_out_of_window_evidence(self):
        events = Plan.parse([event()]).events
        matches = [
            heard("wrong", 0, 1),
            heard("rain", 0, 2.5),
            heard("rain", 1, 1.2, 0.1),
            heard("rain", 1, 1.2, float("nan")),
            {},
            None,
        ]
        self.assertFalse(
            confirmed(decision(*matches), events, 0, 2, 0.8, [dict(start=0, end=2)])
        )

    def test_spans_across_windows_and_repeated_objects(self):
        events = Plan.parse(
            [
                event("a", 0, 17, object="rain"),
                event("b", 0, 17, object="rain"),
                event("voice", 0, 17, "speech"),
            ]
        ).events
        spans = [
            dict(id="a", start=a, end=b) for a, b in [(8, 14), (3, 8), (5, 7), (8, 14)]
        ]
        spans.append(dict(id="voice", start=0, end=17))
        remaining = subtract(events, spans)
        self.assertEqual(
            [(e.id, e.start_time, e.end_time) for e in remaining],
            [("a_part1", 0, 3), ("a_part2", 14, 17), ("b", 0, 17), ("voice", 0, 17)],
        )
        bounds = list(windows(16.01))
        self.assertEqual(len(bounds), 3)
        self.assertAlmostEqual(sum(b - a for a, b in bounds), 16.01)


class PipelineTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.services = DirectServices()
        self.llm = StubLLM()

    def test_failed_review_keeps_every_event(self):
        events = Plan.parse([event()]).events
        self.services.listen = mock.Mock(side_effect=RuntimeError("no listener"))
        pending, segments = SoundEffectExpert(self.services, self.root).video_first(
            events, "a", 2, 42
        )
        self.assertEqual(pending, events)
        self.assertFalse(segments)
        self.assertEqual(
            json.loads((self.root / "pending.jsonl").read_text())["id"], "rain"
        )

    def test_malformed_feedback_is_discarded(self):
        events = Plan.parse([event()]).events
        self.services.listen = mock.Mock(
            return_value=json.dumps(decision(heard("rain", 0, 2, float("nan"))))
        )
        result = SoundEffectExpert(self.services, self.root).video_first(
            events, "video.mp4", 2, 42
        )
        self.assertEqual(result, (events, []))
        self.assertIn("error", json.loads((self.root / "v2a.json").read_text())[0])

    def test_speech_retry_keeps_original_instruction(self):
        row = event(
            "speaker", start=4, end=6, kind="speech", text="Hi", voice_style="Warm"
        )
        e = apply_updates(Plan.parse([row]).events, {}, ["CosyVoice2"])[0]
        self.services.model.reports = iter(
            [
                {
                    "scores": dict(quality=0.5, alignment=0.6, aesthetics=0.5),
                    "action": "retry",
                    "revised_prompt": "be loud",
                }
            ]
        )
        search(e, self.services, self.root, 42, 2, 2)
        self.assertEqual(
            [a["instruction"] for a in self.services.model.calls], ["Warm", "Warm"]
        )
        self.assertEqual([a["text"] for a in self.services.model.calls], ["Hi", "Hi"])

    def test_all_covered_and_no_video(self):
        events = Plan.parse([event()]).events
        expert = SoundEffectExpert(self.services, self.root)
        self.assertEqual(expert.video_first(events, None, 2, 42), (events, []))
        self.assertFalse(self.services.model.calls)
        pending, segments = expert.video_first(events, "file.mp4", 2, 42)
        self.assertEqual((pending, len(segments)), ([], 1))
        self.assertEqual((self.root / "pending.jsonl").read_text(), "")

    def test_siblings_and_refinement_parent(self):
        e = apply_updates(Plan.parse([event()]).events, {}, ["MMAudio", "Auffusion"])[0]
        self.services.model.reports = iter(
            [
                dict(scores=dict(quality=v, alignment=v, aesthetics=v), action=action)
                for v, action in [(0.4, "normalize"), (0.65, "retry"), (0.1, "retry")]
            ]
        )
        take = search(e, self.services, self.root, 42, 2, 2)
        self.assertEqual(take["node"], 2)
        self.assertFalse(take["accepted"])
        self.assertEqual([x["parent"] for x in take["nodes"]], [None, 0, 1, 0])
        self.assertEqual(len(self.services.model.calls), 2)

    def test_text_plan_and_supervision(self):
        self.llm.events = [event()]
        summary = AudioGenieSystem(self.llm, self.services, self.root).run(text="rain")
        self.assertEqual(summary["residual"], 1)
        self.assertTrue(any("planning supervisor" in role for role in self.llm.roles))
        self.assertNotIn("video", self.services.model.calls[0])
        self.assertEqual(media.validate_wav(summary["mixed"]["audio"]), 2)

    def test_long_video_local_times(self):
        events = Plan.parse([event("rain", 0, 10)]).events
        inventory = json.dumps({"sounds": [{"start": 0, "end": 5, "sound": "rain"}]})
        self.services.listen = mock.Mock(
            side_effect=[
                inventory,
                json.dumps(decision(heard("rain", 0, 5))),
                inventory,
                json.dumps(decision(heard("rain", 0, 2))),
            ]
        )
        expert = SoundEffectExpert(self.services, self.root)
        with mock.patch(
            "audiogenie.sound_effect.media.clip", side_effect=lambda *args: args[-1]
        ):
            pending, segments = expert.video_first(events, "video.mp4", 10, 42)
        self.assertEqual([(e.start_time, e.end_time) for e in pending], [(7, 10)])
        self.assertEqual([s["start_time"] for s in segments], [0, 5])

    def test_real_ffmpeg_multiple_coverage_and_speech(self):
        video = self.root / "in.mp4"
        media.ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "color=black:s=64x64:r=25:d=2",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=sample_rate=48000",
            "-t",
            2,
            "-threads",
            1,
            video,
        )
        self.assertEqual(len(media.visuals(None, video, 2)), 8)
        self.assertAlmostEqual(
            media.video_duration(media.clip(video, 0.5, 1, self.root / "clip.mp4")),
            1,
            places=1,
        )
        rows = [
            event(),
            event("clap", 0.9, 1.1),
            event("distant", 0, 1),
            event("voice", 0, 1, "speech", text="Hello", instruction="soft"),
        ]
        source = self.root / "input.jsonl"
        original = "".join(json.dumps(x) + "\n" for x in rows)
        source.write_text(original)
        summary = AudioGenieSystem(self.llm, self.services, self.root).run(
            video=video, plan=source
        )
        self.assertEqual(source.read_text(), original)
        self.assertEqual(summary["residual"], 2)
        self.assertEqual(
            [e.id for e in Plan.read(self.root / "pending.jsonl").events],
            ["distant", "voice"],
        )
        segments = json.loads((self.root / "stage3_mix_segments.json").read_text())
        self.assertEqual(len(segments), 3)
        self.assertEqual(segments[0]["covers"], ["clap", "rain"])
        self.assertEqual(media.video_duration(summary["mixed"]["video"]), 2)
        calls = self.services.model.calls
        self.assertEqual([bool(c.get("video")) for c in calls], [True, False, False])
        self.assertEqual(calls[-1]["instruction"], "soft")


class ServiceTests(TestCase):
    def test_preloaded_http_reuse(self):
        adapter = AudioModel()
        adapter.model_name = "test-checkpoint"
        with make_server("MMAudio", adapter, 0) as server, TemporaryDirectory() as tmp:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                url = "http://127.0.0.1:" + str(server.server_port)
                with mock.patch.dict(os.environ, {"AG_MMAUDIO_URL": url}):
                    services = Services(["MMAudio"])
                    self.assertEqual(services.worker_models, {"MMAudio": "test-checkpoint"})
                    for i in (1, 2):
                        seconds = services.render(
                            "MMAudio", {"duration": i}, Path(tmp) / f"{i}.wav"
                        )
                        self.assertEqual(seconds, i)
                self.assertEqual(len(adapter.calls), 2)
            finally:
                server.shutdown()
                worker.join()
