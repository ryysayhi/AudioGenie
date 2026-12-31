"""Regression cases for incomplete tracks, using local mock model replies."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.pipeline import AudioGenieSystem
from audiogenie.plan import Event, Plan, write_events
from audiogenie.planning import refine
from audiogenie.review import _target
from audiogenie.sound_effect import subtract


class RemainingAudio(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.llm = mock.Mock()
        self.llm.ask.return_value = {}
        self.services = mock.Mock(available={"listener", "MMAudio", "CosyVoice2"})
        self.services.candidates.side_effect = {
            "sound_effect": ["MMAudio"],
            "speech": ["CosyVoice2"],
            "refine": [],
        }.__getitem__
        self.event = Event(
            "passing_vehicle",
            "sound_effect",
            0.5,
            10.0,
            "Starts faintly. At 00:05 it rushes past, then recedes.",
            object="motorcycle",
            refined_inputs={"MMAudio": {"prompt": "full motorcycle pass"}},
        )

    def test_partial_prompt_and_listening_target_share_the_local_clock(self):
        event = self.event
        target = "Distant engine sound steadily increasing"
        seen = []

        def ask(role, data):
            if "gaps" not in data:
                return {}
            seen.append(data)
            return (
                {"updates": [{"id": event.id, "inputs": {"prompt": target}}]}
                if len(seen) == 1
                else {}
            )

        self.llm.ask.side_effect = ask
        spans = [{"id": event.id, "start": 5, "end": 10}]
        origins = {}
        pending = subtract([event], spans, origins=origins)
        plan = refine(
            self.llm,
            self.services,
            Plan(pending),
            {"video_effects": spans},
            residual_origins=origins,
        )
        gap = seen[0]["gaps"][event.id]
        self.assertEqual((gap["phase"], gap["missing_interval"]), ("opening", [0.5, 5]))
        self.assertEqual(gap["already_rendered"], [[5, 10]])
        self.assertEqual(gap["full_description"], event.description)
        self.assertEqual(len(seen), 3)
        (piece,) = plan.events
        self.assertEqual(piece.refined_inputs["MMAudio"]["prompt"], target)
        self.assertEqual(_target(piece, {}, 0, 4.5, False)["description"], target)
        self.assertEqual(pending[0].description, event.description)
        self.assertEqual((piece.start_time, piece.end_time), (0.5, 5))

    def test_multiple_gaps_and_unchanged_neighbour(self):
        event = replace(self.event, id="a" * 64)
        other = replace(self.event, id=event.id[:48] + "_part1")
        spans = [dict(id=event.id, start=1, end=2), dict(id=event.id, start=3, end=5)]
        origins = {}
        pending = subtract([event, other], spans, origins=origins)
        trace = []
        plan = refine(
            self.llm,
            self.services,
            Plan(pending),
            {"video_effects": spans},
            trace=trace,
            residual_origins=origins,
        )
        scopes = trace[0]["request"]["data"]["gaps"]
        self.assertEqual(
            [x["phase"] for x in scopes.values()], ["opening", "middle", "ending"]
        )
        for e in plan.events[:-1]:
            self.assertEqual(scopes[e.id]["original_id"], event.id)
            self.assertNotIn("rushes past", e.description)
            self.assertNotEqual(
                e.refined_inputs["MMAudio"]["prompt"], "full motorcycle pass"
            )
        self.assertEqual(plan.events[-1].description, other.description)
        self.assertEqual(plan.events[-1].refined_inputs, other.refined_inputs)

    def try_line(
        self,
        *,
        check=None,
        script=None,
        heard=None,
        scores=None,
        strict=False,
        last_accept=False,
    ):
        line = Event(
            "line",
            "speech",
            0,
            1,
            "A warm voice",
            text=script or "小猫正在吃午饭。",
            instruction="轻声而平稳",
        )
        path = self.root / "speech.jsonl"
        write_events(path, [line])

        def render(name, args, wav):
            sf.write(wav, np.sin(np.arange(16000) * 0.1) * 0.3, 16000)

        self.services.render.side_effect = render

        def listen(path, q):
            if "usable_delivery" in q:
                return json.dumps(check)
            second = Path(path).name.startswith("02_")
            if "Transcribe" in q:
                return json.dumps(
                    {
                        "transcript": "错句"
                        if second and not last_accept
                        else heard or line.text
                    }
                )
            return json.dumps(
                dict(
                    observations="clear voice",
                    scores=scores or dict(quality=0.9, alignment=0.8, aesthetics=0.7),
                    action="accept" if second else "retry",
                )
            )

        self.services.listen.side_effect = listen
        result = AudioGenieSystem(self.llm, self.services, self.root).run(
            plan=path, max_siblings=2, allow_fallback=not strict
        )
        return result, json.loads((self.root / "stage3_output.json").read_text())[
            "results"
        ]["line"]

    def test_verbatim_line_only_used_after_independent_check(self):
        check = dict(
            verdict="usable_delivery",
            confidence=0.94,
            evidence="Every word is audible, delivery a little flat",
        )
        result, take = self.try_line(check=check, heard="小猫正在吃午饭")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["fallback"], ["line"])
        self.assertEqual(result["unresolved"], [])
        self.assertFalse(take["accepted"])
        self.assertEqual(take["node"], 1)
        self.assertEqual(take["fallback_reason"], "verified_delivery")
        self.assertEqual(take["nodes"][1]["delivery_check"], check)
        self.assertEqual(self.services.render.call_count, 2)
        self.assertEqual(self.services.listen.call_count, 5)
        self.assertTrue(Path(result["mixed"]["audio"]).is_file())

    def test_retry_is_binding_on_content_mismatch_or_bad_check(self):
        for reply in [
            dict(verdict="reject", confidence=0.96, evidence="wrong speaker"),
            dict(verdict="usable_delivery", confidence=0.6, evidence="uncertain"),
            {},
            dict(verdict="usable_delivery", confidence=0.98, evidence=""),
        ]:
            result, take = self.try_line(check=reply)
            self.assertFalse(take["fallback"])
            self.assertEqual(result["unresolved"], ["line"])

    def test_no_check_in_strict_mode_or_with_bad_transcript_or_low_alignment(self):
        for opts in [
            dict(strict=True),
            dict(heard="小猫正在吃午饭，轻声而平稳"),
            dict(heard="小猫正在吃午面"),
            dict(scores=dict(quality=0.85, alignment=0.5, aesthetics=0.9)),
        ]:
            self.services.listen.reset_mock()
            result, _ = self.try_line(**opts)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(self.services.listen.call_count, 4)

    def test_clean_sibling_always_wins(self):
        result, take = self.try_line(last_accept=True)
        self.assertEqual((result["status"], take["node"]), ("complete", 2))
        self.assertEqual(self.services.listen.call_count, 4)
