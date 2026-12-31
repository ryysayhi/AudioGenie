"""Exercise stage-two checkpointing with local, deterministic planner replies."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from audiogenie.pipeline import AudioGenieSystem, _seed_slots
from audiogenie.plan import Event, Plan, write_events
from audiogenie.planning import refine
from audiogenie.tools import PlannerLLM


def reply(answer):
    return {"choices": [{"message": {"content": answer}}]}


class Stage2Trace(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.trace = self.out / "stage2_trace.json"
        self.llm = PlannerLLM(model="Qwen3.5-9B")
        self.llm.token = "private-token"
        self.services = mock.Mock(available={"listener"})
        self.services.candidates.side_effect = {
            "sound_effect": ["MMAudio"],
            "speech": ["CosyVoice2"],
        }.__getitem__
        self.event = Event("wind", "sound_effect", 1, 2, "wind")
        self.plan = Plan([self.event], "")

    def run_refine(self):
        return refine(self.llm, self.services, self.plan, {}, trace_path=self.trace)

    def test_fixed_plan_temperature_is_logged_and_sent(self):
        attempts = []
        with (
            mock.patch.dict(os.environ, AG_PLANNER_TEMPERATURE="0"),
            mock.patch("audiogenie.tools.http", return_value=reply("{}")) as wire,
        ):
            PlannerLLM(model="custom").ask("plan", {}, attempts=attempts)
        self.assertEqual(wire.call_args.args[1]["temperature"], 0)
        self.assertEqual(attempts[0]["temperature"], 0)

    def test_coverage_and_split_do_not_shift_an_unrelated_event_seed(self):
        def cue(key):
            return Event(key, "sound_effect", 0, 1, "wind")

        planned = [cue("a"), cue("b"), cue("c")]
        self.assertEqual(list(_seed_slots(planned, planned[2:])), [(2, planned[2])])
        gaps = [cue("a_part1"), cue("a_part2"), planned[2]]
        self.assertEqual([slot for slot, _ in _seed_slots(planned, gaps)], [3, 4, 2])

    def read(self):
        data = self.trace.read_text()
        self.assertNotIn("private-token", data)
        return json.loads(data)

    def test_missing_colon_retry_and_incremental_save(self):
        malformed = '{"updates"[]}'
        wire = []
        raw = '{"updates":[{"id":"wind","inputs":{"prompt":"Breeze","video":"bad"}}]}'

        def call(url, payload, token):
            wire.append(payload["messages"][0]["content"])
            rows = self.read()
            self.assertEqual(rows[-1]["status"], "running")
            self.assertEqual(
                rows[-1]["request"]["data"],
                json.loads(payload["messages"][1]["content"]),
            )
            if len(wire) <= 2:
                return reply(malformed)
            if len(wire) == 3:
                self.assertIn("Expecting ':' delimiter", wire[-1])
                return reply(raw)
            self.assertEqual(rows[0]["status"], "ok")
            self.assertEqual(rows[0]["response"], json.loads(raw))
            self.assertEqual(
                rows[0]["applied"][0]["refined_inputs"],
                {"MMAudio": {"prompt": "Breeze"}},
            )
            self.assertEqual(rows[0]["applied"], rows[-1]["request"]["data"]["events"])
            return reply("{}")

        with mock.patch("audiogenie.tools.http", side_effect=call):
            self.run_refine()
        rows = self.read()
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["status"] for r in rows], ["ok"] * 3)
        self.assertEqual(rows[0]["request"]["system"], wire[0])
        self.assertEqual([r["system"] for r in rows[0]["attempts"]], wire[:3])
        self.assertEqual(
            [r["answer"] for r in rows[0]["attempts"]], [malformed, malformed, raw]
        )

    def test_persistent_parser_error_preserves_prior_steps_and_stops(self):
        source = self.out / "input.jsonl"
        write_events(source, self.plan.events)
        bad = '{"updates"[]}'
        with mock.patch(
            "audiogenie.tools.http", side_effect=[reply("{}")] + [reply(bad)] * 3
        ) as wire:
            with self.assertRaises(json.JSONDecodeError):
                AudioGenieSystem(self.llm, self.services, self.out).run(plan=source)
        self.assertEqual(wire.call_count, 4)
        self.services.render.assert_not_called()
        self.assertFalse((self.out / "stage2_output.json").exists())
        completed, failed = self.read()
        self.assertEqual(completed["status"], "ok")
        self.assertEqual(failed["status"], "error")
        self.assertIn("delimiter", failed["error"])
        self.assertEqual(failed["attempts"][-1]["answer"], bad)
        self.assertNotIn("response", failed)
        self.assertNotIn("applied", failed)

    def test_validation_failure_preserves_response(self):
        self.plan.events = [Event("line", "speech", 0, 1, "voice")]
        with mock.patch("audiogenie.tools.http", return_value=reply("{}")):
            with self.assertRaisesRegex(ValueError, "missing speech text"):
                self.run_refine()
        self.assertEqual(self.read()[-1]["status"], "error")
        self.assertEqual(self.read()[-1]["response"], {})

    def test_http_failure_does_not_log_headers_url_or_error_body(self):
        with mock.patch(
            "audiogenie.tools.http",
            side_effect=RuntimeError("private-token HTTP 500: private-token"),
        ) as wire:
            with self.assertRaises(RuntimeError):
                self.run_refine()
        self.assertEqual(wire.call_count, 1)
        self.assertEqual(self.read()[0]["error"], "HTTP 500")

    def test_mix_keeps_decisions_and_records_actual_gain(self):
        self.plan.events.append(Event("line", "speech", 0, 1, "voice", text="Hi"))
        proposal = {"updates": [dict(id=e.id, volume_db=-30) for e in self.plan.events]}
        with mock.patch(
            "audiogenie.tools.http", return_value=reply(json.dumps(proposal))
        ):
            self.run_refine()
        supervisor, foley, speech = self.read()[-3:]
        self.assertEqual(supervisor["role"], "mix supervisor")
        self.assertEqual(foley["request"]["data"]["feedback"], supervisor["response"])
        for row, key in [(foley, "wind"), (speech, "line")]:
            self.assertEqual(row["applied_db"], {key: -9})
            self.assertEqual([e["id"] for e in row["applied"]], [key])
            self.assertEqual(row["applied"][0]["volume_db"], -9)
            self.assertEqual(row["response"], proposal)
