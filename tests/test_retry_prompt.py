"""Test sibling prompts with synthetic reviewer responses."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from audiogenie.plan import Event
from audiogenie.search import _retry_prompt, search


MISMATCH = "A dry buzz does not resemble the described melody."
OFF_TARGET = "One sustained note does not align with the target rhythm."
REVISION = "Light plucked strings with a regular pulse."


def rejected(revision):
    return {
        "scores": {"quality": 0.4, "alignment": 0.1, "aesthetics": 0.3},
        "issues": ["quality", "alignment", "aesthetics"],
        "action": "retry",
        "revised_prompt": revision,
    }


class RetryPromptTest(TestCase):
    def test_negative_reviews_restore_original_target(self):
        for name, revisions in (
            ("direct", [MISMATCH]),
            ("revised", [REVISION, OFF_TARGET]),
        ):
            with self.subTest(case=name), TemporaryDirectory() as tmp:
                original = "Acoustic strings"
                event = Event(
                    name,
                    "music",
                    0,
                    8,
                    "Quiet instrumental",
                    model_candidates=["InspireMusic"],
                    refined_inputs={"InspireMusic": {"prompt": original}},
                )
                services = mock.Mock()
                services.candidates.return_value = []
                reports = [rejected(r) for r in revisions] + [rejected("")]
                with (
                    mock.patch("audiogenie.search.evaluate", side_effect=reports),
                    mock.patch(
                        "audiogenie.search.media.fit_take",
                        return_value={"wav": "take.wav"},
                    ),
                ):
                    search(event, services, Path(tmp), 42, 1, len(reports))
                calls = [c.args[1] for c in services.render.call_args_list]
                self.assertEqual(
                    [c["prompt"] for c in calls], [original, *revisions[:-1], original]
                )
                self.assertEqual(
                    [c["seed"] for c in calls], list(range(42, 42 + len(reports)))
                )
                tree = json.loads((Path(tmp) / "tree.json").read_text())
                self.assertEqual(
                    tree[-2]["retry_prompt"],
                    {"source": "original", "reason": "negative_review"},
                )
                self.assertEqual(
                    tree[-2]["evaluation"]["revised_prompt"], revisions[-1]
                )

    def test_keep_intentional_acoustic_characteristics(self):
        for description in (
            "A continuous high-pitched, repetitive beep with intermittent distortion.",
            "A silent clearing with no voices, only wind and soft crackling leaves.",
            "Two alternating pitches that do not match each other.",
            REVISION,
        ):
            with self.subTest(description=description):
                self.assertEqual(
                    _retry_prompt(rejected(description)), (description, None)
                )

    def test_empty_or_verbatim_review_does_not_replace_target(self):
        for text in ("", None, 0, {}):
            self.assertEqual(_retry_prompt(rejected(text)), (None, "no_revision"))
        for key in ("feedback", "observations"):
            report = rejected("Only a single electronic tone.")
            report[key] = report["revised_prompt"]
            self.assertEqual(_retry_prompt(report), (None, "copied_review"))
