"""Test sibling prompts with synthetic reviewer responses."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import soundfile as sf

from audiogenie.plan import Event
from audiogenie.review import excluded_music_terms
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
    def music_search(self, responses, rewrite):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        event = Event(
            "music",
            "music",
            0,
            4,
            "Chamber ensemble",
            model_candidates=["MusicGen"],
            refined_inputs={"MusicGen": {"prompt": "Acoustic strings with flute."}},
        )
        services = mock.Mock()
        services.candidates.return_value = []
        services.listen.side_effect = [json.dumps(r) for r in responses]
        services.render.side_effect = lambda name, args, path: sf.write(
            path, np.random.default_rng(args["seed"]).uniform(-0.1, 0.1, 32000), 8000
        )
        expert = mock.Mock()
        expert.ask.return_value = {"prompt": rewrite}
        take = search(event, services, Path(folder.name), 3, 1, 3, expert=expert)
        self.assertFalse(any("error" in n for n in take["nodes"]))
        return take, expert, services

    @staticmethod
    def assessment(action="accept", **fields):
        return dict(
            observations="Hollow tone.",
            scores=dict(
                quality=0.9,
                alignment=0.9 if action == "accept" else 0.3,
                aesthetics=0.8,
            ),
            action=action,
            **fields,
        )

    def test_unrequested_removal_cannot_become_the_next_music_goal(self):
        for rewrite, applied in [
            ("Flute above bowed strings.", True),
            ("Flute without strings.", False),
            ("Flute solo.", False),
        ]:
            with self.subTest(rewrite=rewrite):
                take, expert, services = self.music_search(
                    [
                        self.assessment(
                            "retry", revised_prompt="A flute and string duet."
                        ),
                        self.assessment(
                            "retry",
                            revised_prompt="New arrangement with no string parts.",
                        ),
                        self.assessment(),
                    ],
                    rewrite,
                )
                prior, final = take["nodes"][-2:]
                self.assertEqual(
                    prior["retry_prompt"]["reason"], "contradicts_music_goal"
                )
                self.assertEqual(final["expert_revision"]["applied"], applied)
                self.assertEqual(final["expert_revision"]["role"], "music expert")
                self.assertEqual(
                    expert.ask.call_args.args[1]["required_features"], ["string"]
                )
                self.assertEqual(services.render.call_count, 3)
                self.assertEqual(
                    final["args"]["prompt"],
                    rewrite if applied else "Acoustic strings with flute.",
                )
                self.assertIn(
                    "Acoustic strings with flute.", services.listen.call_args.args[1]
                )

    def test_omni_checks_a_high_score_that_reports_a_missing_feature(self):
        for present in (True, False):
            with self.subTest(present=present):
                take, expert, services = self.music_search(
                    [
                        self.assessment(
                            feedback="The absence of a flute changes the arrangement."
                        ),
                        dict(
                            present=present,
                            evidence="Soft flute." if present else "Only strings.",
                        ),
                        self.assessment(),
                    ],
                    "Flute over a string quartet.",
                )
                first = take["nodes"][1]
                self.assertEqual(first["accepted"], present)
                self.assertEqual(first["evaluation"]["scores"]["alignment"], 0.9)
                self.assertEqual(
                    first["evaluation"]["parts"][0]["music_check"]["present"], present
                )
                self.assertEqual(
                    services.listen.call_args_list[0].args[0],
                    services.listen.call_args_list[1].args[0],
                )
                self.assertEqual(services.render.call_count, 1 if present else 2)
                self.assertEqual(expert.ask.call_count, 0 if present else 1)
                self.assertTrue(take["accepted"])

    def test_dont_block_requested_exclusions_or_unrelated_defects(self):
        goal = "Flute and brass without drums."
        self.assertEqual(excluded_music_terms(goal, "Brass with no drums."), [])
        self.assertEqual(
            excluded_music_terms(goal, "No clipping or audible noise."), []
        )
        self.assertEqual(excluded_music_terms(goal, "Omit brass."), ["brass"])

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
