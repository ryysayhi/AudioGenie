"""Model discovery and audio review with no running model servers."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from audiogenie import model_library, tools


class ModelLibrary(TestCase):
    def setUp(self):
        endpoint = patch.object(
            tools, "endpoint", side_effect=lambda name: f"mock://{name}"
        )
        endpoint.start()
        self.addCleanup(endpoint.stop)
        transport = patch.object(tools, "http", side_effect=self.health)
        self.http = transport.start()
        self.addCleanup(transport.stop)

    @staticmethod
    def health(url, **kwargs):
        name = url.removeprefix("mock://").removesuffix("/health")
        return {"model": name, "ready": True}

    def test_default_discovery_skips_non_default_endpoints(self):
        self.assertIs(tools.TOOLS, model_library.TOOLS)
        self.assertIs(tools.Tool, model_library.Tool)
        defaults = (
            "MMAudio",
            "CosyVoice2",
            "MusicGen",
            "DiffRhythm",
            "AudioSR",
            "AudioSep",
        )
        self.assertEqual(model_library.DEFAULT_TOOLS, defaults)
        services = tools.Services()
        self.assertEqual(tuple(services.available), (*defaults, "listener"))
        self.assertEqual(
            [c.args[0] for c in self.http.call_args_list],
            [f"mock://{n}/health" for n in (*defaults, "listener")],
        )
        self.assertEqual(services.candidates("sound_effect"), ["MMAudio"])
        self.assertEqual(services.candidates("speech"), ["CosyVoice2"])
        self.assertEqual(services.candidates("music"), ["MusicGen"])
        self.assertEqual(services.candidates("song"), ["DiffRhythm"])
        self.assertEqual(services.candidates("refine"), ["AudioSR", "AudioSep"])
        with self.assertRaisesRegex(RuntimeError, "Auffusion unavailable"):
            services.render("Auffusion", {}, Path("unused.wav"))

    def test_record_only_checkpoints_advertised_by_the_workers(self):
        self.http.side_effect = [
            {"model": "MusicGen", "ready": True, "model_name": "musicgen-small"},
            {"model": "MMAudio", "ready": True},
        ]
        services = tools.Services(["MusicGen", "MMAudio"])
        self.assertEqual(services.worker_models, {"MusicGen": "musicgen-small"})

    def test_explicit_names_still_select_registered_services(self):
        self.assertEqual(tools.Services([]).available, {})
        self.http.assert_not_called()
        names = ["Auffusion", "FireRedTTS", "InspireMusic"]
        services = tools.Services(names)
        self.assertEqual(list(services.available), names)
        self.assertEqual(services.candidates("speech"), ["FireRedTTS"])
        self.assertEqual(len(tools.TOOLS), 10)

    def test_offline_or_misidentified_services_are_not_substituted(self):
        self.http.side_effect = [
            {"model": "Auffusion", "ready": True},
            RuntimeError("offline"),
            None,
        ]
        self.assertEqual(
            tools.Services(["MMAudio", "CosyVoice2", "listener"]).available, {}
        )

    def test_listener_returns_original_text(self):
        services = tools.Services(["listener"])
        path = Path("sample.wav")
        self.http.side_effect = None
        self.http.return_value = {"answer": "Two clicks."}
        self.assertEqual(services.listen(path, "What is audible?"), "Two clicks.")
        self.http.assert_called_with(
            "mock://listener/listen",
            {"audio": str(path.resolve()), "question": "What is audible?"},
        )
