"""Offline playback must remain available when a first-pass window failed."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import soundfile as sf

from scripts.export_trace import playback_notes
from scripts.trace_viewer.media import prepare, preview_encoder


class PlaybackTests(TestCase):
    def test_webm_encoder_can_come_from_the_speech_environment(self):
        preview_encoder.cache_clear()
        self.addCleanup(preview_encoder.cache_clear)
        with (
            mock.patch.dict(
                os.environ, {"AG_ENVS": "/models/envs", "AUDIOGENIE_TRACE_FFMPEG": ""}
            ),
            mock.patch("shutil.which", side_effect=lambda name: name),
            mock.patch(
                "subprocess.check_output",
                side_effect=[
                    " V..... libx264\n A..... aac\n A..X.. opus\n",
                    " V....D libvpx-vp9\n A....D libopus\n",
                ],
            ) as probe,
        ):
            self.assertEqual(
                preview_encoder(), ("/models/envs/bloom-tts/bin/ffmpeg", "webm")
            )
            preview_encoder()
            self.assertEqual(probe.call_count, 2)

    def test_mp4_fallback_skips_webm_options_and_checks_cached_outputs(self):
        preview_encoder.cache_clear()
        self.addCleanup(preview_encoder.cache_clear)
        with (
            TemporaryDirectory() as tmp,
            mock.patch.dict(
                os.environ, {"AUDIOGENIE_TRACE_FFMPEG": "/swift/bin/ffmpeg"}
            ),
            mock.patch("shutil.which", side_effect=lambda name: name),
            mock.patch(
                "subprocess.check_output", return_value=" V..... libx264\n A..... aac\n"
            ),
            mock.patch(
                "scripts.trace_viewer.media.ffmpeg",
                side_effect=lambda *args: args[-1].write_bytes(b"preview"),
            ) as call,
        ):
            root = Path(tmp)
            video = root / "source.mp4"
            video.touch()
            row = dict(
                case="test", video=str(video), duration=1, mixed={"video": str(video)}
            )
            dest = prepare(row, [], root)
            self.assertEqual(preview_encoder(), ("/swift/bin/ffmpeg", "mp4"))
            args = [a for task in call.call_args_list for a in task.args]
            self.assertIn("libx264", args)
            self.assertIn("aac", args)
            self.assertNotIn("-deadline", args)
            self.assertNotIn("libopus", args)
            self.assertTrue((dest / "final.mp4").is_file())
            call.reset_mock()
            prepare(row, [], root)
            call.assert_not_called()
            (dest / "first.mp4").write_bytes(b"")
            prepare(row, [], root)
            self.assertTrue((dest / "first.mp4").stat().st_size)

    def test_incomplete_codec_pair_has_an_actionable_error(self):
        preview_encoder.cache_clear()
        self.addCleanup(preview_encoder.cache_clear)
        with (
            mock.patch("shutil.which", side_effect=lambda name: name),
            mock.patch(
                "subprocess.check_output",
                return_value=" V..... libvpx-vp9\n A..... aac\n",
            ),
            self.assertRaisesRegex(RuntimeError, "AUDIOGENIE_TRACE_FFMPEG"),
        ):
            preview_encoder()

    def test_failed_window_without_file(self):
        with (
            TemporaryDirectory() as tmp,
            mock.patch("scripts.trace_viewer.media.ffmpeg"),
            mock.patch(
                "scripts.trace_viewer.media.preview_encoder",
                return_value=("ffmpeg", "webm"),
            ),
        ):
            root = Path(tmp)
            (root / "video.mp4").touch()
            row = dict(case="sample", video=str(root / "video.mp4"), duration=1)
            windows = [
                dict(start=0, end=1, wav=str(root / "missing.wav"), error="failed")
            ]
            media = prepare(row, windows, root / "cache")
            self.assertEqual(sf.info(media / "first.wav").frames, 44100)
            self.assertEqual(playback_notes(windows, {})[0][2:], (1, 0))

    def test_notes_link_to_the_right_candidate(self):
        results = {
            "line_1": dict(fallback=True, fallback_reason="verified_delivery"),
            "line_2": dict(accepted=False, fallback=False),
            "line_3": dict(accepted=True),
        }
        self.assertEqual(
            [n[2:] for n in playback_notes([], results)],
            [(3, "line_1"), (3, "line_2")],
        )

    def test_old_quiet_foreground_can_be_flagged_without_changing_the_log(self):
        with TemporaryDirectory() as folder:
            wav = Path(folder) / "weak.wav"
            sf.write(wav, [0.028] + [0.0] * 6999, 10000)
            info = dict(
                peak_dbfs=-31, rms_dbfs=-60, leading_silence=0, clipping_risk=False
            )
            event = dict(
                id="cue",
                audio_type="sound_effect",
                start_time=0,
                end_time=0.7,
                volume_db=-4,
                description="impact and chime",
            )
            take = dict(
                accepted=True,
                node=1,
                nodes=[
                    dict(event=event),
                    dict(wav=str(wav), evaluation=dict(signal=info)),
                ],
            )
            (note,) = playback_notes([], {"cue": take})
            self.assertIn("偏弱", note[0])
            self.assertEqual(note[2:], (3, "cue"))
            self.assertNotIn("max_10ms_rms_dbfs", info)
