# Inspect a run

## Offline video viewer

Use the client environment with NumPy, SoundFile, FFmpeg and FFprobe. No resident models are needed for export. From the repository root, provide one or more video run directories. Each directory must have a distinct name. The viewer also accepts a batch `summary.json` containing a `samples` array.

```bash
python scripts/export_trace.py outputs/scene --output outputs/scene.html
python scripts/export_trace.py outputs/scene outputs/second --output outputs/studio.html --split-dir outputs/cases
```

Keep the source video, run directories and export destination within the project directory that contains the checkout. The exporter reads the original paths from the run records. Export before moving inputs or deleting any candidates. Use only trusted local run records.

Open the HTML file in a browser. It embeds the previews, candidate WAVs, final media and decision records, including local paths, prompts and transcripts. Keep it private unless you have checked the contents and have permission to share them. For large collections, use `--split-dir` or filter with repeated `--case` options. Do not commit exported media or run data.

The viewer uses Chinese labels. Select a case in the sidebar and switch between the first video-conditioned pass and the final mix. The first pass includes unmasked sounds, even if later rejected. Windows with no recording play as silence. Use the five panels under the timeline to inspect planning, effect matching, expert decisions, candidate evaluation and mixing. In the candidate panel, select an event and a node to listen to that attempt. Open the input and output controls to inspect the records behind each decision.

Previews use VP9/Opus WebM when available or H.264/AAC MP4 otherwise. If your browser cannot decode them, set `AUDIOGENIE_TRACE_FFMPEG` to the absolute path of an FFmpeg binary with a compatible encoder pair and export again. The exporter caches previews under `media/` beside the report. The download controls retain the original files.

## Event and run records

Create a UTF-8 JSONL file with one event object per line. Use a unique `id` for each event. The [event parser](../audiogenie/plan.py) accepts the following fields.

| Field | Meaning |
| --- | --- |
| `id` | Optional identifier of up to 64 letters, digits, underscores or hyphens. Missing IDs are assigned in input order. |
| `audio_type` | Required. Choose `sound_effect`, `speech`, `music` or `song`. |
| `start_time`, `end_time` | Required times in seconds. The start must be nonnegative and the end must be later. |
| `description` | Required nonempty description of the intended sound. |
| `volume_db` | Optional gain in dB, from −96 to 24. Defaults to −6. |
| `text`, `instruction` | For speech, supply the spoken words in `text` and the delivery direction separately in `instruction`. |
| `speaker`, `language` | Optional voice and language selectors for speech. |
| `lyrics` | For songs, provide your own timestamped lyrics as described in [Music](Music.md). |

Keep your input files and exported results in local directories. For a fixed plan, the original event list is preserved while experts work on a residual list.

| File | What to inspect |
| --- | --- |
| `draft.json`, `stage1_trace.json` | Automatic planning, visual input and supervisor responses. A supplied plan skips these requests. |
| `stage1_output.json`, `original.jsonl` | Reviewed timeline before any audio is generated. |
| `v2a.json`, `video_segments.json` | Blind inventory, matched events, accepted intervals, rejected windows and retained takes. |
| `pending.jsonl` | Missing effect intervals and the other audio types that still need synthesis. |
| `stage2_trace.json`, `stage2_output.json`, `stage2.jsonl` | Expert and supervisor requests, selected tools, prompts and validated event changes. |
| `events/<id>/tree.json` | Attempt history with seeds, parent links, tool arguments, evaluations and errors. |
| `stage3_output.json` | Source metadata, result per event, status, provisional and missing IDs and output paths. |
| `stage3_mix_segments.json`, `mix_trace.json` | Tracks used, gain, seams, speech balance, integrated loudness and true peak. |
| `unresolved.jsonl` | Excluded events. Check their search trees for the last observations. |
| `final_mixed_audio.wav`, `final_video_with_audio.mp4` | Stereo master and, when a video was provided, the resulting video. |

The reviewer listens to fitted candidates. A retry can create a new branch or repair a take. A repaired or layered result is listened to again. At the search limit, the system may admit a provisional candidate under the fallback rules. A fallback remains visible in the run status even when the output sounds acceptable. Run with `--strict` to exclude fallbacks.

For text and image runs, inspect the JSON records and WAVs directly. To listen again using only the local Omni worker, use the following commands. Reassessment writes a separate directory under `outputs/` and leaves the original run and mix unchanged.

```bash
python scripts/review_saved.py outputs/scene
python scripts/review_saved.py --v2a-only outputs/scene
```

Use the second command only if video-first windows were recorded. New listening scores are observations of the saved takes. They do not measure a new synthesis run.
