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
| `stage3_output.json` | Source metadata, checkpoint names advertised by services in `worker_models`, result per event, status, provisional and missing IDs and output paths. A service listed here might be idle. Check the event tree for the tool that generated a take. |
| `stage3_mix_segments.json`, `mix_trace.json` | Tracks used, gain, seams, speech balance, integrated loudness and true peak. |
| `unresolved.jsonl` | Excluded events. Check their search trees for the last observations. |
| `final_mixed_audio.wav`, `final_video_with_audio.mp4` | Stereo master and, when a video was provided, the resulting video. |

The reviewer listens to fitted candidates. A retry can create a new branch or repair a take. A repaired or layered result is listened to again. At the search limit, the system may admit a provisional candidate under the fallback rules. A fallback remains visible in the run status even when the output sounds acceptable. Run with `--strict` to exclude fallbacks.

### Inspect revisions and repairs

Open the candidate tree for an event and follow the parent links. The following fields appear only when the corresponding step runs.

| Field | What to inspect |
| --- | --- |
| `expert_revision.trigger` | The music or effects expert can revisit a rejected prompt within the existing generation budget. Check `applied` to see whether the next generation used the rewrite. |
| `retry_prompt.reason` | A suggestion that explicitly excludes requested music features is discarded. The music expert receives the approved cue and disputed features. If its revision also drops them, the original cue stays in use. |
| `evaluation.parts[].music_check` | If the review passes but also reports a requested feature missing, Omni listens to that take again. Inspect the specific terms and audible evidence. An unresolved conflict prevents admission. |
| `evaluation.fade_check` | If the scores pass and only a requested final fade is disputed, a progressive decline can trigger a second listen. Omni receives the original last three seconds with six half-second mono RMS levels (`levels_dbfs`) and `last_100ms_dbfs`, measured at `rate_hz`. Only a clean, confident confirmation can set `resolved`. The original review and scores stay in the trace. |
| `fit.fit` | A video crop follows the picture. A short isolated effect with extra context may use `attack_crop` when an early transient has a clear decay and nearly as much energy as the strongest window. Compare `fit.source_wav` with the excerpt the listener received. |
| `layer_plan.layers` | Compare the original recordings with the combined take. After DC removal, `raw_rms` describes the original and `rms` describes the filtered copy. `listener_rms` measures the 16 kHz mono copy before mixing. When the main layer loses at least 3 dB in that conversion, `gain_db` may include up to 6 dB of additional detail attenuation (`band_correction_db`). |
| `prefix_seconds`, `trimmed_tail_seconds`, `joins`, `extensions`, `fade_seconds` | Look under `args` for a sustained take or `layer_plan` for a layered take. These record the usable opening, any faded tail removed from it, crossfade times, the tempo and starting offset of each extension, and the length of the final fade. |
| `master.quiet_effect_lift` in `mix_trace.json` | On an effects-only mix with sparse peaks, the mixer can raise quieter passages between transients. Compare the final loudness and true peak under `after` with the master targets. |
| `speech[].effect_duck` in `mix_trace.json` | When foreground speech remains masked at both gain limits, the mixer can attenuate one competing effect for voiced intervals. Inspect its ID, time windows, reduction and change in the speech band. |

Each layer uses one generation slot. With three slots available and no eligible video retry, the expert can split an explicit list of simultaneous background sounds into three separate recordings. If the expert declines the split, the regular search continues. A failed take can also lead to a two-layer retry when two slots remain. Listen across joins and check the full-length review for each requested source. A successful edit alone does not admit a candidate to the mix.

Inspect `layer_plan.attempts` to distinguish planning errors from rejected audio. Each split request allows up to 512 output tokens per attempt. The planner retries malformed, truncated or repetitive answers before the first audio render. An explicit decision to keep one source together is respected. If planning fails, the ordinary search keeps its original audio budget. Each attempt records the format control, token limit, raw answer when available, and any validation error.

Omni checks the combined recording against the approved stem description. If a detail is originally more than 18 dB louder than the main layer, a passing composite also needs an independent review of that detail before attenuation. In a three-source plan, `layer_plan.group_voice_layer` identifies group conversation using a one-based layer number. This source gets a solo check even when the composite fails. See `evaluation.layer_checks` for the zero-based index, reason, and review. A wrong source blocks admission. A clean solo check cannot overturn a failed composite.

When the expert describes a group murmur by role alone, the isolated generator may produce one speaker. The sound effect expert makes simultaneous voices explicit in that layer. For a changed prompt, `layer_plan.group_voice_revision` records the original, the prompt sent to MMAudio and the reason. The original expert response and the approved cue remain available for comparison.

For a conversation layer, the listener receives the approved ambience as context for the intended distance and clarity. After the composite passes, Omni can reassess the original solo once if a single score for quality or aesthetics fell in [0.60, 0.70). Both the composite and solo need explicit acceptance recommendations. Alignment must pass on the first listen. Any other issue blocks this second review.

Omni receives neither the first verdict nor the generation prompt for the second review. It must confirm overlapping voices, clean audio, confidence of at least 0.8, an explicit acceptance and all three scores at or above 0.7. The layer check preserves the original `evaluation`, the independent `quality_check` with its triggering `criterion`, and the final `accepted` flag. The generator is never called for this check.

### Reassess a saved run

For text and image runs, inspect the JSON records and WAVs directly. To listen again using only the local Omni worker, use the following commands. Reassessment writes a separate directory under `outputs/` and leaves the original run and mix unchanged.

```bash
python scripts/review_saved.py outputs/scene
python scripts/review_saved.py --v2a-only outputs/scene
```

Use the second command only if video-first windows were recorded. Keep the selected recordings and their source layers within the case directory. Relative WAV paths resolve from that directory. The review report flags missing layers and references to other runs. New listening scores describe the saved takes.
