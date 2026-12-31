"""Exercise real resident models and save inspectable local responses."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audiogenie import media
from audiogenie.plan import Event, write
from audiogenie.review import evaluate, transcribe, speech_check
from audiogenie.sound_effect import listen_events, missing_effect_reason, video_request
from audiogenie.tools import PlannerLLM, Services


def same_take(key, saved, model, request):
    previous = saved.get(key, {})
    if previous.get("model", model) != model:
        return False
    if "request" not in previous:
        # Old probes can differ from the current inputs. Only reuse a known match.
        return False
    old = dict(previous["request"])
    if key == "video":
        # The same input.mp4 was copied into the new output directory.
        old["video"] = request["video"]
    return old == request


def check_foley(services, audio, request, entry):
    """Score the target separately so it cannot influence the blind inventory."""
    event = Event("foley", "sound_effect", 0, request["duration"], request["prompt"])
    entry["quality_reviews"] = []
    rating = entry["quality"] = evaluate(
        services,
        event,
        audio,
        [],
        inputs=request,
        trace=entry["quality_reviews"],
        folder=audio.parent,
    )
    if rating["issues"]:
        raise ValueError(f"{', '.join(rating['issues'])} {rating['feedback']}")


def probe_requests():
    """Return independent, fixed diagnostic inputs for the two audio workers."""
    return {
        "speech": (
            "CosyVoice2",
            {
                "text": "语音测试。",
                "language": "zh",
                "seed": 42,
                "instruction": "请清晰朗读。",
                "duration": 3,
            },
        ),
        "foley": (
            "MMAudio",
            {"prompt": "One short test beep", "duration": 2, "seed": 42},
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path)
    source.add_argument(
        "--resume",
        type=Path,
        help="Reuse a smoke directory's plan and WAVs in a new test",
    )
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args()
    previous = args.resume.resolve() if args.resume else None
    if previous:
        saved = json.loads((previous / "smoke.json").read_text(encoding="utf-8"))
        if not saved.get("model") or not isinstance(saved.get("planner"), dict):
            parser.error("Missing saved smoke plan")
        if (
            saved.get("has_video", "video" in saved)
            and not (previous / "input.mp4").is_file()
        ):
            parser.error("Missing saved input.mp4")
    folder = (
        args.outdir
        or Path("outputs") / datetime.now().strftime("smoke-%Y%m%d-%H%M%S-%f")
    ).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    required = ["listener", "MMAudio", "CosyVoice2"]
    services = Services(required)
    if missing := set(required) - services.available.keys():
        parser.error(f"Missing services: {sorted(missing)}")
    requests = probe_requests()
    video = folder / "input.mp4"
    if previous and (previous / "input.mp4").is_file():
        shutil.copyfile(previous / "input.mp4", video)
        seconds = min(8, media.video_duration(video))
    elif args.video:
        seconds = min(8, media.video_duration(args.video))
        media.clip(args.video, 0, seconds, video)
    if video.is_file():
        requests["video"] = ("MMAudio", video_request(video, seconds, 43))
    if previous:
        results = dict(
            model=saved["model"], planner=saved["planner"], resumed_from=str(previous)
        )
    else:
        llm = PlannerLLM()
        frames = media.visuals(None, video, seconds) if args.video else []
        results = {
            "model": llm.model,
            "planner": llm.ask(
                'Describe the scene in one sentence as {"caption":"..."}.',
                {
                    "text": "Describe the supplied frames."
                    if args.video
                    else "An empty room"
                },
                frames,
            ),
        }
    results["has_video"] = "video" in requests
    report = folder / "smoke.json"
    print("Report", report, flush=True)
    write(report, results)
    failed = []
    for key, (model, request) in requests.items():
        audio = folder / (key + ".wav")
        entry = results[key] = dict(model=model, request=request, reviews=[])
        stage = "render"
        try:
            if (
                previous
                and (previous / audio.name).is_file()
                and same_take(key, saved, model, request)
            ):
                stage = "reuse"
                shutil.copyfile(previous / audio.name, audio)
                entry["reused"] = True
                duration = media.validate_wav(audio)
            else:
                duration = services.render(model, request, audio)
            stage = "listen"
            entry.update(status="listening", seconds=duration)
            write(report, results)
            if key == "speech":
                observed = transcribe(services, audio, entry["reviews"])
                entry["transcript"] = observed
                issue = speech_check(request["text"], request["instruction"], observed)
                if issue:
                    raise ValueError(issue)
            else:
                observed = listen_events(services, audio, duration, entry["reviews"])
                entry["sounds"] = observed
                stage = "quality"
                if reason := missing_effect_reason(observed):
                    raise ValueError(f"No sound effect detected: {reason}")
                if key == "foley":
                    check_foley(services, audio, request, entry)
            entry.update(status="ok", listener=entry["reviews"][-1]["answer"])
            print(key, "ok", json.dumps(observed, ensure_ascii=False), flush=True)
        except Exception as exc:
            entry.update(status="failed", stage=stage, error=str(exc))
            failed.append(key)
            print(key, stage, "failed", exc, file=sys.stderr, flush=True)
        write(report, results)
    print("Report", report)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
