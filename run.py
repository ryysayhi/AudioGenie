"""Plan with a configurable LLM, then generate, evaluate and mix locally."""

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path

from audiogenie import AudioGenieSystem
from audiogenie.providers import PROVIDERS
from audiogenie.tools import MUSIC_MODES, PlannerLLM, Services, TOOLS, discover


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text")
    p.add_argument("--image", type=Path)
    p.add_argument("--video", type=Path)
    p.add_argument(
        "--plan", type=Path, help="Reviewed JSON/JSONL, skip automatic stage 1"
    )
    p.add_argument(
        "--duration",
        type=float,
        help="Seconds for text or image. Video sets its own duration",
    )
    p.add_argument("--outdir", type=Path)
    p.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="Planner preset (LLM_PROVIDER, default auto). See docs/Providers.md",
    )
    p.add_argument("--base-url", help="Planner API root, including the version path")
    p.add_argument(
        "--model",
        "--llm",
        help="Planner model ID. Local servers can auto-discover a single model",
    )
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--no-video-first", action="store_true")
    p.add_argument("--confidence", type=float, default=0.8)
    p.add_argument("--max-depth", "--max_depth", type=int, default=3)
    p.add_argument("--max-siblings", "--max_siblings", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--music-backend",
        choices=MUSIC_MODES,
        default="auto",
        help="auto prefers MusicGen, both lets the expert rank both workers",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exclude even aligned, near-threshold fallback takes",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Show deployed LLM and available generation services",
    )
    p.add_argument(
        "--require", nargs="+", choices=TOOLS, help="Fail if a named service is offline"
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.check and not any((args.text, args.image, args.video, args.plan)):
        p.error("supply --text, --video, --image or --plan")
    required = args.require or []
    if args.music_backend == "both":
        required = [*required, "MusicGen", "InspireMusic"]
    services = (
        Services([])
        if args.plan_only and not (args.check or args.require)
        else discover(args.music_backend, required)
    )
    llm = None
    if args.check or not (args.plan_only and args.plan):
        try:
            llm = PlannerLLM(args.base_url, args.model, provider=args.provider)
        except (ValueError, RuntimeError) as exc:
            p.error(str(exc))
    if args.check:
        if llm.model not in llm.list_models():
            p.error(f"LLM {llm.model!r} is not deployed")
        print(
            json.dumps(
                {
                    "llm": llm.model,
                    "provider": llm.provider,
                    "services": services.available,
                    "listener": services.listener_info,
                    "listener_urls": services.listener_urls,
                },
                indent=2,
            )
        )
    missing = (
        set(required) - services.available.keys()
        if not args.plan_only or args.check or args.require
        else set()
    )
    if missing:
        p.error(f"Offline services: {sorted(missing)}")
    if args.check:
        return
    out = args.outdir or Path("outputs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if out.exists() and any(out.iterdir()):
        p.error("Choose an empty --outdir to preserve prior records")
    system = AudioGenieSystem(llm, services, out)
    result = system.run(
        text=args.text,
        image=args.image,
        video=args.video,
        plan=args.plan,
        duration=args.duration,
        plan_only=args.plan_only,
        video_first=not args.no_video_first,
        max_depth=args.max_depth,
        max_siblings=args.max_siblings,
        confidence=args.confidence,
        seed=args.seed,
        allow_fallback=not args.strict,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("fallback"):
        logging.warning("Mixed near-threshold takes for review: %s", result["fallback"])
    if result.get("unresolved"):
        logging.warning(
            "Excluded unverified events from the mix: %s", result["unresolved"]
        )
    if result.get("status") == "failed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
