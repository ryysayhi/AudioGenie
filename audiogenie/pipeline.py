"""Orchestrate the three stages. All per-run decisions are local to the output directory."""

from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import media
from .plan import Plan, number, write, write_events
from .planning import plan_scene, refine
from .search import search
from .sound_effect import SoundEffectExpert


def _seed_slots(planned, pending):
    """Keep each original event's random stream when its neighbors are covered."""
    slots = {event.id: i for i, event in enumerate(planned)}
    for event in pending:
        # A split event has new IDs. Allocate each gap its own block after
        # the original plan, without shifting any unaffected event.
        yield slots.setdefault(event.id, len(slots)), event


class AudioGenieSystem:
    def __init__(self, llm, services, outdir):
        self.llm = llm
        self.services = services
        self.out = Path(outdir).resolve()

    def run(
        self,
        *,
        text=None,
        image=None,
        video=None,
        plan=None,
        duration=None,
        video_first=True,
        confidence=0.8,
        seed=42,
        max_depth=3,
        max_siblings=3,
        plan_only=False,
        allow_fallback=True,
    ):
        if not any((text, image, video, plan)):
            raise ValueError("Supply text, image, video or a plan")
        if max_depth < 1 or max_siblings < 1:
            raise ValueError("Search bounds must be positive")
        if video:
            duration = media.video_duration(video)
        if duration is not None:
            duration = number(duration, 0.001)
        self.out.mkdir(parents=True, exist_ok=True)
        context = {
            "text": text,
            "duration": duration,
            "has_video": bool(video),
            "has_image": bool(image),
        }
        if plan:
            initial = Plan.read(Path(plan), duration)
        else:
            frames = media.visuals(image, video, duration)
            draft, initial = plan_scene(
                self.llm, context, frames, trace_path=self.out / "stage1_trace.json"
            )
            write(self.out / "draft.json", draft)
        write(self.out / "stage1_output.json", asdict(initial))
        write_events(self.out / "original.jsonl", initial.events)
        if plan_only:
            return asdict(initial)
        duration = duration or max(e.end_time for e in initial.events)
        if "listener" not in self.services.available:
            raise RuntimeError("Audio supervision requires scripts/serve.sh listener")
        expert = SoundEffectExpert(self.services, self.out, confidence)
        pending, segments = expert.video_first(
            initial.events, video, duration, seed, video_first
        )
        write(self.out / "video_segments.json", segments)
        context["video_effects"] = [
            span for track in segments for span in track["accepted"]
        ]
        refined = refine(
            self.llm,
            self.services,
            Plan(pending, initial.visual_caption),
            context,
            residual_origins=expert.residual_origins,
            trace_path=self.out / "stage2_trace.json",
        )
        write(self.out / "stage2_output.json", asdict(refined))
        write_events(self.out / "stage2.jsonl", refined.events)
        results = {}
        unresolved = []
        fallback = []

        def generate(item):
            i, event = item
            return search(
                event,
                self.services,
                self.out / "events" / event.id,
                seed + i * max_siblings,
                max_depth,
                max_siblings,
                allow_fallback=allow_fallback,
                retry_window=expert.retry_window(event, refined.events),
                origin=expert.residual_origins.get(event.id),
                expert=self.llm,
            )

        # Model workers serialize their own synthesis. Independent events can
        # be reviewed concurrently. Preserve input order and deterministic seeds.
        replicas = getattr(self.services, "listener_urls", [])
        count = min(3, len(replicas)) if isinstance(replicas, list) else 1
        items = _seed_slots(initial.events, refined.events)
        if count > 1:
            with ThreadPoolExecutor(max_workers=count) as pool:
                takes = list(pool.map(generate, items))
        else:
            takes = map(generate, items)
        for event, take in zip(refined.events, takes):
            results[event.id] = take
            if take.get("fallback"):
                fallback.append(event.id)
            elif not take["accepted"]:
                unresolved.append(event)
                continue
            segments.append(
                {
                    "id": event.id,
                    "audio_type": event.audio_type,
                    "start_time": event.start_time,
                    "end_time": event.end_time,
                    "volume_db": event.volume_db,
                    "wav_file": take["wav"],
                    "fallback": bool(take.get("fallback")),
                    **({"motion": take["motion"]} if take.get("motion") else {}),
                }
            )
        write(self.out / "stage3_mix_segments.json", segments)
        write_events(self.out / "unresolved.jsonl", unresolved)
        status = (
            "complete"
            if not (unresolved or fallback)
            else ("partial" if segments else "failed")
        )
        ids = [event.id for event in unresolved]
        mixed = media.mix(segments, duration, self.out, video) if segments else {}
        workers = getattr(self.services, "worker_models", {})
        write(
            self.out / "stage3_output.json",
            dict(
                source={
                    "video": str(Path(video).resolve()) if video else None,
                    "duration": duration,
                    "auto_plan": not bool(plan),
                    "text": text,
                },
                status=status,
                worker_models=workers if isinstance(workers, dict) else {},
                unresolved=ids,
                fallback=fallback,
                results=results,
                mixed=mixed,
            ),
        )
        return {
            "outdir": str(self.out),
            "status": status,
            "unresolved": ids,
            "fallback": fallback,
            "planned": len(initial.events),
            "residual": len(pending),
            "mixed": mixed,
        }
