"""仅复听已有 V2A 窗口和原选中录音，不生成、不混音、不修改原目录。"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit
from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audiogenie import Event, Plan, media
from audiogenie.plan import write, write_events
from audiogenie.review import MIN_SCORE, evaluate
from audiogenie.search import _continuity, _internal_gap, check_timing
from audiogenie.sound_effect import recheck_opening, review_window, subtract
from audiogenie.tools import Services, endpoint

ROOT = Path(__file__).resolve().parents[1]


def coverage(events, windows, spans):
    # Count each event once, even if split across windows or matched repeatedly.
    full, partial, missed = [], [], []
    for event in events:
        if event.audio_type != "sound_effect":
            continue
        if not any(s["id"] == event.id for s in spans):
            missed.append(event.id)
        elif subtract([event], spans):
            partial.append(event.id)
        else:
            full.append(event.id)
    return {
        "windows": len(windows),
        "accepted_windows": sum(bool(w.get("accepted")) for w in windows),
        "fully_covered": full,
        "partially_covered": partial,
        "uncovered": missed,
        "errors": [w["error"] for w in windows if "error" in w],
    }


def saved_wav(case, filename):
    wav = Path(filename)
    wav = (case / wav).resolve()
    if not wav.is_relative_to(case) or not wav.is_file():
        raise ValueError(f"未在原案例中找到录音 {filename}")
    return wav


def saved_layers(case, node):
    """Resolve archived layers against the same case as their composite."""
    if node.get("action") != "layers":
        return None
    plan = node.get("layer_plan") or {}
    layers = plan.get("layers")
    if not isinstance(layers, list) or len(layers) not in (2, 3):
        raise ValueError("分层录音缺少完整的分轨清单")
    return {
        **plan,
        "layers": [
            {**layer, "wav": str(saved_wav(case, layer["wav"]))} for layer in layers
        ],
    }


def revisit(case, out, services, *, v2a_only=False):
    v2a = case / "v2a.json"
    if v2a_only and not v2a.is_file():
        raise ValueError(f"缺少首轮音轨记录 {v2a}")
    try:
        windows = json.loads(v2a.read_text()) if v2a.exists() else []
    except json.JSONDecodeError as exc:
        raise ValueError(f"{v2a} 为空或 JSON 格式错误") from exc
    if v2a_only and (not isinstance(windows, list) or not windows):
        raise ValueError(f"{v2a} 中没有可复听的首轮窗口")
    plan = Plan.read(case / "original.jsonl")
    results = (
        {}
        if v2a_only
        else json.loads((case / "stage3_output.json").read_text())["results"]
    )
    out.mkdir()
    report = out / "review.json"
    previous = [span for w in windows for span in w.get("accepted", [])]
    confidence = 0.8
    clip_dir = out / "v2a"
    after, takes, errors = [], {}, []
    record = dict(
        source=str(case),
        old_coverage=coverage(plan.events, windows, previous),
        windows=after,
        takes=takes,
        errors=errors,
    )
    for index, old in enumerate(windows):
        start, end = old["start"], old["end"]
        local = [
            replace(
                e,
                start_time=max(0, e.start_time - start),
                end_time=min(e.end_time, end) - start,
            )
            for e in plan.events
            if e.audio_type == "sound_effect"
            and e.start_time < end
            and e.end_time > start
        ]
        entry = dict(start=start, end=end, wav=old.get("wav"), old=old, accepted=[])
        after.append(entry)
        try:
            wav = saved_wav(case, old["wav"])
            # The cross-window pass must read this validated path too, including
            # when an archived file name is relative to the case directory.
            entry["wav"] = str(wav)
            audible = min(end - start, media.validate_wav(wav))
            entry["accepted"] = review_window(
                services,
                wav,
                local,
                start,
                audible,
                confidence,
                entry,
                clip_dir=clip_dir,
            )
        except Exception as exc:
            entry["error"] = str(exc)
        if "error" in entry:
            errors.append(f"V2A {index} — {entry['error']}")
        write(report, record)
    recheck_opening(services, after, plan.events, confidence, clip_dir)
    accepted = [s for w in after for s in w["accepted"]]
    record["new_coverage"] = coverage(plan.events, after, accepted)
    if v2a_only:
        pending = out / "pending.jsonl"
        write_events(pending, subtract(plan.events, accepted))
        record["pending"] = str(pending)
        write(report, record)
        return dict(
            source=str(case),
            report=str(report),
            pending=str(pending),
            old_coverage=record["old_coverage"],
            new_coverage=record["new_coverage"],
            errors=errors,
        )
    # The selected stem belongs to the archived mask, even if today's
    # listener would subtract a different set of intervals.
    origins = {}
    subtract(plan.events, previous, origins=origins)
    for key, result in results.items():
        if result.get("node") is None:
            continue
        nodes = result["nodes"]
        node = nodes[result["node"]]
        scores = result["scores"]
        issues = result.get("issues", [k for k, v in scores.items() if v < MIN_SCORE])
        take = takes[key] = dict(
            node=result["node"],
            source_wav=result["wav"],
            model=node["model"],
            old=dict(scores=scores, issues=issues),
            reviews=[],
        )
        try:
            event = Event.parse(nodes[0]["event"], 0)
            if event.id != key:
                raise ValueError("录音目标和事件 ID 不一致")
            folder = out / "events" / event.id
            folder.mkdir(parents=True)
            source = saved_wav(case, result["wav"])
            fit = take["fit"] = media.fit_take(source, folder / "fitted.wav", event)
            # Refinements inherit the actual arguments of their generation ancestor.
            inputs = next(
                (
                    n["args"]
                    for n in reversed(nodes[1 : result["node"] + 1])
                    if n["type"] == "generation"
                ),
                {},
            )
            origin = origins.get(key)
            texture = node.get("action") in ("layers", "sustain")
            restricted = (
                texture
                or node.get("action") == "motion"
                or _internal_gap(event, origin)
            )
            take["new"] = evaluate(
                services,
                event,
                fit["wav"],
                [] if restricted else ["trim", "denoise", "normalize"],
                inputs=inputs,
                trace=take["reviews"],
                folder=folder,
                continuity=_continuity(event, origin),
                texture_repair=texture,
                layer_plan=saved_layers(case, node),
            )
            checked = dict(
                type=node.get("type", "generation"),
                model=node["model"],
                action=node.get("action", "generate"),
                args=node.get("args", {}),
                wav=fit["wav"],
                fit=fit,
                evaluation=take["new"],
            )
            check_timing(event, origin, checked)
            if "timing_check" in checked:
                take["timing_check"] = checked["timing_check"]
        except Exception as exc:
            take["error"] = str(exc)
            errors.append(f"{key} — {exc}")
        write(report, record)
    write(report, record)
    return dict(
        source=str(case),
        report=str(report),
        old_coverage=record["old_coverage"],
        new_coverage=record["new_coverage"],
        selected=len(takes),
        old_pass=sum(not t["old"]["issues"] for t in takes.values()),
        new_pass=sum("new" in t and not t["new"]["issues"] for t in takes.values()),
        errors=errors,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path, help="单案例输出目录")
    parser.add_argument(
        "--v2a-only",
        action="store_true",
        help="只复听首轮视频音效，比较事件覆盖并另存 pending.jsonl",
    )
    args = parser.parse_args(argv)
    url = urlsplit(endpoint("listener"))
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("复听仅允许本机 listener")
    services = Services(["listener"])
    if "listener" not in services.available:
        parser.error("本机 listener 未就绪")
    output = ROOT / "outputs" / datetime.now().strftime("review-%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    summary = output / "summary.json"
    rows = []
    print(
        "仅复听原有首轮视频音轨，在新目录中保存覆盖结果与待生成事件。"
        if args.v2a_only
        else "复听同一来源的录音，先按事件时长适配原选中候选。新分数不代表重新生成。",
        flush=True,
    )
    for i, case in enumerate(args.cases, 1):
        case = case.resolve()
        print(f"{i}/{len(args.cases)} 复听 {case.name}", flush=True)
        try:
            row = revisit(
                case, output / f"{i:02}-{case.name}", services, v2a_only=args.v2a_only
            )
            if args.v2a_only:
                for key, title in (
                    ("old_coverage", "原结果"),
                    ("new_coverage", "复听结果"),
                ):
                    stats = row[key]
                    print(
                        f"{title}  完全覆盖 {stats['fully_covered']}  "
                        f"部分覆盖 {stats['partially_covered']}  未覆盖 {stats['uncovered']}"
                    )
                print(row["report"])
                print(row["pending"])
            else:
                print(
                    f"原入选 {row['selected']} 条，旧达标 {row['old_pass']} 条，新达标 {row['new_pass']} 条。"
                )
        except Exception as exc:
            row = dict(source=str(case), errors=[str(exc)])
        for error in row["errors"]:
            print(error, file=sys.stderr)
        rows.append(row)
        write(summary, dict(listener=endpoint("listener"), cases=rows))
    print(summary, flush=True)
    return int(any(r["errors"] for r in rows))


if __name__ == "__main__":
    tmp = ROOT.parent / ".tmp"
    tmp.mkdir(exist_ok=True)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", TMPDIR=str(tmp), no_proxy="127.0.0.1,localhost,::1"
    )
    sys.exit(main())
