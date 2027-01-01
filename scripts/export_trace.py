"""Build a local, self-contained video run inspector without loading any model."""

import argparse
import base64
from collections import Counter
from dataclasses import asdict
import json
import math
import mimetypes
import re
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audiogenie.media import signal_info
from audiogenie.plan import Event
from audiogenie.planning import apply_updates
from audiogenie.review import signal_issues
from scripts.trace_viewer.media import prepare, preview_encoder, waveform

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
TEMPLATE = ROOT / "scripts/trace_viewer"


def read(path, default=None):
    if not path.is_file():
        return default
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    return json.loads(raw)


def replay(trace, pending, final):
    """Derive historical event states from persisted patches. No fabricated LLM prompts."""
    if not trace or all("request" in r for r in trace):
        return []
    working = [Event.parse(e, i) for i, e in enumerate(pending)]
    derived = []
    active = {}
    applied = {}
    for row in trace:
        kind = row.get("kind")
        role = row["role"]
        own = [e for e in working if e.audio_type == kind]
        if role == "mix supervisor":
            before, after = working, []
        elif role == "level adjustment":
            before = working
            after = apply_updates(own, row["response"], [], levels=True)
            applied.update({e.id: e for e in after})
        else:
            names = list(
                dict.fromkeys(
                    n
                    for e in final
                    if e["audio_type"] == kind
                    for n in e["model_candidates"]
                )
            )
            if not names:
                return []
            before = active.get(kind) or apply_updates(own, {}, names)
            after = apply_updates(before, row["response"], names)
            active[kind] = after
            updated = {e.id: e for e in after}
            working = [updated.get(e.id, e) for e in working]
        derived.append(
            dict(before=[asdict(e) for e in before], after=[asdict(e) for e in after])
        )
    if [asdict(applied.get(e.id, e)) for e in working] != final:
        return []
    return derived


def checked(path):
    p = Path(path).resolve()
    if not p.is_relative_to(PROJECT) or not p.is_file():
        raise ValueError(f"Expected an existing project asset: {p}")
    return p


class Archive:
    def __init__(self):
        self.files = {}
        self.info = {}
        self.alias = {}

    def add(self, path):
        if str(path) in self.alias:
            return self.alias[str(path)]
        p = checked(path)
        if p not in self.files:
            key = f"b{len(self.files)}"
            mime = {".webm": "video/webm", ".wav": "audio/wav"}.get(
                p.suffix
            ) or mimetypes.guess_type(p.name)[0]
            info = dict(mime=mime, name=p.name, bytes=p.stat().st_size)
            if p.suffix == ".wav":
                info.update(waveform(p))
                if not math.isfinite(info["rms"]):
                    raise ValueError(f"Nonfinite recording: {p}")
            # A failed optional take must not leave an unplayable asset behind.
            self.files[p] = key
            self.info[key] = info
        self.alias[str(path)] = self.files[p]
        return self.files[p]

    def optional_wav(self, path):
        """A failed render may have logged its intended path before writing audio."""
        if isinstance(path, str) and path.endswith(".wav"):
            try:
                self.add(path)
            except (OSError, ValueError, RuntimeError):
                # Preserve the logged request. The viewer marks the missing take.
                pass

    def render(self, data, target):
        data.update(assets=self.info, alias=self.alias)
        shell = (TEMPLATE / "index.html").read_text()
        head, tail = shell.split("<!--ASSETS-->")
        head = head.replace("/*CSS*/", (TEMPLATE / "style.css").read_text())
        tail = tail.replace("/*JS*/", (TEMPLATE / "app.js").read_text())
        payload = json.dumps(
            data, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).replace("<", r"\u003c")
        target.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as out:
            try:
                out.write(head.encode())
                out.write(
                    (
                        '<script type="application/json" id="data">'
                        + payload
                        + "</script>"
                    ).encode()
                )
                for path, key in self.files.items():
                    out.write(
                        f'<script type="application/octet-stream" id="{key}">'.encode()
                    )
                    out.write(base64.b64encode(path.read_bytes()))
                    out.write(b"</script>\n")
                out.write(tail.encode())
                out.flush()
            except Exception:
                Path(out.name).unlink(missing_ok=True)
                raise
        path = Path(out.name)
        path.chmod(0o644)
        path.replace(target)
        print(
            f"{target}   {target.stat().st_size / 1048576:.1f} MiB, {len(self.files)} assets",
            flush=True,
        )


def playback_notes(windows, results):
    """Surface measured problems without rewriting historical acceptance decisions."""
    notes = []
    for key, result in results.items():
        if result.get("fallback_reason") == "verified_stem":
            notes.append(
                (
                    f"{key} 单轨备选",
                    "初审建议重试。生成预算用完后，Omni 独立复核通过，已标为备选。请对照场景试听。",
                    3,
                    key,
                )
            )
            continue
        if result.get("fallback_reason") == "verified_delivery":
            notes.append(
                (
                    "对白使用表演备选",
                    f"{key} 逐字匹配，表演复核后作为备选入混。请试听语气、角色和节奏。",
                    3,
                    key,
                )
            )
        elif not (result.get("accepted") or result.get("fallback")):
            checks = [
                node.get(name, {}).get("error")
                for node in result.get("nodes", [])
                for name in ("delivery_check", "stem_check")
            ]
            error = next(filter(None, checks), None)
            notes.append(
                (
                    f"{key} 未入混",
                    f"独立复核未完成。{error}"
                    if error
                    else "本段没有合格候选。可逐次试听，查看模型评分、复听错误和信号检查。",
                    3,
                    key,
                )
            )
    for i, window in enumerate(windows):
        if window.get("error"):
            notes.append(
                (
                    f"首轮窗口 {i + 1} 有异常",
                    "请检查复听记录和实际入混片段。其他窗口及通过验证的补音仍然有效。",
                    1,
                    i,
                )
            )
    if windows and not any(w.get("accepted") for w in windows):
        notes.append(
            (
                "首轮音效未入混",
                "请切换「首轮音效」和「最终混音」对照试听。可在视频音效阶段查看每个事件未被采纳的原因。",
                1,
                0,
            )
        )
    for key, result in results.items():
        if not (result.get("accepted") or result.get("fallback")):
            continue
        index = result.get("node")
        nodes = result.get("nodes", [])
        if not index or index >= len(nodes) or "event" not in nodes[0]:
            continue
        info = nodes[index].get("evaluation", {}).get("signal", {})
        if (
            not {"rms_dbfs", "peak_dbfs", "leading_silence", "clipping_risk"}
            <= info.keys()
        ):
            continue
        event = Event.parse(nodes[0]["event"], 0)
        # Old runs did not record the short-window peak. Re-measure only
        # borderline cases with a local WAV, leaving archived scores intact.
        wav = nodes[index].get("wav")
        if (
            event.audio_type == "sound_effect"
            and 0.3 <= event.duration <= 2
            and event.volume_db >= -15
            and info["rms_dbfs"] < -50
            and "max_10ms_rms_dbfs" not in info
            and wav
            and Path(wav).is_file()
        ):
            try:
                info = {**info, **signal_info(wav)}
            except (ValueError, RuntimeError, OSError):
                pass  # Playback can still show the archived measurements.
        issues = signal_issues(event, info)
        if not set(issues) & {"weak_foreground", "late_onset"}:
            continue
        label = "前景音效偏弱" if "weak_foreground" in issues else "起音偏晚"
        note = (
            f"事件区间 {event.start_time:g}–{event.end_time:g} 秒。入混前峰值 "
            f"{info['peak_dbfs']:.1f} dBFS，RMS {info['rms_dbfs']:.1f} dBFS，"
            f"开头静音 {info['leading_silence']:.3f} 秒。这是按当前规则复查的结果，原始评审记录保持不变。"
        )
        notes.append((f"{key} · {label}", note, 3, key))
    return notes


def sample_rows(path):
    """Read a single video run or a batch manifest. Use the run's saved event plan."""
    if path.name != "stage3_output.json":
        return read(path)["samples"]
    folder = path.parent
    final = read(path)
    source = final.get("source", {})
    if not source.get("video"):
        raise ValueError(
            "The viewer needs a video run with saved source metadata or a batch summary"
        )
    plan = checked(folder / "original.jsonl")
    return [
        dict(
            case=re.sub(r"[^A-Za-z0-9_-]", "_", folder.name) or "run",
            title=folder.name,
            outdir=str(folder),
            plan=str(plan),
            auto_plan=source.get("auto_plan", False),
            brief=source.get("text"),
            video=source["video"],
            duration=source["duration"],
            event_counts=Counter(event["audio_type"] for event in read(plan)),
            status=final["status"],
            mixed=final.get("mixed", {}),
        )
    ]


def case_data(summary, row, pack, cache):
    key = row["case"]
    folder = Path(row["outdir"]).resolve()
    if not folder.is_relative_to(PROJECT) or not folder.is_dir():
        raise ValueError(f"Expected a project-local run directory: {folder}")
    checked(row["video"])
    if row.get("mixed", {}).get("video"):
        checked(row["mixed"]["video"])

    def load(name, default=None):
        path = folder / name
        return read(checked(path)) if path.is_file() else default

    s1 = load("stage1_output.json", {})
    pending = load("pending.jsonl", [])
    wins = load("v2a.json", [])
    trace = load("stage2_trace.json", [])
    s2 = load("stage2_output.json", {})
    s3 = load("stage3_output.json", {})
    seg = load("stage3_mix_segments.json", [])
    derived = replay(trace, pending, s2.get("events", []))
    for window in wins:
        if window.get("wav") and Path(window["wav"]).is_file():
            checked(window["wav"])
    directory = (cache / summary.parent.name / key).resolve()
    if not directory.is_relative_to(PROJECT):
        raise ValueError("Preview directory must stay within the project")
    files = prepare(row, wins, directory.parent)
    _, preview = preview_encoder()
    asset = {
        x: pack.add(files / (x + ext))
        for x, ext in [("thumb", ".jpg"), ("poster", ".jpg"), ("first", f".{preview}")]
    }
    if row.get("mixed", {}).get("video"):
        asset.update(
            final=pack.add(files / f"final.{preview}"),
            mp4=pack.add(row["mixed"]["video"]),
            master=pack.add(row["mixed"]["audio"]),
        )
    for w in wins:
        if w.get("wav") and Path(w["wav"]).is_file():
            pack.add(w["wav"])
        for review in w.get("reviews", []):
            if review.get("window_interval") or review.get("opening_pass"):
                pack.optional_wav(review.get("wav"))
    for t in s3.get("results", {}).values():
        for n in t["nodes"][1:]:
            for wav in [n.get("wav"), n.get("fit", {}).get("source_wav")]:
                if wav and Path(wav).is_file():
                    pack.add(wav)
            if n.get("action") == "motion":
                pack.optional_wav(n.get("args", {}).get("input"))
            ending = (n.get("evaluation") or {}).get("fade_check")
            if isinstance(ending, dict):
                pack.optional_wav(ending.get("wav"))
            plan = n.get("layer_plan")
            if isinstance(plan, dict) and isinstance(plan.get("layers"), list):
                for layer in plan["layers"]:
                    if isinstance(layer, dict):
                        pack.optional_wav(layer.get("wav"))
    for s in seg:
        pack.add(s["wav_file"])
    initial = load("original.jsonl", [])
    data = dict(
        key=key,
        title=row.get("title", key),
        labels=row.get("labels", {}),
        batch=summary.parent.name,
        row=row,
        asset=asset,
        plan=read(checked(row["plan"])),
        initial=initial,
        planning=load("stage1_trace.json", {}),
        s1=s1,
        pending=pending,
        wins=wins,
        fixed=load("video_segments.json", []),
        trace=trace,
        replay=derived,
        s2=s2,
        s3=s3,
        mix=seg,
        supervision=load("mix_trace.json", {}),
        unresolved=load("unresolved.jsonl", []),
        notes=playback_notes(wins, s3.get("results", {})),
    )
    print(
        key,
        len(wins),
        "windows",
        len(trace),
        "steps",
        len(derived),
        "replayed",
        flush=True,
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "runs",
        nargs="+",
        type=Path,
        help="Video run directories or batch summary.json files",
    )
    p.add_argument("--output", type=Path, default=PROJECT / "audiogenie_trace.html")
    p.add_argument("--case", action="append", help="Select specific cases")
    p.add_argument(
        "--split-dir",
        type=Path,
        help="Additionally export one independent file per demo",
    )
    opts = p.parse_args()
    if opts.split_dir and not opts.split_dir.resolve().is_relative_to(PROJECT):
        p.error("Use a project-local directory for exported case files")
    target = opts.output.resolve()
    if not target.is_relative_to(PROJECT) or target.suffix.lower() != ".html":
        p.error("Select a project-local .html output")
    pack = Archive()
    rows = []
    cache = target.parent / "media"
    for run in opts.runs:
        if run.is_dir():
            run = run / (
                "summary.json"
                if (run / "summary.json").is_file()
                else "stage3_output.json"
            )
        path = checked(run)
        for row in sample_rows(path):
            if not re.fullmatch("[A-Za-z0-9_-]+", row["case"]):
                p.error("Invalid case identifier")
            if opts.case and row["case"] not in opts.case:
                continue
            if row.get("status") == "checked" or not row.get("outdir"):
                continue
            if any(c["key"] == row["case"] for c in rows):
                p.error("Select batches with unique case names")
            local = Archive() if opts.split_dir else pack
            data = case_data(path, row, local, cache)
            if opts.split_dir:
                # Keep keys unique in the combined file without duplicating assets per case.
                prefix = row["case"] + "-"
                local.files = {p: prefix + k for p, k in local.files.items()}
                local.info = {prefix + k: v for k, v in local.info.items()}
                local.alias = {p: prefix + k for p, k in local.alias.items()}
                data["asset"] = {a: prefix + k for a, k in data["asset"].items()}
                local.render(
                    dict(cases=[data]),
                    opts.split_dir / (row["case"] + ".html"),
                )
                pack.files.update(local.files)
                pack.info.update(local.info)
                pack.alias.update(local.alias)
            rows.append(data)
    if not rows:
        p.error("No cases selected")
    pack.render(dict(cases=rows), target)


if __name__ == "__main__":
    main()
