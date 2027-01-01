"""Bounded generation siblings and non-generative refinement children."""

from dataclasses import asdict
import json
import logging
import re
from pathlib import Path

from . import ambience, media
from .dynamics import motion_direction, pass_anchor, shape_motion, timing_issue
from .plan import number, write
from .planning import revise_prompt
from .review import (
    MIN_SCORE,
    ask_audio,
    brief_sequence,
    evaluate,
    exact_script,
    excluded_music_terms,
    local_description,
    moving_texture,
    music_terms,
    ordered_actions,
    requested_fade,
    stem_description,
)

LOG = logging.getLogger(__name__)


# Match explicit review language. High pitch, distortion, repetition and even
# silence may be intentional parts of a sound, so do not filter their names.
_NEGATIVE_REVIEW = re.compile(
    r"\b(?:does not|doesn't|do not|don't|fails? to)\s+(?:match|align with|resemble|fit)\s+"
    r"(?:(?:the|a|an)\s+)?(?:described|description|target|requested|desired|expected|prompt)\b"
    r"|(?:不符合|不匹配)(?:原始|预期|所述|给定)?(?:目标|描述|要求)",
    re.IGNORECASE,
)


def _retry_prompt(report):
    text = report.get("revised_prompt")
    if not isinstance(text, str) or not text.strip():
        return None, "no_revision"
    text = text.strip()
    if _NEGATIVE_REVIEW.search(" ".join(text.split())):
        return None, "negative_review"
    if text in (report.get("feedback"), report.get("observations")):
        return None, "copied_review"
    return text, None


_LOFI = re.compile(r"\b(?:lo[- ]?fi|low[- ](?:quality|fidelity))\b|低保真|低音质", re.I)

# Only a suffix made entirely of production terms may be discarded. Any
# new source, specific action, sequence or timing stays in the generation cue.
_MIX_NOTES = frozenset(
    """
    a an the and with without of to in or be is should must between each no
    multi multiple different single dominant clearly clear distinct clean
    separated separation overlapping layered balanced dynamic rich mix mixing
    effects sound sounds audio recording distortion clipping artifacts
""".split()
)


def _effect_revision(event, text):
    """Avoid feeding the listener's format notes back as sound sources."""
    brief = event.description + " " + event.refined_inputs["MMAudio"]["prompt"]
    if _LOFI.search(text) and not _LOFI.search(brief):
        return None, "unrequested_low_fidelity"
    # A location in an action description is not a request for an extra
    # ambience track. Only remove a newly appended, standalone background.
    if brief_sequence(event) and not re.search(
        r"\b(?:ambient|ambience|ambiance|background)\b|环境声|背景声", brief, re.I
    ):
        text = re.sub(
            r",\s+with (?:an? )?(?:[\w-]+ )?ambient background[.!]?$",
            ".",
            text,
            flags=re.I,
        )
    if re.search(r"\b(?:mono|stereo)\b|单声道|立体声", brief, re.I):
        return text, None
    # Only strip complete, redundant sentences. Keep acoustic details
    # in mixed sentences, such as a verb describing motion.
    clean = re.sub(
        r"(?:^|(?<=[.!?])\s+)The (?:recording|audio|sound) should be (?:in )?mono"
        r"(?:,? with no stereo panning)?(?:,? and (?:should )?last (?:for )?[\d.]+ seconds?)?\.(?=\s|$)",
        "",
        text,
        flags=re.I,
    ).strip()
    goal = event.description.strip()
    if clean.startswith(goal) and re.search(r"\b(?:layered|overlapping)\b", goal, re.I):
        tail = clean[len(goal) :].strip()
        words = re.findall(r"\w+", tail.casefold())
        if (
            words[:2] in (["the", "sound"], ["the", "mix"], ["the", "audio"])
            and set(words) <= _MIX_NOTES
        ):
            clean = goal
    return (clean, None) if clean else (None, "format_only")


def _validate_revision(event, name, text):
    if event.audio_type == "music":
        approved = event.refined_inputs[name]["prompt"]
        if excluded_music_terms(approved, text):
            return None, "contradicts_music_goal"
    elif name == "MMAudio":
        return _effect_revision(event, text)
    return text, None


def _fresh_revision(prompt, previous):
    """Do not overwrite a new, usable cue from the audio supervisor."""

    def normalize(text):
        return " ".join(re.findall(r"\w+", local_description(text).casefold()))

    cue = normalize(prompt or "")
    return bool(cue) and all(
        cue != normalize(n["args"].get("prompt", "")) for n in previous
    )


def _expert_retry(event, name, args, nodes, expert, final, origin):
    """Revisit the original cue when the listener's suggestions drift from it."""
    music = event.audio_type == "music"
    if not music and (name != "MMAudio" or not final):
        return None
    prior = [
        n
        for n in nodes
        if n["type"] == "generation" and n["model"] == name and "evaluation" in n
    ][-2:]
    if not prior:
        return None
    missed_twice = len(prior) == 2 and all(
        "alignment" in n["evaluation"]["issues"] for n in prior
    )
    if music:
        last = prior[-1]
        required = set()
        if "unconfirmed_music" in last["evaluation"]["issues"]:
            trigger = "unconfirmed_music"
            required.update(last["evaluation"]["parts"][0]["music_check"]["terms"])
        elif last.get("retry_prompt", {}).get("reason") == "contradicts_music_goal":
            trigger = "contradicts_music_goal"
            required.update(
                excluded_music_terms(
                    event.refined_inputs[name]["prompt"],
                    last["evaluation"]["revised_prompt"],
                )
            )
        elif final and missed_twice:
            trigger = "repeated_mismatch"
        else:
            return None
    elif missed_twice:
        fresh = _fresh_revision(args.get("prompt"), prior)
        isolated = origin is None and not any(n["args"].get("video") for n in prior)
        short = isolated and event.duration <= 1
        severe = short and all(
            n["evaluation"]["scores"]["alignment"] <= 0.2 for n in prior
        )
        if short and (fresh or severe):
            args["duration"] = 2.0
        if severe:
            trigger = "severe_mismatch"
        elif isolated and moving_texture(event):
            trigger = "moving_texture"
        elif not fresh:
            trigger = "repeated_prompt"
        else:
            return None
    else:
        return None
    if expert is None:
        return None
    trace = dict(applied=False, trigger=trigger)
    if music and required:
        trace["preserve"] = sorted(required)
    try:
        prompt = revise_prompt(expert, event, prior, trace)
        if prompt and not _NEGATIVE_REVIEW.search(prompt):
            prompt, reason = _validate_revision(event, name, prompt)
            if prompt and music and not required.issubset(music_terms(prompt)):
                prompt, reason = None, "dropped_music_features"
            if prompt:
                args["prompt"] = prompt
                trace["applied"] = True
            else:
                trace["reason"] = reason
    except Exception:
        trace["error"] = "Expert prompt unavailable"
        LOG.warning("Using prior revision for %s after expert error", event.id)
    return trace


def _texture_candidate(event, node):
    """A wrong second text window can spoil an otherwise usable background."""
    report = node["evaluation"]
    return (
        event.audio_type == "sound_effect"
        and 8 < event.duration <= 16
        and event.volume_db <= -12
        and node["type"] == "generation"
        and node["model"] == "MMAudio"
        and not node["args"].get("video")
        and report["action"] == "retry"
        and set(report["issues"]) <= {"alignment", "aesthetics", "reviewer_retry"}
        and report["scores"]["quality"] >= MIN_SCORE
        and 0.4 <= report["scores"]["alignment"] < MIN_SCORE
    )


def _short_direction(direction):
    """Keep an acting cue, skipping continuity notes already covered by the role WAV."""
    clauses = [
        part.strip()
        for part in re.split(r"[，。！,;；.!?？\n]", direction)
        if part.strip()
    ]
    if len(clauses) < 2:
        return None
    for part in clauses:
        if re.fullmatch(
            r"(?:延续|沿用|保持|继续使用)(?:同一|相同|之前的|原来的).{0,8}(?:男声|女声|声音|音色|声线)"
            r"|(?:use|keep|continue with) (?:the )?same (?:\w+ )?voice",
            part,
            re.IGNORECASE,
        ):
            continue
        if len(part) >= 4:
            return part
    return None


def _condition_effect(args):
    """Separate explicit exclusions from positive MMAudio text conditioning."""
    prompt = args["prompt"].strip()
    # Only isolated negatives. Do not drop positive clauses following a negation.
    excludes = []

    def exclude(match):
        phrase = match["negative"].strip()
        if not phrase or re.search(r",|\b(?:only|but|except|then)\b", phrase, re.I):
            return match[0]
        excludes.append(phrase)
        return ""

    clean = re.sub(
        r"(?:[.,;]\s*|\s+)(?:(?:and\s+)?(?:with\s+)?no\s+|without\s+)"
        r"(?P<negative>[^.;!?]+?)(?:\s+should be present)?(?=\.|;|$)",
        exclude,
        prompt,
        flags=re.I,
    )
    # A reference to a later arrival describes the scene clock, not this bed.
    clean = re.sub(
        r"\s+before (?:the |a |an )?(?P<negative>[\w-]+(?: [\w-]+){0,3})['’]s arrival(?=[.!]|$)",
        exclude,
        clean,
        flags=re.I,
    ).strip(" ,;")
    if excludes and clean.strip(". "):
        args["prompt"] = clean
        args["negative_prompt"] = ", ".join(
            [args.get("negative_prompt") or "low quality", *excludes]
        )


def _continuity(event, origin):
    if origin is None:
        apex = pass_anchor(event)
        if apex is not None:
            return f"Closest approach around {apex:g} seconds in this clip. Listen for a rise then a fade."
        return None
    edges = []
    if _internal_gap(event, origin):
        edges.append(
            "Judge only this brief transition inside the same action. Reject a new attack, "
            "unrelated tone or abrupt noise. Choose accept or retry."
        )
    if event.start_time > origin.start_time:
        edges.append("An earlier part already exists. This clip may start mid-action.")
    if event.end_time < origin.end_time:
        edges.append(
            "The same sound continues immediately after this clip. Do not require a final peak, resolution or fade at the cut."
        )
    return " ".join(edges) or None


def _internal_gap(event, origin):
    return (
        event.audio_type == "sound_effect"
        and origin is not None
        and event.duration <= 0.25
        and origin.start_time < event.start_time
        and event.end_time < origin.end_time
    )


def check_timing(event, origin, node):
    """Run the same duration and envelope checks after live or archived reviews."""
    issue = None
    if (
        _internal_gap(event, origin)
        and node["fit"]["duration"] + 0.001 < event.duration
    ):
        issue = "short_gap_underfill"
    elif origin is None:
        issue = timing_issue(event, node, pass_anchor(event))
    if (
        not issue
        and not node["evaluation"]["issues"]
        and motion_direction(event, node, origin)
    ):
        issue = "flat_motion"
    if issue:
        node["evaluation"]["issues"].append(issue)
    return issue


def _repair(report, remaining):
    action = report["action"]
    if action not in remaining:
        return None
    if set(report["issues"]) & {
        "near_silence",
        "clipping_risk",
        "spoken_instruction",
        "script_mismatch",
    }:
        return None
    if report["scores"]["alignment"] == 0:
        return None
    if action == "trim" and report["signal"]["leading_silence"] < 0.03:
        return None
    return action


def _eligible(take):
    """Reserve only aligned, usable near misses for the budget-exhausted mix."""
    return (
        set(take["issues"]) <= {"quality", "aesthetics", "reviewer_repair"}
        and take["scores"]["alignment"] >= MIN_SCORE
        and min(take["scores"].values()) >= 0.5
    )


def _check_verdict(data, verdict, *, rescore, delivery=False):
    if data["verdict"] not in (verdict, "reject"):
        raise ValueError("Missing verification verdict")
    if not isinstance(data["evidence"], str) or not data["evidence"].strip():
        raise ValueError("Missing audible evidence")
    checked = dict(data, confidence=number(data["confidence"], 0, 1))
    if rescore and data["verdict"] == verdict:
        checked["alignment"] = number(data["alignment"], 0, 1)
    if delivery and data["verdict"] == verdict:
        checked["aesthetics"] = number(data["aesthetics"], 0, 1)
        if data.get("role_and_words_match") is not True:
            raise ValueError("Missing confirmation of the voice and script")
    return checked


def _review_candidate(event, node, services, continuity):
    """Ask Omni once about the best eligible retry after the normal search."""
    original = event.refined_inputs.get(node["model"], {})
    target = dict(
        kind=event.audio_type, source=event.object, description=stem_description(event)
    )
    if continuity:
        target["continuity"] = continuity
    speech = event.audio_type == "speech"
    key = "delivery_check" if speech else "stem_check"
    verdict = "usable_delivery" if speech else "usable_stem"
    scores = node["evaluation"]["scores"]
    delivery = speech and (
        scores["alignment"] < 0.6 or scores["aesthetics"] < MIN_SCORE
    )
    rescore = not speech or delivery or scores["alignment"] < MIN_SCORE
    if speech:
        target.update(
            script=event.text or original.get("text", ""),
            direction=event.instruction or original.get("instruction", ""),
            language=event.language or original.get("language", ""),
        )
        criteria = (
            "Require an intelligible verbatim script, correct language and voice. "
            "Reject read-aloud directions, the wrong character or emotion, extra or "
            "missing speech. Only minor differences in expression or pacing are acceptable. "
        )
    else:
        criteria = (
            "Require the specified source, action sequence and audible timing. "
            "For music check the genre, instrumentation and dynamic arc, not scene effects. "
            "Reject a missing main element, unrelated audio or a wrong source. "
            "Allow only small differences in timbre or emphasis. "
        )
    question = (
        "Listen independently to this isolated recording. Other tracks are mixed separately. "
        + criteria
        + "Reject audible distortion, truncation or uncertainty. Return only a JSON object with "
        + f"verdict ({verdict} or reject), confidence (0 to 1), "
        + ("alignment (independent match score from 0 to 1), " if rescore else "")
        + (
            "aesthetics (independent naturalness and delivery score from 0 to 1), "
            "role_and_words_match (boolean, true only for the exact script and requested voice), "
            if delivery
            else ""
        )
        + "and evidence (what you hear). Target data: "
        + json.dumps(target, ensure_ascii=False)
    )
    try:
        check = ask_audio(
            services,
            Path(node["wav"]),
            question,
            lambda data: _check_verdict(
                data, verdict, rescore=rescore, delivery=delivery
            ),
            node["reviews"],
        )
    except Exception as exc:
        node[key] = {"error": str(exc)}
        return False
    node[key] = check
    return (
        check["verdict"] == verdict
        and check["confidence"] >= 0.8
        and (not rescore or check["alignment"] >= MIN_SCORE)
        and (not delivery or check["aesthetics"] >= MIN_SCORE)
    )


def _delivery_candidate(event, report, args):
    """Individually clean readings can disagree on emphasis and intonation."""
    if event.audio_type != "speech" or len(report.get("parts", [])) != 1:
        return False
    issues = set(report["issues"])
    scores = report["scores"]
    return (
        "reviewer_retry" in issues
        and issues <= {"reviewer_retry", "alignment", "aesthetics"}
        and scores["quality"] >= 0.8
        and scores["alignment"] >= 0.5
        and scores["aesthetics"] >= 0.6
        and exact_script(
            event.text or args.get("text", ""), report.get("transcript", "")
        )
    )


def _can_verify(event, report, args):
    if len(report.get("parts", [])) != 1:
        return False
    issues = set(report["issues"])
    scores = report["scores"]
    if event.audio_type == "speech":
        # One score step below the threshold may reflect delivery. Require
        # another alignment score before using a verbatim line in this case.
        return (
            issues in ({"reviewer_retry"}, {"reviewer_retry", "alignment"})
            and min(scores["quality"], scores["aesthetics"]) >= MIN_SCORE
            and scores["alignment"] >= 0.6
            and exact_script(
                event.text or args.get("text", ""), report.get("transcript", "")
            )
        )
    return (
        event.audio_type in ("music", "sound_effect")
        and issues == {"reviewer_retry"}
        and min(scores.values()) >= MIN_SCORE
    )


def search(
    event,
    services,
    folder,
    seed,
    depth,
    siblings,
    *,
    allow_fallback=True,
    retry_window=None,
    origin=None,
    expert=None,
):
    folder.mkdir(parents=True, exist_ok=True)
    nodes = [{"type": "initial", "parent": None, "event": asdict(event)}]
    best, usable, recheck = None, None, None
    readings = []
    texture_tried = False
    prefix_seconds = 7.8
    motion = None
    short_gap = _internal_gap(event, origin)
    continuity = _continuity(event, origin)
    revisions = {}
    short_direction = None
    effect_context = 1.0
    fade_out = requested_fade(event.description)
    for attempt in range(siblings):
        name = event.model_candidates[attempt % len(event.model_candidates)]
        args = dict(
            event.refined_inputs[name], duration=event.duration, seed=seed + attempt
        )
        compact = name == "CosyVoice2" and bool(short_direction)
        if compact:
            args["instruction"] = short_direction
        if name == "MMAudio":
            # Request enough context for the transient. Choose the actual slot before review.
            args["duration"] = max(effect_context, event.duration)
        if name in revisions:
            args["prompt"] = revisions[name]
        layer_trace = prompts = None
        slots = siblings - attempt
        if (
            origin is None
            and expert is not None
            and not (usable or recheck)
            and (
                (slots == 2 and attempt > 0 and ambience.can_split(event, nodes[-1]))
                or (
                    slots == 3
                    and retry_window is None
                    and (attempt == 0 or ambience.can_split(event, nodes[-1]))
                    and ambience.has_source_list(event)
                )
            )
        ):
            layer_trace = {"applied": False}
            try:
                cues = ambience.propose(expert, event, layer_trace, count=slots)
                if cues and not any(
                    _NEGATIVE_REVIEW.search(p) or _LOFI.search(p) for p in cues
                ):
                    prompts = cues
                    layer_trace["applied"] = True
            except Exception:
                layer_trace["error"] = "Ambience plan unavailable"
                LOG.warning(
                    "Using ordinary retries after layer planning failed for %s",
                    event.id,
                )
        expert_trace = None
        if attempt and not (prompts or usable or recheck):
            expert_trace = _expert_retry(
                event, name, args, nodes, expert, attempt == siblings - 1, origin
            )
        if event.audio_type in ("music", "sound_effect") and args.get("prompt"):
            args["prompt"] = (
                local_description(args["prompt"]) or event.object or event.description
            )
        parent, action, source = 0, "generate", None
        # There is too little context for a denoiser or bandwidth expansion
        # between two adjacent video fragments. Keep its clock sample-accurate.
        remaining = (
            []
            if short_gap or prompts
            else ["trim", "denoise", "normalize", *services.candidates("refine")]
        )
        video_offset = None
        if (
            name == "MMAudio"
            and not prompts
            and attempt == (0 if short_gap else 1)
            and retry_window is not None
            and args.get("prompt")
        ):
            # Reuse the original picture with the revised cue on one existing
            # sibling. Preserve the video clock, even when another hit is louder.
            prompt = args["prompt"]
            # The video duration covers the entire shot. Keep the requested
            # sequence duration in the conditioning text and crop by picture.
            if (
                origin is None
                and brief_sequence(event)
                and not re.search(r"\d[\s‐‑–-]*(?:s|secs?|seconds?)\b|秒", prompt, re.I)
            ):
                prompt = f"{prompt.rstrip(' .')}, lasting {event.duration:g} seconds."
            args, video_offset = retry_window.guided(event, prompt, args["seed"])
            if "trim" in remaining:
                remaining.remove("trim")
        if name == "MMAudio" and args.get("prompt"):
            _condition_effect(args)
        if prompts:
            action = "layers"
            args = dict(prompts=prompts, duration=event.duration, seed=seed + attempt)
        for level in range(depth):
            index = len(nodes)
            wav = folder / f"{index:02}_{name}.wav"
            node = {
                "type": "generation" if level == 0 else "refinement",
                "parent": parent,
                "model": name,
                "action": action,
                "args": args if level == 0 else {},
                "reviews": [],
            }
            nodes.append(node)
            if layer_trace is not None and level == 0:
                node["layer_plan"] = layer_trace
            if expert_trace is not None and level == 0:
                node["expert_revision"] = expert_trace
            if compact and level == 0:
                node["retry_prompt"] = {"source": "short_direction"}
            try:
                if action == "layers":
                    ambience.render(
                        services,
                        prompts,
                        args["seed"],
                        wav,
                        event.duration,
                        fade_out,
                        layer_trace,
                    )
                elif level == 0:
                    services.render(name, args, wav)
                elif action == "motion":
                    node["args"] = {
                        "input": str(source.resolve()),
                        **shape_motion(source, wav, motion, apex=pass_anchor(event)),
                    }
                elif action == "sustain":
                    node["args"] = {
                        "input": str(source.resolve()),
                        **media.sustain_texture(
                            source,
                            wav,
                            fade_out=fade_out,
                            prefix_seconds=prefix_seconds,
                        ),
                    }
                elif action in ("AudioSR", "AudioSep"):
                    node["args"] = {
                        "input": str(source.resolve()),
                        "prompt": local_description(event.description),
                        "seed": seed + attempt,
                    }
                    services.render(action, node["args"], wav)
                else:
                    node["args"] = {"input": str(source.resolve())}
                    media.process(source, action, wav)
                fit = media.fit_take(
                    wav,
                    folder / f"{index:02}_fitted.wav",
                    event,
                    video_offset=video_offset if level == 0 else None,
                    prefer_attack=(
                        level == 0
                        and name == "MMAudio"
                        and origin is None
                        and not brief_sequence(event)
                        and not ordered_actions(event)
                    ),
                )
                node.update(wav=fit["wav"], fit=fit)
                report = evaluate(
                    services,
                    event,
                    fit["wav"],
                    remaining,
                    inputs=event.refined_inputs[name] if compact else args,
                    trace=node["reviews"],
                    folder=folder,
                    continuity=continuity,
                    texture_repair=action in ("sustain", "layers"),
                    layer_plan=layer_trace if action == "layers" else None,
                )
                node["evaluation"] = report
                timing = check_timing(event, origin, node)
                if name == "MMAudio" and set(report["issues"]) & {
                    "late_onset",
                    "weak_foreground",
                    "near_silence",
                }:
                    # On the next sibling allow a wider choice of attacks and decays.
                    # fit_take still crops to the planned slot before Omni hears it.
                    effect_context = 2.0
                scores = report["scores"]
                take = dict(
                    node=index,
                    wav=fit["wav"],
                    scores=scores,
                    accepted=not report["issues"],
                    issues=report["issues"],
                )
                node["accepted"] = take["accepted"]
                if take["accepted"]:
                    if action == "motion":
                        take["motion"] = motion
                    return {**take, "nodes": nodes}
                if best is None or sum(scores.values()) > sum(best["scores"].values()):
                    best = take
                # A speculative background edit needs a clean full-length pass.
                # Keep its parent's retry cue if the edit fails.
                if action in ("sustain", "motion", "layers"):
                    break
                if (
                    not short_gap
                    and _eligible(take)
                    and (
                        usable is None
                        or sum(scores.values()) > sum(usable["scores"].values())
                    )
                ):
                    usable = take
                verify = _can_verify(event, report, args)
                delivery = level == 0 and _delivery_candidate(event, report, args)
                if name == "CosyVoice2" and (verify or delivery):
                    short_direction = _short_direction(
                        event.refined_inputs[name].get("instruction", "")
                    )
                if delivery:
                    readings.append(take)
                if verify:
                    if allow_fallback and (
                        recheck is None
                        or sum(scores.values()) > sum(recheck["scores"].values())
                    ):
                        recheck = take
                if event.audio_type != "speech" and attempt + 1 < siblings:
                    revision, reason = _retry_prompt(report)
                    if revision:
                        revision, reason = _validate_revision(event, name, revision)
                    if "unconfirmed_music" in report["issues"]:
                        revision, reason = None, "unconfirmed_music"
                    if revision:
                        revisions[name] = revision
                    else:
                        revisions.pop(name, None)
                    if reason:
                        # Each sibling starts with its tool's original stage 2 inputs.
                        node["retry_prompt"] = {"source": "original", "reason": reason}
                action = _repair(report, remaining)
                if not action and not motion and level + 1 < depth:
                    if timing == "missing_pass_decay":
                        motion = "pass"
                    elif timing == "flat_motion":
                        motion = node["timing_check"]["direction"]
                    else:
                        motion = motion_direction(event, node, origin)
                    if motion:
                        action = "motion"
                        remaining = []
                if (
                    not action
                    and not texture_tried
                    and origin is None
                    and level + 1 < depth
                ):
                    prefix = ambience.steady_prefix(event, node)
                    if (
                        prefix
                        or timing == "texture_level_jump"
                        or _texture_candidate(event, node)
                    ):
                        prefix_seconds = prefix or 7.8
                        texture_tried = True
                        action = "sustain"
                        remaining = []
                if not action:
                    break
                if action not in ("sustain", "motion"):
                    remaining.remove(action)
                parent, source = index, Path(fit["wav"])
            except Exception as exc:
                node["error"] = str(exc)
                LOG.warning("Failed %s / %s: %s", event.id, name, exc)
                break
            finally:
                # A failed score request must not erase a valid blind transcription.
                if name == "CosyVoice2" and (
                    any(r.get("script_issue") for r in node["reviews"])
                    or {"spoken_instruction", "script_mismatch"}.intersection(
                        node.get("evaluation", {}).get("issues", [])
                    )
                ):
                    short_direction = _short_direction(
                        event.refined_inputs[name].get("instruction", "")
                    )
                write(folder / "tree.json", nodes)
        if prompts:
            # The layers consume the remaining generation slots together.
            break
    if best is None:
        best = dict(
            node=None,
            wav=None,
            scores=None,
            accepted=False,
            issues=["no_evaluated_take"],
        )
    # Never revive an isolated low rating. Require two separate synthesis
    # attempts with exact blind transcripts, then ask Omni about the best one.
    if allow_fallback and not (usable or recheck) and len(readings) >= 2:
        recheck = max(readings, key=lambda t: sum(t["scores"].values()))
    if recheck and (
        not usable or sum(recheck["scores"].values()) > sum(usable["scores"].values())
    ):
        candidate = nodes[recheck["node"]]
        if _review_candidate(event, candidate, services, continuity):
            reason = (
                "verified_delivery" if event.audio_type == "speech" else "verified_stem"
            )
            usable = dict(recheck, fallback_reason=reason)
        write(folder / "tree.json", nodes)
    # Keep rejected audio visible in the trace even if there is no usable fallback.
    fallback = bool(allow_fallback and usable)
    return {**(usable if fallback else best), "fallback": fallback, "nodes": nodes}
