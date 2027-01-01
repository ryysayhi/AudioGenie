"""OpenAI-compatible planning and local, preloaded audio services."""

from __future__ import annotations

from http.client import HTTPException
from itertools import count
import json
import os
from pathlib import Path
import re
from threading import local
from urllib import request, error
from urllib.parse import urlsplit

from .media import validate_wav
from .model_library import DEFAULT_SERVICES, TOOLS
from .model_library import DEFAULT_TOOLS as DEFAULT_TOOLS, Tool as Tool
from .providers import request_options, resolve_planner


def _listener_pool():
    """Explicit pools only contain local, independently deployed Qwen3-Omni workers."""
    value = os.getenv("AG_LISTENER_URLS")
    if value is None:
        return []
    urls = []
    for item in value.split(","):
        url = item.strip().rstrip("/")
        parsed = urlsplit(url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in ("localhost", "127.0.0.1", "::1")
            or not parsed.port
            or parsed.username is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "AG_LISTENER_URLS must contain local HTTP host:port endpoints"
            )
        if url not in urls:
            urls.append(url)
    return urls


def endpoint(name):
    if name == "listener" and (urls := _listener_pool()):
        return urls[0]
    return os.getenv(
        f"AG_{name.upper()}_URL", f"http://127.0.0.1:{TOOLS[name].port}"
    ).rstrip("/")


class EmptyAudioReview(RuntimeError):
    """An Omni worker ran inference but returned no usable text."""

    def __init__(self, message, *, answer=None):
        super().__init__(message)
        self.answer = answer


# Only the second pass through ask_audio requests a constrained JSON opening.
# This remains an ordinary instruction for clients talking to older workers.
REVIEW_RETRY = (
    "\nListen again to the same audio. Give one complete JSON object with all "
    "requested fields, even for silence. Start with { and end with }. "
    "Do not add commentary or Markdown."
)


def review_content(answer):
    """Unwrap a single listening window without altering the archived response."""
    body = re.sub(r"^\s*Window starts at 0(?:\.0+)?s\.\s*", "", answer)
    # Do not remove role-like strings inside the observation or transcript.
    return re.sub(
        r"^assistant[ \t]*(?:[:：]|\r?\n|$)",
        "",
        body.strip(),
        count=1,
        flags=re.IGNORECASE,
    ).strip()


def http(url, payload=None, *, token="", timeout=600, binary=False):
    headers = {"Content-Type": "application/json"}
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    req = request.Request(url, data=data, headers=headers)
    if token:
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return resp.read() if binary else json.load(resp)
    except error.HTTPError as exc:
        body = exc.read(1024).decode(errors="replace")
        if url.endswith("/listen") and exc.code == 500:
            try:
                detail = json.loads(body)
            except ValueError:
                detail = None
            if detail == {"error": "Empty audio review"}:
                raise EmptyAudioReview(f"{url}: HTTP 500 Empty audio review") from exc
        raise RuntimeError(f"{url}: HTTP {exc.code} {body}") from exc
    except OSError as exc:
        raise RuntimeError(f"Cannot reach {url}: {exc}") from exc


def parse_object(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", text, flags=re.I)
    obj = json.loads(text)
    json.dumps(
        obj, allow_nan=False
    )  # JSONDecoder otherwise accepts NaN, Infinity and 1e999.
    if not isinstance(obj, dict):
        raise ValueError("Expected one JSON object")
    return obj


class PlannerLLM:
    def __init__(self, base_url=None, model=None, *, provider=None):
        self.provider, self.url, self.model, self.token = resolve_planner(
            provider, base_url, model
        )
        if not self.model:
            models = self.list_models()
            if len(models) != 1:
                raise ValueError(
                    "Select one of the deployed models with --model or LLM_MODEL"
                )
            self.model = models[0]
        self.json_mode = os.getenv("AG_JSON_MODE", "auto")
        self.temperature = float(os.getenv("AG_PLANNER_TEMPERATURE", "0.1"))
        if not 0 <= self.temperature <= 2:
            raise ValueError("AG_PLANNER_TEMPERATURE must be in [0, 2]")

    def _request(self, path, *args, **kwargs):
        try:
            return http(self.url + path, *args, token=self.token, **kwargs)
        except (RuntimeError, ValueError, HTTPException) as exc:
            # The upstream error body may echo the authorization header.
            code = re.search(r"HTTP [0-9]{3}", str(exc))
            reason = code.group() if code else "connection or response error"
            raise RuntimeError(
                f"{self.provider} planner {path} failed ({reason})"
            ) from None

    def list_models(self):
        models = [row["id"] for row in self._request("/models", timeout=15)["data"]]
        if self.provider == "gemini":
            return [name.removeprefix("models/") for name in models]
        return models

    def ask(
        self,
        role,
        data,
        media=(),
        *,
        attempts=None,
        correct_json=False,
        max_tokens=6144,
        validate=None,
    ):
        prompt = json.dumps(data, ensure_ascii=False)
        user = [*media, {"type": "text", "text": prompt}] if media else prompt
        payload = dict(
            model=self.model,
            temperature=self.temperature,
            max_tokens=max_tokens,
            messages=[
                {
                    "role": "system",
                    "content": role + " Return only a valid JSON object.",
                },
                {"role": "user", "content": user},
            ],
        )
        options = request_options(self.provider, self.model, self.json_mode)
        # Callers can spend one extra turn correcting malformed JSON. Never
        # reinterpret a broken response as a valid or empty event patch.
        limit = 3 if correct_json else 2
        system = payload["messages"][0]
        for attempt in range(limit):
            record = dict(
                system=system["content"],
                temperature=self.temperature,
                max_tokens=max_tokens,
                json_object="response_format" in options,
            )
            if attempts is not None:
                attempts.append(record)
            try:
                result = self._request("/chat/completions", {**payload, **options})
                choice = result["choices"][0]
                if choice.get("finish_reason"):
                    record["finish_reason"] = choice["finish_reason"]
                if result.get("usage"):
                    record["usage"] = result["usage"]
                answer = choice["message"]["content"] or ""
                if not isinstance(answer, str):
                    raise ValueError("Expected a JSON object in a text response")
                record["answer"] = answer
                if choice.get("finish_reason") == "length":
                    raise ValueError("Planner response reached its token limit")
                obj = parse_object(answer)
                if validate is not None:
                    validate(obj)
                return obj
            except RuntimeError as exc:
                # Keep credentials, URLs and HTTP error bodies out of the trace.
                code = re.search(r"HTTP [0-9]{3}", str(exc))
                record["error"] = code.group() if code else "Planner request failed"
                if (
                    not options
                    or attempt
                    or record["error"] not in ("HTTP 400", "HTTP 422")
                ):
                    raise
                options = {}
            except ValueError as exc:
                record["error"] = str(exc)
                if attempt + 1 == limit:
                    raise
                if not attempt:
                    system["content"] += " Use double quotes, no comments or markdown."
                else:
                    # If automatic structured output has failed twice, try the
                    # same model with prompt-only JSON. Keep its thinking controls.
                    if self.json_mode == "auto":
                        options.pop("response_format", None)
                    system["content"] += (
                        f" Previous JSON error: {exc}. Regenerate the complete "
                        "object from the original input. Check each key, colon, value, "
                        "comma and closing bracket. Keep all original task constraints."
                    )


MUSIC_MODES = ("auto", "MusicGen", "InspireMusic", "both")


def discover(music="auto", require=()):
    """Use one music model by default. Only opt in to dual-tool search explicitly."""
    if music not in MUSIC_MODES:
        raise ValueError(f"Unknown music mode: {music}")
    names = [name for name in DEFAULT_SERVICES if TOOLS[name].kind != "music"]
    if music in ("auto", "both"):
        names.append("MusicGen")
        if music == "both":
            names.append("InspireMusic")
    else:
        names.append(music)
    selected = Services(dict.fromkeys([*names, *require]))
    if music == "auto" and not selected.candidates("music"):
        selected.available.update(Services(["InspireMusic"]).available)
    return selected


_SERVICE_ERRORS = (RuntimeError, ValueError, OSError, HTTPException)


def _healthy(name, url, *, strict_omni=False):
    try:
        health = http(url + "/health", timeout=3)
    except _SERVICE_ERRORS:
        return None
    if (
        not isinstance(health, dict)
        or health.get("model") != name
        or health.get("ready") is not True
        or (strict_omni and health.get("model_type") != "qwen3_omni_moe")
    ):
        return None
    return health


def _identity(url, health):
    return {
        "url": url,
        **{
            k: health[k]
            for k in ("model_type", "model_name")
            if isinstance(health.get(k), str)
        },
    }


class Services:
    def __init__(self, names=None):
        self.available = {}
        self.worker_models = {}
        self.listener_urls = []
        self._initial_identity = {}
        self._last_review = local()
        self._pooled = False
        for name in DEFAULT_SERVICES if names is None else names:
            if name != "listener":
                url = endpoint(name)
                health = _healthy(name, url)
                if health:
                    self.available[name] = url
                    if isinstance(health.get("model_name"), str):
                        self.worker_models[name] = health["model_name"]
                continue
            urls = _listener_pool()
            self._pooled = bool(urls)
            for url in urls or [endpoint(name)]:
                health = _healthy(name, url, strict_omni=self._pooled)
                if not health:
                    continue
                if not self.listener_urls:
                    self.available[name] = url
                    self._initial_identity = _identity(url, health)
                    if "model_name" in self._initial_identity:
                        self.worker_models[name] = self._initial_identity["model_name"]
                self.listener_urls.append(url)
        # Spread initially concurrent demo clients across the ready replicas.
        self._sequence = count(os.getpid() if self._pooled else 0)

    @property
    def listener_info(self):
        """Identity of the replica that handled this thread's most recent request."""
        return getattr(self._last_review, "identity", self._initial_identity)

    def candidates(self, kind):
        return [name for name in self.available if TOOLS[name].kind == kind]

    def render(self, name, args, output: Path):
        if name not in self.available:
            raise RuntimeError(f"{name} unavailable. Start scripts/serve.sh {name}")
        raw = http(self.available[name] + "/generate", args, binary=True, timeout=1800)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(raw)
        return validate_wav(output)

    def listen(self, audio: Path | str, question):
        if not self.listener_urls:
            if self._pooled:
                raise RuntimeError("No healthy Qwen3-Omni service in AG_LISTENER_URLS")
            raise RuntimeError("Start scripts/serve.sh listener for audio evaluation")
        # A saved search node stores its WAV path as JSON text.
        data = {"audio": str(Path(audio).resolve()), "question": question}
        first = next(self._sequence) % len(self.listener_urls)
        errors = []
        empty = None
        for url in self.listener_urls[first:] + self.listener_urls[:first]:
            if self._pooled:
                # A previous worker may have reclaimed this port since discovery.
                health = _healthy("listener", url, strict_omni=True)
                if not health:
                    errors.append(f"{url} unavailable or wrong model")
                    continue
                self._last_review.identity = _identity(url, health)
            try:
                response = http(url + "/listen", data)
                answer = response.get("answer") if isinstance(response, dict) else None
                if not isinstance(answer, str):
                    raise ValueError("Invalid audio review")
                if not review_content(answer):
                    raise EmptyAudioReview("Empty audio review", answer=answer)
                return answer
            except _SERVICE_ERRORS as exc:
                if not self._pooled:
                    raise
                if isinstance(exc, EmptyAudioReview):
                    empty = exc
                    errors.append(f"{url} Empty audio review")
                else:
                    code = re.search(r"HTTP [0-9]{3}", str(exc))
                    errors.append(
                        f"{url} {code.group() if code else type(exc).__name__}"
                    )
        self._last_review.identity = {}
        message = "All Qwen3-Omni replicas failed: " + ", ".join(errors)
        if empty is not None:
            raise EmptyAudioReview(message, answer=empty.answer)
        raise RuntimeError(message)
