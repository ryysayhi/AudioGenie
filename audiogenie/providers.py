"""Planner settings for OpenAI-compatible Chat Completions endpoints."""

import os
from urllib.parse import urlsplit

PROVIDERS = ("auto", "qwen", "openai", "gemini", "dashscope")
LOCAL_URL = "http://127.0.0.1:8002/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def resolve_planner(provider=None, base_url=None, model=None):
    """Keep each hosted credential paired with its own endpoint and model."""
    provider = provider or os.getenv("LLM_PROVIDER", "auto")
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {', '.join(PROVIDERS)}")
    hosted = provider in ("gemini", "dashscope")
    prefix = provider.upper() if hosted else "LLM"
    default = {"gemini": GEMINI_URL, "dashscope": ""}.get(provider, LOCAL_URL)
    url = (base_url or os.getenv(prefix + "_BASE_URL", default)).strip().rstrip("/")
    if not url:
        raise ValueError(f"Set --base-url or {prefix}_BASE_URL")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Use an HTTP(S) API base URL without credentials or query")
    if provider == "gemini" and url != GEMINI_URL:
        raise ValueError(f"Use {GEMINI_URL} with the Gemini preset")
    if provider == "dashscope" and not (
        parsed.scheme == "https"
        and (
            parsed.hostname.endswith(".maas.aliyuncs.com")
            or parsed.hostname
            in (
                "dashscope.aliyuncs.com",
                "dashscope-intl.aliyuncs.com",
                "dashscope-us.aliyuncs.com",
            )
        )
        and parsed.path == "/compatible-mode/v1"
    ):
        raise ValueError(
            "Use the HTTPS DashScope workspace URL ending in /compatible-mode/v1"
        )
    model = model or os.getenv(prefix + "_MODEL")
    token = os.getenv(prefix + "_API_KEY", "").strip()
    if hosted:
        if not model:
            raise ValueError(f"Set --model or {prefix}_MODEL")
        if not token:
            raise ValueError(f"Set {prefix}_API_KEY")
        if provider == "gemini":
            model = model.removeprefix("models/")
    return provider, url, model, token


def request_options(provider, model, json_mode):
    """Handle incompatible thinking controls in vLLM and DashScope."""
    options = {}
    if provider == "dashscope":
        options["enable_thinking"] = False
    elif provider == "qwen" or (provider == "auto" and "qwen3" in model.lower()):
        options["chat_template_kwargs"] = {"enable_thinking": False}
    if json_mode == "on" or (json_mode == "auto" and (options or provider == "gemini")):
        options["response_format"] = {"type": "json_object"}
    return options
