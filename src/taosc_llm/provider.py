"""Explicit, data-only provider configuration and nonsecret child environments."""

import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


class ProviderConfigError(ValueError):
    """Invalid provider input; messages identify fields, never supplied values."""


_TIMEOUTS = ("timeout_seconds", "host_evaluation_timeout_seconds")
_BOUNDS = ("context_window", "max_tokens", *_TIMEOUTS, "max_turns", "max_tool_calls")


@dataclass(frozen=True)
class ProviderConfig:
    api_key: str = field(repr=False)
    base_url: str = "https://ollama.com/v1"
    model: str = field(kw_only=True)
    context_window: int = 400000
    compaction_threshold: int | None = None
    max_tokens: int = 100000
    timeout_seconds: int = 3600
    host_evaluation_timeout_seconds: int = field(default=10800, kw_only=True)
    max_turns: int = 128
    max_tool_calls: int = 256
    reasoning_effort: str | None = None
    openrouter_provider: str | None = None
    openrouter_quantizations: tuple[str, ...] | None = None

    def __post_init__(self):
        for name in ("api_key", "base_url", "model"):
            _validate_text(name, getattr(self, name))
        _validate_url(self.base_url)
        slug, levels = self.openrouter_provider, self.openrouter_quantizations
        if slug is not None or levels is not None:
            if self.base_url != "https://openrouter.ai/api/v1":
                raise ProviderConfigError("invalid base_url for OpenRouter routing")
        if slug is not None:
            _validate_text("openrouter_provider", slug)
            if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*){0,3}", slug):
                raise ProviderConfigError("invalid openrouter_provider")
        if levels is not None and (not isinstance(levels, tuple) or not levels
                                   or any(level not in _QUANTIZATIONS for level in levels)
                                   or len(set(levels)) != len(levels)):
            raise ProviderConfigError("invalid openrouter_quantizations")
        for name in _BOUNDS:
            value = getattr(self, name)
            # Node clamps overflowing millisecond timers to one millisecond.
            if type(value) is not int or value < 1 or (name in _TIMEOUTS and value > 2147483):
                raise ProviderConfigError(f"invalid {name}")
        if self.reasoning_effort is not None and self.reasoning_effort not in (
                "minimal", "low", "medium", "high", "xhigh", "max"):
            raise ProviderConfigError("invalid reasoning_effort")
        if self.max_tokens > self.context_window:
            raise ProviderConfigError("invalid max_tokens")
        if self.compaction_threshold is not None and (
                type(self.compaction_threshold) is not int
                or not 1 <= self.compaction_threshold < self.context_window):
            raise ProviderConfigError("invalid compaction_threshold")
        hostname = urlsplit(self.base_url).hostname
        assert hostname is not None
        hostname = hostname.rstrip(".").lower()
        if (hostname == "ollama.com" or hostname.endswith(".ollama.com")) and self.base_url != "https://ollama.com/v1":
            raise ProviderConfigError("unsupported base_url")

    def public_dict(self) -> dict:
        """Client bounds are not assertions about provider capabilities."""
        return {item.name: getattr(self, item.name) for item in fields(self)
                if item.name != "api_key"}


_QUANTIZATIONS = ("int4", "int8", "fp4", "mxfp4", "nvfp4", "fp6", "fp8", "mxfp8",
                  "fp16", "bf16", "fp32", "unknown")
_FIELDS = {
    "TAOSC_LLM_OPENROUTER_PROVIDER": "openrouter_provider",
    "TAOSC_LLM_OPENROUTER_QUANTIZATIONS": "openrouter_quantizations",
    "OPENAI_API_KEY": "api_key",
    "OPENAI_BASE_URL": "base_url",
    "OPENAI_MODEL": "model",
    "TAOSC_LLM_PROFILE": "profile",
    "TAOSC_LLM_REASONING_EFFORT": "reasoning_effort",
    "TAOSC_LLM_COMPACTION_THRESHOLD": "compaction_threshold",
    **{f"TAOSC_LLM_{name.upper()}": name for name in _BOUNDS},
}
_PLACEHOLDERS = {"changeme", "change-me", "replace-me", "replace_me", "your-api-key",
                 "your_api_key", "your-key", "your_key", "placeholder", "todo", "xxx",
                 "example", "...", "sk-...", "your_ollama_api_key", "your-ollama-api-key"}


def _validate_text(name: str, value: str) -> None:
    if (not isinstance(value, str) or len(value) > 4096 or not value.strip() or value != value.strip()
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
            or value.lower() in _PLACEHOLDERS
            or any(token in value for token in ("${", "$(", "`", "<", ">"))
            or value.lower().startswith(("replace_", "replace-", "your_", "your-"))):
        raise ProviderConfigError(f"invalid {name}")


def _validate_url(value: str) -> None:
    try:
        parsed = urlsplit(value)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or "@" in parsed.netloc or "%" in parsed.netloc
                or "?" in value or "#" in value or "\\" in value
                or any(char.isspace() for char in value)
                or parsed.port == 0):
            raise ValueError
    except ValueError:
        raise ProviderConfigError("invalid base_url") from None


def load_provider(path: Path, *, base_url=None, model=None) -> ProviderConfig:
    """Load only the selected file; CLI nonsecret overrides take precedence.

    TAOSC_LLM_PROFILE defaults to ollama-dev. Explicit openai-compatible admits
    another HTTPS endpoint; it never relaxes Ollama routing policy.
    Both profiles pass the selected model ID through unchanged.

    Syntax: blank lines, full-line comments, and KEY=value assignments. A pair
    of matching quotes is removed literally; interpolation/escapes/export and
    inline comments are not shell syntax and are not evaluated.
    """
    try:
        with Path(path).open(encoding="utf-8") as stream:
            text = stream.read(65537)
        if len(text) > 65536:
            raise ProviderConfigError("provider configuration exceeds size bound")
    except (OSError, UnicodeError):
        raise ProviderConfigError("cannot read provider configuration") from None
    values: dict[str, Any] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or key not in _FIELDS:
            raise ProviderConfigError("invalid provider configuration field")
        name = _FIELDS[key]
        if name in values:
            raise ProviderConfigError(f"duplicate {name}")
        value = value.strip()
        if value.startswith(("'", '"')):
            if len(value) < 2 or value[-1] != value[0]:
                raise ProviderConfigError(f"invalid {name}")
            value = value[1:-1]
        _validate_text(name, value)
        values[name] = value
    for name in ("api_key", "base_url", "model"):
        if name not in values:
            raise ProviderConfigError(f"missing {name}")
    for name, value in (("base_url", base_url), ("model", model)):
        if value is not None:
            values[name] = value
    for name in (*_BOUNDS, "compaction_threshold"):
        if name in values and isinstance(values[name], str):
            if not re.fullmatch(r"[0-9]+", values[name]):
                raise ProviderConfigError(f"invalid {name}")
            try:
                values[name] = int(values[name])
            except ValueError:
                raise ProviderConfigError(f"invalid {name}") from None
    if "openrouter_quantizations" in values:
        values["openrouter_quantizations"] = tuple(
            level.strip() for level in values["openrouter_quantizations"].split(","))
    profile = values.pop("profile", "ollama-dev")
    if profile not in ("ollama-dev", "openai-compatible"):
        raise ProviderConfigError("unsupported profile")
    config = ProviderConfig(**values)
    # The default profile never silently routes to a different provider.
    if profile == "ollama-dev" and config.base_url != "https://ollama.com/v1":
        raise ProviderConfigError("unsupported base_url")
    return config

