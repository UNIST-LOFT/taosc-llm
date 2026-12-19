"""Consumer-visible explicit-loading and child isolation guarantees."""

import json
from dataclasses import FrozenInstanceError

import pytest
from taosc_llm.provider import (
    ProviderConfig,
    ProviderConfigError,
    load_provider,
)
from binradar.native_exec import native_environment

SECRET = "offline-test-secret-never-real"
MODEL = "Lab/Model-X:1214"


def provider_file(tmp_path, extra="", *, model=MODEL):
    path = tmp_path / "explicit-provider.conf"
    path.write_text(f'OPENAI_API_KEY="{SECRET}"\n'
                    "OPENAI_BASE_URL=https://ollama.com/v1\n"
                    f"OPENAI_MODEL={model}\n" + extra)
    return path


def test_explicit_loading_ignores_ambient_and_redacts(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-secret")
    monkeypatch.setenv("OPENAI_MODEL", "ambient-model")
    monkeypatch.setenv("TAOSC_LLM_REASONING_EFFORT", "high")
    config = load_provider(provider_file(tmp_path))
    assert config.api_key == SECRET
    assert config.reasoning_effort is None
    assert config.model == MODEL
    assert SECRET not in repr(config)
    assert SECRET not in json.dumps(config.public_dict())
    with pytest.raises(FrozenInstanceError):
        setattr(config, "model", "changed")


def test_host_evaluation_budget_is_selected_file_only(tmp_path, monkeypatch):
    monkeypatch.setenv("TAOSC_LLM_HOST_EVALUATION_TIMEOUT_SECONDS", "1")
    path = provider_file(tmp_path, "TAOSC_LLM_TIMEOUT_SECONDS=31\n"
                                  "TAOSC_LLM_HOST_EVALUATION_TIMEOUT_SECONDS=90\n")
    config = load_provider(path)
    assert config.timeout_seconds == 31 and config.host_evaluation_timeout_seconds == 90
    assert config.public_dict()["host_evaluation_timeout_seconds"] == 90
    assert load_provider(provider_file(tmp_path)).host_evaluation_timeout_seconds > 3600


@pytest.mark.parametrize("value", ["", "HIGH", "off", "none", "secret-value"])
def test_invalid_reasoning_effort_is_rejected_without_echo(tmp_path, value):
    path = provider_file(tmp_path, f"TAOSC_LLM_REASONING_EFFORT={value}\n")
    with pytest.raises(ProviderConfigError, match="^invalid reasoning_effort$"):
        load_provider(path)


def test_nonsecret_override_precedence(tmp_path):
    path = provider_file(tmp_path, "TAOSC_LLM_PROFILE=openai-compatible\n"
                         "TAOSC_LLM_TIMEOUT_SECONDS=75\nTAOSC_LLM_MAX_TURNS=7\n")
    config = load_provider(path, base_url="https://provider.example/api/v1",
                           model="explicit-opaque-model:revision")
    assert (config.timeout_seconds, config.max_turns) == (75, 7)
    assert config.base_url == "https://provider.example/api/v1"
    assert config.model == "explicit-opaque-model:revision"
    original = load_provider(path)
    assert original.base_url == "https://ollama.com/v1"
    assert original.model == MODEL


@pytest.mark.parametrize("extra", [
    "OPENAI_API_KEY=another-secret\n", "UNRECOGNIZED=secret-value\n",
    "export OPENAI_API_KEY=secret-value\n", "TAOSC_LLM_WORKERS=2\n",
    "TAOSC_LLM_MAX_IN_FLIGHT=3\n",
    "TAOSC_LLM_TIMEOUT_SECONDS=1.5\n",
    "TAOSC_LLM_REASONING_EFFORT=high\nTAOSC_LLM_REASONING_EFFORT=low\n",
])
def test_invalid_fields_do_not_echo_values(tmp_path, extra):
    with pytest.raises(ProviderConfigError) as error:
        load_provider(provider_file(tmp_path, extra))
    assert SECRET not in str(error.value)
    assert "secret-value" not in str(error.value)
    assert "another-secret" not in str(error.value)


@pytest.mark.parametrize("value", ["", "your-api-key", "<key>", "${OPENAI_API_KEY}",
                                    "$(touch /tmp/not-executed)", "`command`", "changeme"])
def test_placeholders_and_shell_substitutions_rejected(tmp_path, value):
    path = provider_file(tmp_path)
    path.write_text(path.read_text().replace(SECRET, value))
    with pytest.raises(ProviderConfigError) as error:
        load_provider(path)
    assert str(error.value) == "invalid api_key"


@pytest.mark.parametrize("overrides", [
    {"base_url": "https://openai.com/v1"},
    {"base_url": "https://ollama.com/v1/"},
    {"model": "${OPENAI_MODEL}"},
    {"base_url": True}, {"model": ""},
])
def test_unsupported_routing_and_invalid_overrides(tmp_path, overrides):
    with pytest.raises(ProviderConfigError):
        load_provider(provider_file(tmp_path), **overrides)


@pytest.mark.parametrize("name,value", [
    ("context_window", 0), ("max_tokens", 0), ("timeout_seconds", 0),
    ("max_turns", 0), ("max_tool_calls", 0),
    ("timeout_seconds", True), ("max_turns", 1.5), ("timeout_seconds", 2147484),
    ("host_evaluation_timeout_seconds", False), ("host_evaluation_timeout_seconds", 0),
    ("host_evaluation_timeout_seconds", 1.5), ("host_evaluation_timeout_seconds", 2147484),
    ("reasoning_effort", True), ("reasoning_effort", 1),
    ("reasoning_effort", []), ("reasoning_effort", "unknown"),
    ("compaction_threshold", 0), ("compaction_threshold", -1),
    ("compaction_threshold", True), ("compaction_threshold", 1.5),
    ("compaction_threshold", 400000), ("compaction_threshold", 400001),
])
def test_direct_api_rejects_invalid_operation_bounds(name, value):
    with pytest.raises(ProviderConfigError):
        ProviderConfig(api_key=SECRET, model=MODEL, **{name: value})


@pytest.mark.parametrize("threshold", [400000, 499999, 500000])
def test_compaction_threshold_respects_context_window(tmp_path, threshold):
    path = provider_file(tmp_path, "TAOSC_LLM_CONTEXT_WINDOW=500000\n"
                         f"TAOSC_LLM_COMPACTION_THRESHOLD={threshold}\n")
    if threshold >= 500000:
        with pytest.raises(ProviderConfigError, match="^invalid compaction_threshold$"):
            load_provider(path)
    else:
        config = load_provider(path)
        assert config.context_window == 500000 and config.compaction_threshold == threshold
        assert config.public_dict()["compaction_threshold"] == threshold


@pytest.mark.parametrize("output_tokens", [64000, 64001])
def test_output_budget_respects_explicit_context(tmp_path, output_tokens):
    path = provider_file(tmp_path, "TAOSC_LLM_CONTEXT_WINDOW=64000\n"
                         f"TAOSC_LLM_MAX_TOKENS={output_tokens}\n")
    if output_tokens > 64000:
        with pytest.raises(ProviderConfigError):
            load_provider(path)
    else:
        config = load_provider(path)
        assert config.max_tokens == config.context_window == 64000


@pytest.mark.parametrize("field", ["api_key", "model"])
def test_no_ambient_fallback_for_missing_fields(tmp_path, monkeypatch, field):
    key = f"OPENAI_{field.upper()}"
    monkeypatch.setenv(key, "ambient-value")
    path = provider_file(tmp_path)
    path.write_text("".join(line for line in path.read_text().splitlines(keepends=True)
                            if not line.startswith(key + "=")))
    with pytest.raises(ProviderConfigError, match=f"^missing {field}$"):
        load_provider(path)


@pytest.mark.parametrize("option", [
    "TAOSC_LLM_OPENROUTER_PROVIDER=",
    "TAOSC_LLM_OPENROUTER_PROVIDER=one,two",
    "TAOSC_LLM_OPENROUTER_PROVIDER=vendor//fp8",
    "TAOSC_LLM_OPENROUTER_PROVIDER=vendor # comment",
    "TAOSC_LLM_OPENROUTER_PROVIDER=one\nTAOSC_LLM_OPENROUTER_PROVIDER=two",
    "TAOSC_LLM_OPENROUTER_QUANTIZATIONS=fp16,",
    "TAOSC_LLM_OPENROUTER_QUANTIZATIONS=bf16, bf16",
    "TAOSC_LLM_OPENROUTER_QUANTIZATIONS=unsupported-precision",
])
def test_invalid_openrouter_filters_do_not_silently_relax_routing(tmp_path, option):
    path = provider_file(tmp_path, f"TAOSC_LLM_PROFILE=openai-compatible\n{option}\n")
    with pytest.raises(ProviderConfigError, match="^(invalid|duplicate) openrouter_(provider|quantizations)$"):
        load_provider(path, base_url="https://openrouter.ai/api/v1")


@pytest.mark.parametrize("endpoint", ["https://ollama.com/v1", "https://openrouter.ai.example/api/v1",
                                       "https://openrouter.ai/api/v1/other"])
def test_openrouter_filter_cannot_follow_endpoint_override(tmp_path, endpoint):
    path = provider_file(tmp_path, "TAOSC_LLM_PROFILE=openai-compatible\nTAOSC_LLM_OPENROUTER_PROVIDER=vendor\n")
    path.write_text(path.read_text().replace("https://ollama.com/v1", "https://openrouter.ai/api/v1"))
    assert load_provider(path, model="other/model").openrouter_provider == "vendor"
    with pytest.raises(ProviderConfigError, match="invalid base_url for OpenRouter routing"):
        load_provider(path, base_url=endpoint)


def test_native_environment_is_nonsecret_allowlist(monkeypatch):
    monkeypatch.setenv("PATH", "/explicit/bin")
    monkeypatch.setenv("LANG", "C.UTF-8")
    monkeypatch.setenv("E9TOOL", "/explicit/e9tool")
    monkeypatch.setenv("E9COMPILE", "/explicit/e9compile")
    for name in ("OPENAI_API_KEY", "OLLAMA_API_KEY", "AWS_SECRET_ACCESS_KEY",
                 "NODE_OPTIONS", "LD_PRELOAD", "HOME", "PYTHONPATH", "SDK_ROOT"):
        monkeypatch.setenv(name, SECRET)
    environment = native_environment()
    assert SECRET not in json.dumps(environment)
    assert not set(environment).intersection({"OPENAI_API_KEY", "OLLAMA_API_KEY",
        "AWS_SECRET_ACCESS_KEY", "NODE_OPTIONS", "LD_PRELOAD", "HOME", "PYTHONPATH", "SDK_ROOT"})


def test_explicit_generic_profile_admits_custom_model(tmp_path):
    path = provider_file(tmp_path, "TAOSC_LLM_PROFILE=openai-compatible\n", model="explicit-opaque-model:revision")
    path.write_text(path.read_text().replace("https://ollama.com/v1", "https://provider.example/api/v1"))
    loaded = load_provider(path)
    assert loaded.base_url == "https://provider.example/api/v1"
    assert loaded.model == "explicit-opaque-model:revision"


@pytest.mark.parametrize("extra", ["TAOSC_LLM_PROFILE=unknown-profile\n",
                                    "TAOSC_LLM_PROFILE=ollama-dev\nTAOSC_LLM_PROFILE=openai-compatible\n"])
def test_unknown_and_duplicate_profiles_fail_closed(tmp_path, extra):
    with pytest.raises(ProviderConfigError):
        load_provider(provider_file(tmp_path, extra))


def test_explicit_dev_profile_preserves_exact_route(tmp_path):
    path = provider_file(tmp_path, "TAOSC_LLM_PROFILE=ollama-dev\n")
    assert load_provider(path).model == MODEL
    with pytest.raises(ProviderConfigError):
        load_provider(path, base_url="https://provider.example/v1")


@pytest.mark.parametrize("endpoint", [
    "http://provider.example/v1", "https://user:password@provider.example/v1",
    "https://user@provider.example/v1", "https://provider.example/v1?token=secret",
    "https://provider.example/v1#secret", "https://provider.example/v1?",
    "https://provider.example/v1#", "https:///v1", "https://provider.example:bad/v1",
    "https://provider.example:0/v1", "https://provider.example:65536/v1",
    "https://ollama%2ecom/v1",
    "https://provider.example /v1", "https://provider.example\\\\other/v1",
])
def test_generic_profile_rejects_unsafe_urls(tmp_path, endpoint):
    path = provider_file(tmp_path, "TAOSC_LLM_PROFILE=openai-compatible\n")
    with pytest.raises(ProviderConfigError) as error:
        load_provider(path, base_url=endpoint)
    assert str(error.value) == "invalid base_url"


@pytest.mark.parametrize("profile", ["ollama-dev", "openai-compatible"])
def test_ollama_model_tags_are_literal(tmp_path, profile):
    path = provider_file(tmp_path, f"TAOSC_LLM_PROFILE={profile}\n", model="Other:cloud")
    assert load_provider(path).model == "Other:cloud"
    assert load_provider(path, model=MODEL).model == MODEL


@pytest.mark.parametrize("endpoint", [
    "https://OLLAMA.COM/v1", "https://ollama.com./v1", "https://ollama.com:443/v1",
    "https://ollama.com/different-path", "https://subdomain.ollama.com/v1",
])
def test_ollama_endpoint_stays_exact_for_generic_profile_and_direct_api(tmp_path, endpoint):
    path = provider_file(tmp_path, "TAOSC_LLM_PROFILE=openai-compatible\n")
    with pytest.raises(ProviderConfigError, match="^unsupported base_url$"):
        load_provider(path, base_url=endpoint)
    with pytest.raises(ProviderConfigError, match="^unsupported base_url$"):
        ProviderConfig(api_key=SECRET, model=MODEL, base_url=endpoint)
