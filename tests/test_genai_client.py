from types import SimpleNamespace

import groq
import pytest

from src.genai import client as client_module
from src.genai.client import (
    GroqClient,
    GroqConfig,
    GroqUnavailableError,
    load_groq_config,
)
from src.genai.schemas import IntentResponse

RESPONSE_CONTENT = (
    '{"intent":"general","confidence":0.7,"rationale":"Request understood."}'
)


class FakeCompletions:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=RESPONSE_CONTENT)
                )
            ]
        )


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "GROQ_ENABLED",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "GROQ_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_load_groq_config_reads_env_flags_without_exposing_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    _clear_env(monkeypatch)
    env_file = tmp_path / "genai.env"
    env_file.write_text(
        "GROQ_ENABLED=true\n"
        "GROQ_API_KEY=secret-token-xyz\n"
        "GROQ_MODEL=approved-model\n"
        "GROQ_TIMEOUT_SECONDS=12.5\n",
        encoding="utf-8",
    )

    config = load_groq_config(env_file)

    assert config.enabled is True
    assert config.api_key == "secret-token-xyz"
    assert config.model == "approved-model"
    assert config.timeout_seconds == 12.5
    assert "secret-token-xyz" not in repr(config)


@pytest.mark.parametrize(
    ("raw_flag", "expected"),
    [
        ("1", True),
        ("TRUE", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("", False),
    ],
)
def test_load_groq_config_enabled_flag_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    raw_flag: str,
    expected: bool,
):
    _clear_env(monkeypatch)
    env_file = tmp_path / "genai.env"
    env_file.write_text(
        f"GROQ_ENABLED={raw_flag}\nGROQ_API_KEY=key\nGROQ_MODEL=model\n",
        encoding="utf-8",
    )

    config = load_groq_config(env_file)

    assert config.enabled is expected


def test_is_usable_requires_enabled_key_model_and_matching_approval():
    config = GroqConfig(
        enabled=True,
        api_key="key",
        model="approved-model",
        timeout_seconds=30,
    )
    assert config.is_usable() is True
    assert config.is_usable("approved-model") is True
    assert config.is_usable("other-model") is False

    disabled = GroqConfig(
        enabled=False,
        api_key="key",
        model="approved-model",
        timeout_seconds=30,
    )
    missing_key = GroqConfig(
        enabled=True,
        api_key="",
        model="approved-model",
        timeout_seconds=30,
    )
    missing_model = GroqConfig(
        enabled=True,
        api_key="key",
        model=None,
        timeout_seconds=30,
    )
    assert disabled.is_usable() is False
    assert missing_key.is_usable() is False
    assert missing_model.is_usable() is False

    config.validate = False
    assert config.is_usable() is False


def test_complete_json_without_allow_live_does_not_use_sdk(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[object] = []
    monkeypatch.setattr(
        groq,
        "Groq",
        lambda **kwargs: calls.append(kwargs),
    )
    config = GroqConfig(
        enabled=True,
        api_key="key",
        model="approved-model",
        timeout_seconds=30,
    )

    with pytest.raises(GroqUnavailableError):
        GroqClient(config).complete_json(
            IntentResponse,
            "system prompt",
            "user prompt",
        )

    assert calls == []


def test_complete_json_with_mocked_sdk_returns_parsed_json(
    monkeypatch: pytest.MonkeyPatch,
):
    completions = FakeCompletions()

    class FakeGroq:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.chat = SimpleNamespace(completions=completions)

    monkeypatch.setattr(groq, "Groq", FakeGroq)
    config = GroqConfig(
        enabled=True,
        api_key="secret-token-xyz",
        model="approved-model",
        timeout_seconds=45,
    )
    client = GroqClient(config, approved_model="approved-model")

    payload = client.complete_json(
        IntentResponse,
        "system prompt",
        "user prompt",
        allow_live=True,
    )

    assert payload == {
        "intent": "general",
        "confidence": 0.7,
        "rationale": "Request understood.",
    }
    assert len(completions.calls) == 1
    assert completions.calls[0]["model"] == "approved-model"
    assert completions.calls[0]["response_format"] == {"type": "json_object"}


def test_complete_json_rejects_unapproved_or_invalid_configuration(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[object] = []
    monkeypatch.setattr(
        groq,
        "Groq",
        lambda **kwargs: calls.append(kwargs),
    )
    config = GroqConfig(
        enabled=True,
        api_key="key",
        model="approved-model",
        timeout_seconds=30,
    )

    with pytest.raises(GroqUnavailableError):
        GroqClient(config, approved_model="another-model").complete_json(
            IntentResponse,
            "system prompt",
            "user prompt",
            allow_live=True,
        )

    config.validate = False
    with pytest.raises(GroqUnavailableError):
        GroqClient(config).complete_json(
            IntentResponse,
            "system prompt",
            "user prompt",
            allow_live=True,
        )

    assert calls == []


def test_complete_json_rejects_missing_sdk_without_live_call(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(client_module, "groq", None)
    config = GroqConfig(
        enabled=True,
        api_key="key",
        model="approved-model",
        timeout_seconds=30,
    )

    with pytest.raises(GroqUnavailableError):
        GroqClient(config).complete_json(
            IntentResponse,
            "system prompt",
            "user prompt",
            allow_live=True,
        )
