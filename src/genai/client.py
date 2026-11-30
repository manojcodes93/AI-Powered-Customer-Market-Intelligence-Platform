"""Optional Groq client with explicit approval gates and no default live calls."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel

try:
    import groq
except ImportError:
    groq = None

_TRUE_VALUES = {"1", "true", "yes"}


class GroqUnavailableError(RuntimeError):
    """Raised when a live Groq request is not allowed or cannot be made."""


@dataclass
class GroqConfig:
    enabled: bool
    api_key: str | None = field(repr=False)
    model: str | None
    timeout_seconds: float

    def is_usable(self, approved_model: str | None = None) -> bool:
        """Return whether configuration permits a live request."""
        if getattr(self, "validate", True) is False:
            return False
        if not bool(self.enabled):
            return False
        if not self.api_key:
            return False
        if not self.model:
            return False
        if approved_model is not None and approved_model != self.model:
            return False
        return True


def load_groq_config(env_file: str | Path | None = None) -> GroqConfig:
    """Load Groq settings from the environment without printing secrets."""
    if env_file is None:
        load_dotenv(override=False)
    else:
        load_dotenv(dotenv_path=str(env_file), override=False)

    enabled = str(os.getenv("GROQ_ENABLED", "")).strip().lower() in _TRUE_VALUES
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")
    raw_timeout = os.getenv("GROQ_TIMEOUT_SECONDS", "30")

    try:
        timeout_seconds = float(raw_timeout)
    except (TypeError, ValueError):
        timeout_seconds = 30.0
    if timeout_seconds <= 0:
        timeout_seconds = 30.0

    return GroqConfig(
        enabled=enabled,
        api_key=api_key,
        model=model,
        timeout_seconds=timeout_seconds,
    )


class GroqClient:
    """Thin Groq wrapper that only performs JSON completions when allowed."""

    def __init__(
        self,
        config: GroqConfig | None = None,
        *,
        approved_model: str | None = None,
    ) -> None:
        self.config = config if config is not None else load_groq_config()
        self.approved_model = approved_model

    def complete_json(
        self,
        schema: type[BaseModel],
        system_prompt: str,
        user_prompt: str,
        *,
        allow_live: bool = False,
    ) -> dict[str, Any]:
        """Request one JSON object from Groq after all approval gates pass."""
        if not allow_live:
            raise GroqUnavailableError("Live Groq calls are disabled.")
        if self.approved_model is None or not str(self.approved_model).strip():
            raise GroqUnavailableError("An explicitly approved Groq model is required.")
        if self.approved_model is not None and self.approved_model != getattr(
            self.config, "model", None
        ):
            raise GroqUnavailableError("The approved model does not match configuration.")
        if getattr(self.config, "validate", True) is False:
            raise GroqUnavailableError("Invalid Groq configuration cannot be used.")
        if not hasattr(self.config, "is_usable") or not self.config.is_usable(
            self.approved_model
        ):
            raise GroqUnavailableError("Groq configuration is not usable.")
        if groq is None:
            raise GroqUnavailableError("The Groq SDK is not available.")

        model = self.approved_model or self.config.model
        try:
            provider = groq.Groq(
                api_key=self.config.api_key,
                timeout=self.config.timeout_seconds,
            )
            completion = provider.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
            content = completion.choices[0].message.content
            payload = json.loads(content)
        except Exception as exc:
            raise GroqUnavailableError("Groq JSON completion failed.") from exc

        if not isinstance(payload, dict):
            raise GroqUnavailableError("Groq response was not a JSON object.")
        return payload
