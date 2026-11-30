# MarketMind Groq Integration

> **Status:** This documents the implemented optional Groq path after the current Application Intelligence and Analytical Quality Improvement hardening. No live Groq call has been made in this project. The default assistant mode is deterministic fallback; live calls require explicit opt-in, an explicitly approved model, and usable configuration.

Groq is used only for structured JSON language understanding and grounded explanation. The platform remains fully functional without it.

## 1. Approved boundaries

Groq must **not** be used for:

- Autonomous agents or agent frameworks.
- Tool calling or function calling.
- Dynamic Python generation or arbitrary code execution.
- Dataset execution.
- Application feasibility decisions or compatibility scores.
- Metric generation.
- Target, feature, datetime, label, or window selection.
- Ungrounded claims of any kind.

Groq may only explain computed artifacts and deterministic findings that already exist in local outputs.

## 2. Environment configuration

`src/genai/client.py::load_groq_config()` reads:

```text
GROQ_ENABLED
GROQ_API_KEY
GROQ_MODEL
GROQ_TIMEOUT_SECONDS
```

Behavior:

- `GROQ_ENABLED` is true only for `1`, `true`, or `yes` (case-insensitive).
- Timeout defaults to `30` seconds and falls back to `30.0` for invalid or non-positive values.
- Secrets are loaded from `.env` via `python-dotenv`; configuration validation does not print secret values.
- `GroqConfig.is_usable(approved_model=None)` requires `validate` not false, `enabled=True`, an API key, a configured model, and — when an approved model is supplied — an exact match with `GROQ_MODEL`.
- `GroqClient` now requires a nonblank `approved_model`; enabled flags and environment configuration alone are not enough for a live call.
- If configuration is missing, disabled, blank/unapproved, or mismatched, `GroqClient.complete_json()` raises `GroqUnavailableError` and `GenAIService.ask()` returns fallback.

## 3. Context sanitization

`src/genai/prompts.py::sanitize_context()` is applied before every live prompt. It:

- drops keys named `data`, `raw_rows`, `records`, `row_examples`, `rows_sample`, and `sample_rows` (case-insensitive);
- truncates strings to 2000 characters;
- keeps only the first 25 items of a sequence;
- keeps JSON-safe `None`, booleans, integers, finite floats, strings, mappings, and sequences;
- drops unsupported object types.

`load_artifact_context()` loads only JSON artifact files through `src/core/artifacts.py::load_json()`.

`manager.context()` supplies dataset shape, schema columns, role suggestions, quality, applied cleaning, confirmed roles, EDA summaries/findings/outlier counts/trends, and artifact keys. It does not include raw dataset rows.

## 4. Pydantic schemas

Implemented in `src/genai/schemas.py`:

| Schema | Fields | Notes |
|---|---|---|
| `IntentName` | `profile`, `quality`, `recommend_applications`, `explain_finding`, `execute_request`, `general` | Enum used by intent and assistant responses. |
| `IntentResponse` | `intent`, `confidence` (0–1), `rationale` | `extra="forbid"`. |
| `RecommendationItem` | `application_id`, `reason`, `confidence` (0–1) | Used inside recommendation and assistant responses. |
| `RecommendationResponse` | `recommendations: list[RecommendationItem]` | `extra="forbid"`. |
| `ExplanationResponse` | `finding_id: str | None`, `explanation`, `caution` | `extra="forbid"`. |
| `AssistantResponse` | `answer`, `intent`, `recommendations`, `sources`, `mode` (`live`/`fallback`), `warnings` | Final response returned to the dashboard. |

Note: the actual enum member is `explain_finding`. No `intent.finding_id` field exists — finding selection is supplied separately to `GenAIService.ask()`.

`parse_model_json()` in `validation.py` parses JSON text and validates it against one of these schemas. Invalid JSON or schema violations raise `ValueError`, which triggers fallback.

## 5. Prompt construction

- `build_system_prompt()` states: no agents, no tools, no function calling, no raw rows, no invented metrics/columns/findings/values, use only supplied computed artifacts, return only the requested JSON schema.
- `build_user_prompt(question, context)` serializes `sanitize_context(context)` with `allow_nan=False` and compact separators.
- `build_interpretation_prompt(metrics, task_name=...)` includes only the supplied task metrics and explicitly says absent metrics must be reported as unavailable.

Prompts do not include credentials, raw rows, or tool instructions.

## 6. GroqClient approval behavior

`GroqClient.complete_json(schema, system_prompt, user_prompt, *, allow_live=False)`:

1. Raises `GroqUnavailableError` immediately unless `allow_live=True`.
2. Rejects a missing or blank `approved_model`, then rejects one that differs from the configured model.
3. Rejects invalid configuration via the `validate` flag.
4. Rejects unusable configuration via `is_usable()`.
5. Rejects calls when the Groq SDK is not installed.
6. Calls `groq.Groq(api_key=..., timeout=...)` and `chat.completions.create(..., response_format={"type": "json_object"})`.
7. Parses the response with `json.loads()` and requires a dictionary.

No retry, agent loop, tool call, function call, or dataset execution path exists.

## 7. GenAIService flow

`GenAIService.ask(question, context, *, compatibility_results=None, finding=None, allow_live=False)`:

1. Builds deterministic fallback first from keyword intent, supplied compatibility results, and an optional finding.
2. Returns fallback immediately when `allow_live=False`.
3. When live mode is allowed, sanitizes context and requests an `IntentResponse`.
4. Validates intent with `parse_model_json()` and `validate_grounding()`.
5. For `recommend_applications`, requests a `RecommendationResponse` using sanitized compatibility results.
6. For `explain_finding`, requires a supplied finding and requests an `ExplanationResponse`.
7. Other intents return the model's grounded rationale without further calls.
8. Any exception, invalid response, or failed grounding returns fallback with a rejection warning.

Live responses are marked `mode="live"`; fallback responses are marked `mode="fallback"` with `deterministic_fallback` in `sources`.

## 8. Grounding validation

`validate_grounding()` checks response strings for:

- column-like tokens that are not in schema/confirmed-role context;
- numbers that do not appear in the supplied context (with tolerant numeric formatting via `math.isclose`).

It also validates that `RecommendationResponse` application ids come from the supplied compatibility context, that each application is `ready` or `limited`, and that every confidence exactly matches the Python-produced compatibility score. `ExplanationResponse.finding_id`, when present, must come from the supplied finding context. Live recommendation output is rebuilt with deterministic scores and reasons before it reaches the dashboard; LLM-supplied feasibility or confidence values are rejected.

Allowed words include generic vocabulary and intent values to avoid rejecting ordinary explanations. This is a **conservative heuristic**: it can reject valid prose and cannot prove that every textual claim is true. Rejected live output is replaced by deterministic fallback; it is never written back as a new metric.

## 9. Deterministic fallback

Implemented in `src/genai/fallback.py`:

- `deterministic_intent()` uses keyword rules for execute, recommendation, explanation, quality, profile, and general intents.
- `deterministic_recommendations()` ranks only `ready`/`limited` compatibility results using their Python-produced scores; it never recalculates feasibility. Reasons include computed status, score, reasons, and warnings from the supplied results.
- `deterministic_explanation()` restates the supplied finding's statement and sorted evidence values with a caution that explanations are not causal unless evidence proves it.

Fallback is mandatory when Groq is disabled, unconfigured, unapproved, unavailable, schema-invalid, or ungrounded.

## 10. Dashboard behavior and live-call gate

The assistant tab has:

- `Allow a live Groq call for the next question` (default unchecked);
- `Approved Groq model` text input;
- optional finding selection from computed EDA findings.

Default mode is fallback. The dashboard warns if live mode is checked without an approved model name and constructs no live client unless the input is nonblank. `GroqClient` also rejects missing, blank, or mismatched approved models, so a live call cannot fall back silently to `GROQ_MODEL` when approval is absent.

Before a real live call, the owner must configure the key/model securely and explicitly authorize the selected model and cost expectations. No such approval or live call has occurred.

## 11. Tests

Tests use mocked clients or fallback only:

- `tests/test_genai_client.py`
- `tests/test_genai_schemas.py`
- `tests/test_genai_fallback.py`
- `tests/test_genai_validation.py`
- `tests/test_genai_service.py`

They cover disabled mode, missing or mismatched approved models, invalid JSON, schema violations, ungrounded numbers/columns, unknown recommendation and finding ids, raw-row exclusion, fallback reasons/warnings, and mocked live recommendations/explanations. No test makes a live Groq call or incurs a charge.
