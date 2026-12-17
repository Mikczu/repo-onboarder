"""Configuration and Lehmus AI model factory for Repo Onboarder."""

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from dotenv import dotenv_values

if TYPE_CHECKING:
    from google.adk.models.lite_llm import LiteLlm

_PLACEHOLDER_API_KEYS = frozenset({"your_api_key_here", "your_actual_lehmus_api_key"})
_PLACEHOLDER_MODEL_IDS = frozenset(
    {
        "your_model_id_here",
        "your_mapper_model_id_here",
        "your_analyzer_model_id_here",
        "your_writer_model_id_here",
        "your_checker_model_id_here",
    }
)

MODEL_ENV_VARS: tuple[str, ...] = (
    "LEHMUS_MODEL_MAPPER",
    "LEHMUS_MODEL_ANALYZER",
    "LEHMUS_MODEL_WRITER",
    "LEHMUS_MODEL_CHECKER",
)

_PROJECT_ENV = Path(__file__).resolve().parent / ".env"


def _is_placeholder(key: str, value: str) -> bool:
    """Return True if value is a template placeholder from .env.example."""
    if key == "LEHMUS_API_KEY":
        return value in _PLACEHOLDER_API_KEYS
    if key in MODEL_ENV_VARS:
        return value in _PLACEHOLDER_MODEL_IDS
    return False


def _load_env_files() -> None:
    """Populate missing environment variables from CWD .env first, then project .env.

    Placeholder template values (e.g. 'your_api_key_here' or 'your_*_model_id_here')
    in an earlier file do not block valid values from a fallback .env file.
    """
    cwd_env = Path.cwd() / ".env"
    candidate_files: list[Path] = []
    if cwd_env.is_file():
        candidate_files.append(cwd_env.resolve())
    if _PROJECT_ENV.is_file() and _PROJECT_ENV.resolve() not in candidate_files:
        candidate_files.append(_PROJECT_ENV.resolve())

    for env_file in candidate_files:
        parsed = dotenv_values(env_file)
        for key, val in parsed.items():
            if val is None:
                continue
            cleaned_val = val.strip()
            if not cleaned_val:
                continue
            if _is_placeholder(key, cleaned_val):
                os.environ.setdefault(key, cleaned_val)
                continue
            existing = os.environ.get(key)
            if existing is None or _is_placeholder(key, existing.strip()):
                os.environ[key] = cleaned_val


_load_env_files()

DEFAULT_LEHMUS_API_BASE = "https://api.lehmus-ai.oulu.fi/v1"

# Model identifiers loaded strictly from environment (.env), never hardcoded
MODEL_MAPPER: str | None = os.getenv("LEHMUS_MODEL_MAPPER")
MODEL_ANALYZER: str | None = os.getenv("LEHMUS_MODEL_ANALYZER")
MODEL_WRITER: str | None = os.getenv("LEHMUS_MODEL_WRITER")
MODEL_CHECKER: str | None = os.getenv("LEHMUS_MODEL_CHECKER")

_MARKDOWN_LINK_RE = re.compile(r"^\[.*\]\((https?://[^)]+)\)$")
_ENDPOINT_SUFFIX_RE = re.compile(r"/(?:responses|chat/completions|completions)/?$", re.IGNORECASE)


def resolve_model_id(env_var: str) -> str:
    """Resolve and validate a required model identifier from the environment.

    Args:
        env_var: Environment variable name (e.g. 'LEHMUS_MODEL_MAPPER').

    Returns:
        Validated model identifier string.

    Raises:
        ValueError: If env_var is missing, empty, or still set to a template placeholder.
    """
    raw = os.getenv(env_var)
    cleaned = raw.strip() if raw else ""
    if not cleaned or cleaned in _PLACEHOLDER_MODEL_IDS:
        raise ValueError(
            f"{env_var} is not set. Copy .env.example to .env and configure a valid "
            f"Lehmus AI model ID for {env_var}."
        )
    return cleaned


def _clean_api_base(raw_value: str | None) -> str:
    """Normalize and validate the API base URL, stripping Markdown links and endpoint suffixes.

    Raises:
        ValueError: If the resulting URL does not have an http/https scheme and host.
    """
    if not raw_value or not raw_value.strip():
        return DEFAULT_LEHMUS_API_BASE
    cleaned = raw_value.strip()
    match = _MARKDOWN_LINK_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Invalid LEHMUS_API_BASE '{raw_value}': expected a valid http(s):// URL."
        )
    cleaned = cleaned.rstrip("/")
    # Strip full endpoint suffixes (e.g. /v1/responses) pasted from dashboard examples
    cleaned = _ENDPOINT_SUFFIX_RE.sub("", cleaned)
    return cleaned.rstrip("/")


# Optional programmatic override attributes (None means defer solely to os.environ)
LEHMUS_API_KEY: str | None = None
LEHMUS_API_BASE: str | None = None


def validate_config(*, require_models: bool = False) -> tuple[str, str]:
    """Validate that required Lehmus AI credentials (and optionally model IDs) are configured.

    Args:
        require_models: If True, also verify all four LEHMUS_MODEL_* variables are set.

    Returns:
        A tuple of (api_key, api_base).

    Raises:
        ValueError: If LEHMUS_API_KEY, LEHMUS_API_BASE, or required model IDs are missing/invalid.
    """
    if "LEHMUS_API_KEY" in os.environ:
        api_key = os.environ.get("LEHMUS_API_KEY")
    else:
        api_key = LEHMUS_API_KEY

    if "LEHMUS_API_BASE" in os.environ:
        raw_base = os.environ.get("LEHMUS_API_BASE")
    else:
        raw_base = LEHMUS_API_BASE

    api_base = _clean_api_base(raw_base)

    if not api_key or not api_key.strip() or api_key.strip() in _PLACEHOLDER_API_KEYS:
        raise ValueError(
            "LEHMUS_API_KEY is not set. Copy .env.example to .env and set a valid "
            "LEHMUS_API_KEY before running Repo Onboarder."
        )

    if require_models:
        for env_var in MODEL_ENV_VARS:
            resolve_model_id(env_var)

    return api_key.strip(), api_base


def get_model(model_id: str | None) -> "LiteLlm":
    """Initialize a Google ADK LiteLlm wrapper pointing to Lehmus AI.

    Args:
        model_id: Exact model identifier hosted on the Lehmus AI endpoint.

    Returns:
        Configured LiteLlm model instance.

    Raises:
        ValueError: If credentials or model_id are missing or invalid.
    """
    from google.adk.models.lite_llm import LiteLlm

    api_key, api_base = validate_config()
    cleaned_model = (model_id or "").strip()
    if not cleaned_model or cleaned_model in _PLACEHOLDER_MODEL_IDS:
        raise ValueError(
            "Model ID must not be empty or a placeholder. Configure LEHMUS_MODEL_* in .env."
        )

    return LiteLlm(
        model=f"openai/{cleaned_model}",
        api_base=api_base,
        api_key=api_key,
        timeout=180,
        num_retries=2,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
