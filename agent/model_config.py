from __future__ import annotations

import os
import re

from langchain_google_genai import ChatGoogleGenerativeAI


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"
DEFAULT_GEMINI_RETRIES = 1
QUOTA_RETRY_DELAY_PATTERN = re.compile(r"Please retry in ([0-9.]+)s", re.IGNORECASE)
QUOTA_LIMIT_PATTERN = re.compile(r"limit:\s*([0-9]+)", re.IGNORECASE)
QUOTA_MODEL_PATTERN = re.compile(r"model:\s*([a-zA-Z0-9._-]+)", re.IGNORECASE)
NOT_FOUND_MODEL_PATTERN = re.compile(r"models/([a-zA-Z0-9._-]+)", re.IGNORECASE)


def get_gemini_api_key() -> str | None:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def get_gemini_model_name(model_env_var: str | None = None) -> str:
    if model_env_var:
        return os.getenv(model_env_var, os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def build_gemini_chat_model(
    model_env_var: str,
    temperature: float,
    max_tokens: int | None = None,
    retries: int = DEFAULT_GEMINI_RETRIES,
) -> ChatGoogleGenerativeAI:
    model_name = get_gemini_model_name(model_env_var)
    api_key = get_gemini_api_key()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY or GOOGLE_API_KEY is missing. Add it to your environment or .env file."
        )

    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
        google_api_key=api_key,
    )


def is_gemini_quota_error(error: Exception) -> bool:
    message = str(error).lower()
    markers = ("resourceexhausted", "quota exceeded", "rate limit", "429")
    return any(marker in message for marker in markers)


def parse_gemini_quota_error(error: Exception) -> dict[str, str | int | float | None]:
    message = str(error)

    retry_match = QUOTA_RETRY_DELAY_PATTERN.search(message)
    limit_match = QUOTA_LIMIT_PATTERN.search(message)
    model_match = QUOTA_MODEL_PATTERN.search(message)

    retry_after = float(retry_match.group(1)) if retry_match else None
    daily_limit = int(limit_match.group(1)) if limit_match else None
    model_name = model_match.group(1) if model_match else None

    return {
        "retry_after": retry_after,
        "daily_limit": daily_limit,
        "model_name": model_name,
    }


def is_gemini_model_not_found_error(error: Exception) -> bool:
    message = str(error).lower()
    return "404" in message and "not found" in message and "model" in message


def parse_gemini_model_not_found_error(error: Exception) -> dict[str, str | None]:
    message = str(error)
    model_match = NOT_FOUND_MODEL_PATTERN.search(message)
    model_name = model_match.group(1) if model_match else None

    return {
        "model_name": model_name,
    }
