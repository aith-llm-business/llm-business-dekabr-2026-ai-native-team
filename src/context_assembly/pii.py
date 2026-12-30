from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-()]{8,16}\d)(?!\d)")
_PASSPORT_RE = re.compile(
    r"(?:паспорт|passport|doc(?:ument)?\s*(?:no|#|№)?)[\s:№#]*[A-ZА-Я0-9\- ]{6,16}",
    re.IGNORECASE,
)
_FULL_NAME_LABEL_RE = re.compile(
    r"(?i:гость|пассажир|клиент|guest|passenger|contact)[\s:]+[А-ЯЁA-Z][а-яёa-z]+\s+[А-ЯЁA-Z][а-яёa-z]+(?:\s+[А-ЯЁA-Z][а-яёa-z]+)?",
)


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Маскирует случайные персональные данные до передачи текста во внешний LLM API."""
    redacted_types: list[str] = []
    sanitized = text

    if _EMAIL_RE.search(sanitized):
        sanitized = _EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)
        redacted_types.append("email")

    if _PASSPORT_RE.search(sanitized):
        sanitized = _PASSPORT_RE.sub("[REDACTED_PASSPORT]", sanitized)
        redacted_types.append("passport")

    if _PHONE_RE.search(sanitized):
        sanitized = _PHONE_RE.sub("[REDACTED_PHONE]", sanitized)
        redacted_types.append("phone")

    if _FULL_NAME_LABEL_RE.search(sanitized):
        sanitized = _FULL_NAME_LABEL_RE.sub("[REDACTED_PERSON]", sanitized)
        redacted_types.append("person_name")

    return sanitized, redacted_types
