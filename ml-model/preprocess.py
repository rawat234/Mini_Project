import re
from typing import Iterable

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


STOP_WORDS = set(ENGLISH_STOP_WORDS)


def stem_token(token: str) -> str:
    """Lightweight stemming to keep the project dependency-friendly."""
    suffix_rules = [
        ("ingly", ""),
        ("edly", ""),
        ("ing", ""),
        ("ed", ""),
        ("ly", ""),
        ("ies", "y"),
        ("sses", "ss"),
        ("ment", ""),
        ("s", ""),
    ]

    for suffix, replacement in suffix_rules:
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            return token[: -len(suffix)] + replacement

    return token


def preprocess_text(text: str) -> str:
    """Normalize text for both training and inference."""
    lowered = text.lower()
    alpha_only = re.sub(r"[^a-z\s]", " ", lowered)
    tokens = [token for token in alpha_only.split() if token and token not in STOP_WORDS]
    stemmed_tokens = [stem_token(token) for token in tokens]
    return " ".join(stemmed_tokens)


def preprocess_corpus(texts: Iterable[str]) -> list[str]:
    return [preprocess_text(text if isinstance(text, str) else "") for text in texts]
