"""
Tests for Task 1 — text cleaning utility.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import re


def clean_narrative(text: str) -> str:
    """Minimal duplicate for unit testing without notebook deps."""
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'i am writing to (file|submit|make) a (formal )?complaint', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\bx{2,}\b', '', text)
    text = re.sub(r'[^a-z0-9\s.,;!?\'""-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def test_clean_narrative_lowercase():
    assert clean_narrative("HELLO WORLD") == "hello world"


def test_clean_narrative_removes_boilerplate():
    result = clean_narrative("I am writing to file a complaint about my credit card.")
    assert "i am writing to file a complaint" not in result


def test_clean_narrative_removes_xxxx():
    result = clean_narrative("Account number XXXX was charged.")
    assert "xxxx" not in result.lower()


def test_clean_narrative_non_string():
    assert clean_narrative(None) == ''
    assert clean_narrative(123) == ''


def test_clean_narrative_collapses_whitespace():
    result = clean_narrative("hello    world")
    assert "  " not in result
