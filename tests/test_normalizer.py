import pytest
from semanticache.normalizer import normalize_request, compute_hash, extract_query_text


def test_identical_requests_same_hash():
    msgs = [{"role": "user", "content": "What is RAG?"}]
    h1 = compute_hash(normalize_request(msgs, "gpt-4o"))
    h2 = compute_hash(normalize_request(msgs, "gpt-4o"))
    assert h1 == h2


def test_whitespace_normalization():
    msgs1 = [{"role": "user", "content": "What   is  RAG?"}]
    msgs2 = [{"role": "user", "content": "What is RAG?"}]
    h1 = compute_hash(normalize_request(msgs1, "gpt-4o"))
    h2 = compute_hash(normalize_request(msgs2, "gpt-4o"))
    assert h1 == h2


def test_different_models_different_hash():
    msgs = [{"role": "user", "content": "Hello"}]
    h1 = compute_hash(normalize_request(msgs, "gpt-4o"))
    h2 = compute_hash(normalize_request(msgs, "gpt-4o-mini"))
    assert h1 != h2


def test_extract_query_text_user_message():
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is caching?"},
    ]
    assert extract_query_text(msgs) == "What is caching?"


def test_extract_query_text_last_user_message():
    msgs = [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "Answer"},
        {"role": "user", "content": "Follow-up question"},
    ]
    assert extract_query_text(msgs) == "Follow-up question"
