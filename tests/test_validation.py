"""Request validation, incl. the collection filter parameter."""

import pytest

from outline_search.service import (
    InvalidRequest,
    normalize_collection_ids,
    normalize_document_id,
    normalize_limit,
    normalize_query,
)
from outline_search.store import identifier_tokens

A = "5f8d2e1c-0b3a-4f6e-9d7c-1a2b3c4d5e6f"
B = "0b3a4f6e-9d7c-4a2b-8c4d-5e6f5f8d2e1c"


def test_collection_filter_none_or_empty_means_all():
    assert normalize_collection_ids(None) is None
    assert normalize_collection_ids([]) is None


def test_collection_filter_normalizes_and_dedupes():
    assert normalize_collection_ids([A.upper(), B, A]) == [A, B]


@pytest.mark.parametrize("bad", ["a-string", [1, "x"], ["not-a-uuid"], {"a": 1}, 5])
def test_collection_filter_rejects_garbage(bad):
    with pytest.raises(InvalidRequest):
        normalize_collection_ids(bad)


def test_exclude_filter_error_names_the_parameter():
    with pytest.raises(InvalidRequest, match="exclude_collection_ids"):
        normalize_collection_ids(["nope"], "exclude_collection_ids")


def test_collection_filter_caps_length():
    import uuid

    with pytest.raises(InvalidRequest, match="at most"):
        normalize_collection_ids([str(uuid.uuid4()) for _ in range(101)])


def test_limit():
    assert normalize_limit(None) == 5
    assert normalize_limit(50) == 50
    for bad in (0, 51, "5", True, 2.5):
        with pytest.raises(InvalidRequest):
            normalize_limit(bad)


def test_query_and_document_id():
    assert normalize_query("  hi ") == "hi"
    for bad in ("", "   ", None, 3, "x" * 2001):
        with pytest.raises(InvalidRequest):
            normalize_query(bad)
    assert normalize_document_id(A.upper()) == A
    for bad in ("", None, "abc"):
        with pytest.raises(InvalidRequest):
            normalize_document_id(bad)


def test_identifier_tokens():
    assert identifier_tokens("where is light.kitchen_ceiling_2 and SM-G991B?") == [
        "light.kitchen_ceiling_2",
        "SM-G991B",
    ]
    assert identifier_tokens("plain words only") == []


def test_min_similarity():
    from outline_search.service import normalize_min_similarity

    assert normalize_min_similarity(None) == 0.0
    assert normalize_min_similarity(0) == 0.0
    assert normalize_min_similarity(0.42) == 0.42
    assert normalize_min_similarity(1) == 1.0
    for bad in (-0.1, 1.5, "0.5", True, [0.5]):
        with pytest.raises(InvalidRequest):
            normalize_min_similarity(bad)


def test_stopwords_are_function_words_only():
    from outline_search.stopwords import STOPWORDS

    for word in ("zu", "um", "und", "the", "of", "de", "els", "amb"):
        assert word in STOPWORDS
    for word in ("hintergrund", "entfernen", "tool", "heizung", "light.kitchen", "temperatur"):
        assert word not in STOPWORDS
    assert all(w == w.lower() for w in STOPWORDS)
