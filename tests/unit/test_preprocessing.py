"""Tests for the shared lexical tokenizer."""

from __future__ import annotations

import pytest

from cortex.data.schemas import Document
from cortex.retrieval.preprocessing import Tokenizer, document_text


def test_default_tokenizer_lowercases_and_removes_stopwords() -> None:
    tok = Tokenizer()
    assert tok("The BC1 RNA has a Neuronal function!") == ["bc1", "rna", "neuronal", "function"]


def test_tokenizer_options() -> None:
    tok = Tokenizer(lowercase=False, remove_stopwords=False)
    assert tok("The RNA") == ["The", "RNA"]


def test_tokenizer_from_config_and_describe() -> None:
    tok = Tokenizer.from_config({"token_pattern": r"[a-z]+", "lowercase": True, "remove_stopwords": False})
    assert tok("Covid-19 and RNA") == ["covid", "and", "rna"]
    assert tok.describe()["token_pattern"] == "[a-z]+"


def test_stemming_not_supported_yet() -> None:
    with pytest.raises(NotImplementedError):
        Tokenizer(stemming=True)


def test_document_text_joins_non_empty_fields() -> None:
    doc = Document("1", "Title", "Body", "s", "scope")
    assert document_text(doc) == "Title Body"
    assert document_text(Document("2", "", "Body", "s", "scope")) == "Body"
    assert document_text(doc, ("text",)) == "Body"
