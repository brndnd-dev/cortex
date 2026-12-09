"""Tests for Markdown/text chunking."""

from __future__ import annotations

from cortex.store.chunking import chunk_markdown, chunk_text, markdown_sections, pack, split_frontmatter


def test_frontmatter_is_parsed_and_removed() -> None:
    meta, body = split_frontmatter("---\ntitle: 'My note'\ntags: a\n---\n# Heading\ntext\n")
    assert meta == {"title": "My note", "tags": "a"}
    assert body.startswith("# Heading")
    assert split_frontmatter("no frontmatter") == ({}, "no frontmatter")


def test_sections_follow_heading_hierarchy_and_ignore_code_fences() -> None:
    text = "intro\n# A\none\n## B\ntwo\n```\n# not a heading\n```\n# C\nthree\n"
    sections = markdown_sections(text)
    assert [path for path, _ in sections] == [[], ["A"], ["A", "B"], ["C"]]
    assert "# not a heading" in sections[2][1]


def test_pack_respects_budget_and_overlap() -> None:
    paragraphs = ["one two three four", "five six seven eight", "nine ten"]
    chunks = pack(paragraphs, max_words=8, overlap_words=2)
    assert chunks[0] == "one two three four\n\nfive six seven eight"
    assert chunks[1].startswith("seven eight")  # 2-word overlap carried forward
    assert all(len(c.split()) <= 8 + 2 for c in chunks)


def test_long_paragraph_is_split() -> None:
    chunks = chunk_text(" ".join(f"w{i}" for i in range(25)), max_words=10, overlap_words=0)
    assert [c.word_count for c in chunks] == [10, 10, 5]
    assert [c.ordinal for c in chunks] == [0, 1, 2]


def test_chunk_markdown_records_heading_path() -> None:
    chunks = chunk_markdown("# Top\n\n## Sub\n\nBody text here.\n", max_words=50, overlap_words=0)
    assert len(chunks) == 1 and chunks[0].heading == "Top › Sub" and chunks[0].text == "Body text here."
