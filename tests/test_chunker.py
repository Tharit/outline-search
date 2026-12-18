from outline_search.chunker import (
    Chunk,
    chunk_document,
    chunk_markdown,
    embedding_text,
    estimate_tokens,
)


def test_splits_on_headings_with_heading_path():
    md = (
        "Intro text.\n\n# Heating\nGeneral.\n\n"
        "## Living room\nAnna likes it cooler.\n\n# Light\nOn."
    )
    chunks = chunk_markdown(md, 500)
    assert [(c.heading_path, c.text) for c in chunks] == [
        ((), "Intro text."),
        (("Heating",), "General."),
        (("Heating", "Living room"), "Anna likes it cooler."),
        (("Light",), "On."),
    ]


def test_heading_levels_pop_correctly():
    md = "# A\n## B\n### C\nc\n## D\nd\n# E\ne"
    paths = [c.heading_path for c in chunk_markdown(md, 500)]
    assert paths == [("A", "B", "C"), ("A", "D"), ("E",)]


def test_headings_inside_code_fences_are_ignored():
    md = "# Real\n```bash\n# not a heading\necho hi\n```\nafter"
    chunks = chunk_markdown(md, 500)
    assert len(chunks) == 1
    assert chunks[0].heading_path == ("Real",)
    assert "# not a heading" in chunks[0].text


def test_empty_sections_are_dropped():
    md = "# A\n\n# B\ntext"
    assert [c.heading_path for c in chunk_markdown(md, 500)] == [("B",)]


def test_oversized_section_splits_on_paragraphs():
    paragraphs = [f"Paragraph {i} " + "word " * 40 for i in range(6)]
    md = "# Big\n" + "\n\n".join(paragraphs)
    chunks = chunk_markdown(md, 120)
    assert len(chunks) > 1
    assert all(c.heading_path == ("Big",) for c in chunks)
    # paragraphs are never cut in the middle when they fit on their own
    joined = "\n\n".join(c.text for c in chunks)
    for p in paragraphs:
        assert p.strip() in joined


def test_giant_paragraph_falls_back_to_lines_then_hard_split():
    line_md = "\n".join("line " * 30 for _ in range(10))
    chunks = chunk_markdown(line_md, 60)
    assert len(chunks) > 1
    assert all(estimate_tokens(c.text) <= 60 for c in chunks)

    blob = "x" * 5000  # no whitespace at all
    chunks = chunk_markdown(blob, 100)
    assert "".join(c.text for c in chunks) == blob
    assert all(estimate_tokens(c.text) <= 100 for c in chunks)


def test_every_embedded_text_fits_the_budget():
    md = "# Kapitel mit einer ziemlich langen Überschrift\n" + "\n\n".join(
        "Ein Absatz über die Heizung im Wohnzimmer, Gerät climate.wohnzimmer_2. " * 8
        for _ in range(12)
    )
    title = "Haus-Dokumentation: Heizung und Lüftung"
    prefix = "doc: "
    for c in chunk_document(title, md, 256, prefix):
        assert estimate_tokens(embedding_text(title, c, prefix)) <= 256


def test_title_only_document_gets_one_chunk():
    assert chunk_document("Just a title", "", 256) == [Chunk(heading_path=(), text="Just a title")]
    assert chunk_document("", "   ", 256) == []


def test_embedding_text_prepends_title_and_heading_path():
    c = Chunk(heading_path=("Heating", "Living room"), text="Anna likes it cooler.")
    assert (
        embedding_text("House", c, "P: ")
        == "P: House\nHeating > Living room\n\nAnna likes it cooler."
    )
    assert embedding_text("House", Chunk((), "t")) == "House\n\nt"


def test_estimate_is_conservative_for_multibyte():
    assert estimate_tokens("abc") == 1
    assert estimate_tokens("日本語") == 3  # 9 bytes
