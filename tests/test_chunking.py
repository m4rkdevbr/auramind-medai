import pytest

from auramind.chunking import chunk_text


def test_short_paragraphs_are_grouped():
    chunks = chunk_text("um dois\n\ntres quatro\n\ncinco", max_words=10, overlap=2)
    assert len(chunks) == 1
    assert chunks[0].text == "um dois\n\ntres quatro\n\ncinco"


def test_long_paragraph_uses_overlapping_windows():
    words = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_text(words, max_words=10, overlap=3)
    assert [c.text.split()[0] for c in chunks] == ["w0", "w7", "w14", "w21"]
    assert chunks[-1].text.split()[-1] == "w24"
    assert chunks[0].text.split()[-3:] == chunks[1].text.split()[:3]


def test_nothing_is_lost():
    text = "\n\n".join(" ".join(f"p{p}w{i}" for i in range(7)) for p in range(6))
    chunks = chunk_text(text, max_words=15, overlap=0)
    seen = {w for c in chunks for w in c.text.split()}
    assert seen == set(text.split())


def test_empty_text_returns_no_chunks():
    assert chunk_text("   \n\n  ") == []


@pytest.mark.parametrize("max_words,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_arguments(max_words, overlap):
    with pytest.raises(ValueError):
        chunk_text("abc", max_words=max_words, overlap=overlap)
