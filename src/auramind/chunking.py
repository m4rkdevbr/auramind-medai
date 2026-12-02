"""Split documents into overlapping, paragraph-aware chunks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    index: int


def chunk_text(text: str, max_words: int = 120, overlap: int = 30) -> list[Chunk]:
    """Group paragraphs into chunks of up to ``max_words`` words.

    Paragraph boundaries are kept when possible. Paragraphs longer than the limit are
    split with a sliding window so no text is lost, and consecutive windows share
    ``overlap`` words to keep context across the cut.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be >= 0 and smaller than max_words")

    paragraphs = [" ".join(p.split()) for p in text.split("\n\n")]
    paragraphs = [p for p in paragraphs if p]

    pieces: list[str] = []
    for paragraph in paragraphs:
        words = paragraph.split()
        if len(words) <= max_words:
            pieces.append(paragraph)
            continue
        step = max_words - overlap
        for start in range(0, len(words), step):
            window = words[start : start + max_words]
            pieces.append(" ".join(window))
            if start + max_words >= len(words):
                break

    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        candidate = current + [piece]
        if current and sum(len(p.split()) for p in candidate) > max_words:
            chunks.append("\n\n".join(current))
            current = [piece]
        else:
            current = candidate
    if current:
        chunks.append("\n\n".join(current))

    return [Chunk(text=c, index=i) for i, c in enumerate(chunks)]
