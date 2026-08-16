"""Split pages into overlapping chunks that respect document structure."""

from dataclasses import dataclass

from src.ingest import Page, load_all

# Tried in order: paragraph, line, sentence, clause, word, hard cut.
SEPARATORS = ["\n\n", "\n", ". ", ", ", " ", ""]

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


@dataclass
class Chunk:
    """A retrievable passage that still knows where it came from."""
    text: str
    source: str
    page_number: int
    chunk_index: int   # position within the whole corpus

    @property
    def citation(self) -> str:
        return f"{self.source} p.{self.page_number}"

    @property
    def id(self) -> str:
        """Stable unique identifier, needed by the vector store later."""
        return f"{self.source}::p{self.page_number}::c{self.chunk_index}"


def _split_by_separators(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Break text into pieces no larger than chunk_size, preferring earlier separators."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    if not separators:
        # No separators left: hard cut.
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, remaining = separators[0], separators[1:]

    if sep == "":
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    pieces = []
    for piece in text.split(sep):
        if len(piece) <= chunk_size:
            if piece.strip():
                pieces.append(piece)
        else:
            # Still too big — try the next, finer separator.
            pieces.extend(_split_by_separators(piece, chunk_size, remaining))
    return pieces


def _merge_with_overlap(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack pieces into chunks, carrying a tail forward as overlap."""
    chunks = []
    current = ""

    for piece in pieces:
        candidate = f"{current} {piece}".strip() if current else piece

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:] if overlap else ""
                current = f"{tail} {piece}".strip() if tail else piece
            else:
                current = piece

    if current.strip():
        chunks.append(current)

    return chunks


def split_text(text: str,
               chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    pieces = _split_by_separators(text, chunk_size, SEPARATORS)
    return _merge_with_overlap(pieces, chunk_size, overlap)


def chunk_pages(pages: list[Page],
                chunk_size: int = CHUNK_SIZE,
                overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Chunk every page. Chunks never span pages, so citations stay exact."""
    chunks = []
    index = 0

    for page in pages:
        for piece in split_text(page.text, chunk_size, overlap):
            chunks.append(Chunk(
                text=piece,
                source=page.source,
                page_number=page.page_number,
                chunk_index=index,
            ))
            index += 1

    return chunks


def chunk_stats(chunks: list[Chunk]) -> dict:
    lengths = [len(c.text) for c in chunks]
    return {
        "count": len(chunks),
        "min": min(lengths),
        "max": max(lengths),
        "avg": sum(lengths) // len(lengths),
        "total_chars": sum(lengths),
    }


if __name__ == "__main__":
    pages = load_all(verbose=False)
    print(f"Loaded {len(pages)} pages\n")

    print(f"{'size':>6} {'overlap':>8} {'chunks':>8} {'avg':>6} {'min':>6} {'max':>6} {'bloat':>7}")
    print("-" * 52)

    original = sum(len(p.text) for p in pages)

    for size, ov in [(300, 50), (800, 150), (1500, 250)]:
        cs = chunk_pages(pages, size, ov)
        s = chunk_stats(cs)
        bloat = (s["total_chars"] / original - 1) * 100
        print(f"{size:>6} {ov:>8} {s['count']:>8} {s['avg']:>6} "
              f"{s['min']:>6} {s['max']:>6} {bloat:>6.1f}%")

    print("\n--- Sample chunks at 800/150 ---")
    sample = chunk_pages(pages, 800, 150)
    for c in sample[3:5]:
        print(f"\n[{c.id}]  ({len(c.text)} chars)")
        print(c.text[:300].replace("\n", " "))