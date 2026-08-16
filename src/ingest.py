"""Load PDFs from the data folder and extract text page by page.

Every Page carries its source filename and page number so that any text
derived from it can be cited. Provenance is attached at extraction time
because it cannot be reliably reconstructed later.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# pypdf logs a line for every malformed cross-reference entry it recovers from.
# These are harmless and drown out real output, so only show genuine errors.
logging.getLogger("pypdf").setLevel(logging.ERROR)

PDF_MAGIC = b"%PDF-"


@dataclass
class Page:
    """One page of one document, with enough info to cite it."""
    source: str        # filename, e.g. "ug_regulations_r2021.pdf"
    page_number: int   # 1-based, the way a human would cite it
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source} p.{self.page_number}"


def load_pdf(path: Path, verbose: bool = True) -> list[Page]:
    """Extract text from one PDF, one Page object per printed page.

    Raises ValueError if the file is not actually a PDF.
    """
    # A file extension is a claim, not a fact. Check the magic bytes.
    with open(path, "rb") as f:
        header = f.read(5)
    if header != PDF_MAGIC:
        raise ValueError(
            f"not a PDF (header was {header!r}) - probably an HTML error page"
        )

    reader = PdfReader(path)
    pages = []
    empty_pages = []

    for i, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        text = raw.strip()

        if not text:
            empty_pages.append(i)
            continue

        pages.append(Page(source=path.name, page_number=i, text=text))

    if empty_pages and verbose:
        total = len(reader.pages)
        pct = len(empty_pages) * 100 // total
        print(f"  NOTE: {path.name} - {len(empty_pages)}/{total} pages "
              f"({pct}%) produced no text (likely scanned)")
        if pct > 30:
            print(f"        Consider excluding this document.")

    return pages


def load_all(folder: str = "data", verbose: bool = True) -> list[Page]:
    """Load every PDF in the folder.

    Tolerant at the item level: one broken file is reported and skipped.
    Strict at the batch level: if nothing loads at all, that is fatal.
    """
    folder_path = Path(folder)
    pdf_files = sorted(folder_path.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in {folder_path.resolve()}. Put your documents there."
        )

    all_pages: list[Page] = []
    failed: list[tuple[str, str, str]] = []

    for pdf in pdf_files:
        try:
            pages = load_pdf(pdf, verbose=verbose)
        except Exception as e:
            failed.append((pdf.name, type(e).__name__, str(e)))
            continue

        if not pages:
            failed.append((pdf.name, "EmptyDocument", "no extractable text"))
            continue

        chars = sum(len(p.text) for p in pages)
        if verbose:
            print(f"{pdf.name:35} {len(pages):3} pages, {chars:>7,} chars")
        all_pages.extend(pages)

    if failed and verbose:
        print("\nFAILED TO LOAD:")
        for name, err_type, msg in failed:
            print(f"  {name}: {err_type} - {msg[:80]}")

    if not all_pages:
        raise RuntimeError(
            "No documents loaded successfully. Check the files in data/ - "
            "are they real PDFs with a text layer?"
        )

    return all_pages


def corpus_stats(pages: list[Page]) -> dict:
    """Summary numbers for the loaded corpus."""
    total_chars = sum(len(p.text) for p in pages)
    sources = sorted({p.source for p in pages})
    return {
        "documents": len(sources),
        "pages": len(pages),
        "characters": total_chars,
        "approx_tokens": total_chars // 4,
        "avg_chars_per_page": total_chars // len(pages) if pages else 0,
    }


if __name__ == "__main__":
    pages = load_all()
    stats = corpus_stats(pages)

    print(f"\n{'-' * 55}")
    print(f"Documents            : {stats['documents']}")
    print(f"Pages with text      : {stats['pages']}")
    print(f"Characters           : {stats['characters']:,}")
    print(f"Approx tokens        : {stats['approx_tokens']:,}")
    print(f"Avg chars per page   : {stats['avg_chars_per_page']:,}")

    # Is the corpus big enough for retrieval to be worth doing?
    if stats["approx_tokens"] < 30_000:
        print("\nWARNING: corpus is small enough to fit in one prompt.")
        print("         RAG is not justified at this size - add more documents.")
    else:
        print("\nCorpus size justifies retrieval.")

    print(f"\n--- Preview: {pages[0].citation} ---")
    print(pages[0].text[:600])