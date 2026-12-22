"""PDF bytes -> clean text, one entry per page, in the order a person would read it."""

import pymupdf

# Running titles, page numbers and the "Reprint" stamp sit in the bottom margin.
# Measured on Sound.pdf: body text never starts below 0.88 of the page height,
# footers never start above 0.90. So anything starting below this line is a footer.
FOOTER_START = 0.90


def _drop_repeats(text: str) -> str:
    """Bold text in this book is printed several times over ("Fig. 11.7:" x5). Keep one copy."""
    lines = []
    for line in (raw.strip() for raw in text.splitlines()):
        if line and (not lines or line != lines[-1]):
            lines.append(line)
    return "\n".join(lines)


def extract_pages(pdf: bytes) -> list[dict]:
    """Return [{"page": 1, "text": "..."}, ...]. Raises ValueError if there is no usable text."""
    try:
        doc = pymupdf.open(stream=pdf, filetype="pdf")
    except Exception as e:
        raise ValueError("Not a valid PDF") from e
    if doc.needs_pass:
        raise ValueError("PDF is password protected")

    pages, seen = [], set()
    for number, page in enumerate(doc, start=1):
        middle = page.rect.width / 2
        footer_y = page.rect.height * FOOTER_START
        # A block is (x0, y0, x1, y1, text, block_no, type). Type 0 is text, 1 is an image.
        blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[1] < footer_y]
        # Reading order: the whole left column top to bottom, then the right column.
        # A block is "right column" only if it starts at or past the middle (20pt of slack),
        # so a wide block that starts on the left, like a title, stays in the left column.
        blocks.sort(key=lambda b: (b[0] >= middle - 20, round(b[1]), b[0]))
        text = _drop_repeats("\n".join(b[4] for b in blocks))
        if text and text not in seen:  # Sound.pdf contains printed page 136 twice
            seen.add(text)
            pages.append({"page": number, "text": text})

    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No readable text in this PDF (it may be scanned). OCR is not supported.")
    return pages
