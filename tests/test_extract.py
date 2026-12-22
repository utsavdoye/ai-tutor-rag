import pymupdf
import pytest

from app.extract import _drop_repeats, extract_pages

LEFT = "The left column must be read first. " * 6
RIGHT = "The right column must be read second. " * 6


def make_pdf(*boxes, pages=1) -> bytes:
    """Build a PDF in memory. Each box is (x0, y0, x1, y1, text)."""
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page(width=576, height=785)
        for *rect, text in boxes:
            page.insert_textbox(rect, text)
    return doc.tobytes()


def test_reads_left_column_before_right_and_drops_footer():
    pdf = make_pdf(
        (300, 80, 520, 400, RIGHT),  # drawn first on purpose: order must come from position
        (60, 80, 280, 400, LEFT),
        (60, 740, 520, 760, "SCIENCE 128"),
    )
    text = extract_pages(pdf)[0]["text"]
    assert text.index("left column") < text.index("right column")
    assert "SCIENCE" not in text


def test_skips_a_page_that_is_an_exact_repeat():
    assert len(extract_pages(make_pdf((60, 80, 520, 400, LEFT + RIGHT), pages=2))) == 1


def test_drops_text_printed_several_times():
    assert _drop_repeats("Fig. 1:\nFig. 1:\nFig. 1:\nA bell\n\n  A bell  ") == "Fig. 1:\nA bell"


@pytest.mark.parametrize("pdf", [b"not a pdf", make_pdf()])  # junk bytes; a page with no text
def test_rejects_a_pdf_with_no_readable_text(pdf):
    with pytest.raises(ValueError):
        extract_pages(pdf)
