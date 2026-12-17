from io import BytesIO

import pytest
from reportlab.pdfgen.canvas import Canvas

from app.errors import LeaseError
from app.ingestion import parse_pdf


def test_split_per_page_and_keep_physical_page_numbers():
    buffer = BytesIO()
    pdf = Canvas(buffer)
    pdf.showPage()
    for index in range(15):
        pdf.drawString(35, 750 - index * 35, "First section wording repeated for page two. " * 3)
    pdf.showPage()
    pdf.drawString(35, 750, "Only found on page three.")
    pdf.save()
    pages, chunks = parse_pdf(buffer.getvalue(), "lease-a", 50)
    assert pages == 3
    assert len([c for c in chunks if c.page == 2]) > 1
    assert chunks[0].chunk_id == "p2-c1"
    assert chunks[-1].chunk_id == "p3-c1"
    assert all(c.document_id == "lease-a" and len(c.text) <= 800 for c in chunks)
    assert all("three" not in c.text for c in chunks if c.page == 2)
    assert chunks == parse_pdf(buffer.getvalue(), "lease-a", 50)[1]


@pytest.mark.parametrize("data", [b"image", b"", b"%PDF-1.4\nbroken"])
def test_invalid_pdf(data):
    with pytest.raises(LeaseError, match="PDF"):
        parse_pdf(data, "lease-a", 50)


def test_image_only_pdf_has_no_text():
    from PIL import Image
    from reportlab.lib.utils import ImageReader

    buffer = BytesIO()
    pdf = Canvas(buffer)
    pdf.drawImage(ImageReader(Image.new("RGB", (20, 20))), 50, 50)
    pdf.save()
    with pytest.raises(LeaseError) as info:
        parse_pdf(buffer.getvalue(), "lease-a", 50)
    assert info.value.code == "no_text"

