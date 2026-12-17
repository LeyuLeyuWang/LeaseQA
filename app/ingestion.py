from contextlib import closing
import shutil
import subprocess
from io import BytesIO
from threading import Lock

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.errors import LeaseError
from app.schemas import Chunk


_render_lock = Lock()


def recognize_page(data, page_number):
    import pypdfium2 as pdfium

    executable = shutil.which("tesseract")
    if not executable:
        raise LeaseError(503, "ocr_unavailable", "Install Tesseract OCR with English and Simplified Chinese data.")
    try:
        with _render_lock, closing(pdfium.PdfDocument(data)) as document:
            page = document[page_number - 1]
            scale = min(3.5, 3200 / max(page.get_size()))
            image = page.render(scale=scale, grayscale=True).to_pil()
            buffer = BytesIO()
            image.save(buffer, format="PNG")
        result = subprocess.run(
            [executable, "stdin", "stdout", "-l", "eng+chi_sim"],
            input=buffer.getvalue(), capture_output=True, timeout=30, check=True,
        )
        return result.stdout.decode("utf8").strip()
    except Exception as error:
        raise LeaseError(503, "ocr_failed", f"Local OCR failed on page {page_number}.") from error


def parse_pdf(data: bytes, document_id: str, max_pages: int, ocr: bool = False) -> tuple[int, list[Chunk]]:
    if not data.startswith(b"%PDF-"):
        raise LeaseError(422, "invalid_pdf", "Upload a valid PDF.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = []
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise LeaseError(422, "encrypted_pdf", "Upload an unencrypted PDF.")
        pages = len(reader.pages)
        if pages > max_pages:
            raise LeaseError(422, "page_limit", f"The PDF exceeds the {max_pages}-page limit.")
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if ocr:
                text = recognize_page(data, number) or text
            for index, part in enumerate(splitter.split_text(text), 1):
                chunks.append(Chunk(document_id, f"p{number}-c{index}", number, part))
    except LeaseError:
        raise
    except Exception:
        raise LeaseError(422, "invalid_pdf", "The PDF could not be read.") from None
    if not chunks:
        raise LeaseError(422, "no_text", "The PDF has no extractable text. Upload a text-based PDF.")
    return pages, chunks

