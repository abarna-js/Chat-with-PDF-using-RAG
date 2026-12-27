"""Extract text page-by-page from uploaded PDF files."""
from io import BytesIO
from pypdf import PdfReader

def extract_pages(pdf_bytes: bytes, filename: str):
    reader = PdfReader(BytesIO(pdf_bytes))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("This PDF is password-protected.") from exc
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"text": text, "source": filename, "page": page_number})
    return pages
