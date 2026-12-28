from pathlib import Path
import fitz  # PyMuPDF


def parse_file(filename: str, file_bytes: bytes) -> list[dict]:
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return _parse_pdf(file_bytes)
    if ext in {".md", ".txt"}:
        text = file_bytes.decode("utf-8", errors="replace").strip()
        return [{"page_number": 1, "text": text, "needs_ocr": False}]

    raise ValueError(f"Unsupported file type: {ext}. Upload PDF, MD, or TXT.")


def _parse_pdf(file_bytes: bytes) -> list[dict]:
    pages: list[dict] = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            pages.append(
                {
                    "page_number": page_idx,
                    "text": text,
                    "needs_ocr": len(text) < 40,
                }
            )
    return pages