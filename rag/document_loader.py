"""Extract text from uploaded PDF and TXT documents."""

from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader

from backend.utils.exceptions import ChatbotError
from backend.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class LoadedDocument:
    """Represents extracted text from a document file or PDF page."""

    source: str
    text: str
    page: int | None = None


def load_document(file_path: Path) -> list[LoadedDocument]:
    """Load and extract text from a .pdf or .txt file."""
    if not file_path.exists():
        raise ChatbotError(f"Document '{file_path.name}' not found.", status_code=404)

    ext = file_path.suffix.lower()
    if ext == ".txt":
        return _load_txt(file_path)
    if ext == ".pdf":
        return _load_pdf(file_path)

    raise ChatbotError(
        f"Unsupported document extension '{ext}'. Only .pdf and .txt are supported.",
        status_code=400,
    )


def _load_txt(file_path: Path) -> list[LoadedDocument]:
    """Read plain text files with UTF-8 fallback decoding."""
    raw_bytes = file_path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = raw_bytes.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ChatbotError(
            f"Could not decode text file '{file_path.name}'.",
            status_code=400,
        )

    if not text:
        raise ChatbotError(
            f"Text file '{file_path.name}' contains no readable text.",
            status_code=400,
        )

    logger.info("Loaded TXT document '%s' (%s chars)", file_path.name, len(text))
    return [LoadedDocument(source=file_path.name, text=text, page=None)]


def _load_pdf(file_path: Path) -> list[LoadedDocument]:
    """Extract text page-by-page from a PDF using pypdf."""
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise ChatbotError(
            f"Failed to read PDF '{file_path.name}': {exc}",
            status_code=400,
        ) from exc

    documents: list[LoadedDocument] = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            documents.append(
                LoadedDocument(
                    source=file_path.name,
                    text=extracted,
                    page=page_num,
                )
            )

    if not documents:
        raise ChatbotError(
            f"PDF '{file_path.name}' has no extractable text (it may be scanned/image-only).",
            status_code=400,
        )

    logger.info("Loaded PDF '%s' (%s non-empty pages)", file_path.name, len(documents))
    return documents
