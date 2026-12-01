"""Document upload and RAG indexing endpoints."""

from pathlib import Path
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from backend.dependencies import get_rag_retriever
from backend.models.schemas import UploadResponse
from backend.utils.config import BASE_DIR
from backend.utils.logger import get_logger
from rag.retriever import RAGRetriever

logger = get_logger(__name__)
router = APIRouter(tags=["Documents"])

ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
UPLOAD_DIR = BASE_DIR / "data" / "uploads"


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    rag_retriever: RAGRetriever = Depends(get_rag_retriever),
) -> UploadResponse:
    """Validate, store, and index a PDF or TXT document into the FAISS vector store."""
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Only PDF and TXT files are allowed.",
        )

    content = await file.read()
    size_bytes = len(content)
    if size_bytes == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File exceeds maximum allowed size of 10 MB.",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / filename
    destination.write_bytes(content)

    chunks_indexed = rag_retriever.ingest_file(destination)
    logger.info(
        "Uploaded and indexed '%s' (%s bytes, %s chunks)",
        filename,
        size_bytes,
        chunks_indexed,
    )
    return UploadResponse(
        filename=filename,
        size_bytes=size_bytes,
        content_type=file.content_type or "application/octet-stream",
        chunks_indexed=chunks_indexed,
        status="indexed",
        message=f"Indexed {chunks_indexed} chunks into the vector store.",
    )


@router.get("/documents")
def list_documents(
    rag_retriever: RAGRetriever = Depends(get_rag_retriever),
) -> dict[str, list[str]]:
    """List filenames currently indexed in the FAISS vector store."""
    return {"documents": rag_retriever.list_indexed_documents()}
