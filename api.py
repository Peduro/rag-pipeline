from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.data_loader import SUPPORTED_EXTENSIONS
from src.search import RAGSearch

DATA_DIR = Path("data")
UPLOAD_DIR = DATA_DIR / "uploads"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

rag: Optional[RAGSearch] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag
    rag = RAGSearch(data_dir=str(DATA_DIR))
    yield


app = FastAPI(title="RAG Pipeline API", version="1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(3, ge=1, le=10)


class Source(BaseModel):
    ref: int
    source: str
    page: Optional[int] = None
    sheet: Optional[str] = None
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]


class SyncResponse(BaseModel):
    added: List[str]
    updated: List[str]
    removed: List[str]
    failed: List[str]
    chunks: int


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(rag.store)}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    return rag.ask(request.question, top_k=request.top_k)


@app.post("/documents", response_model=SyncResponse)
def upload_document(file: UploadFile = File(...)):
    """Save an uploaded file into the data folder and index it."""
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 20 MB.")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOAD_DIR / name).write_bytes(content)
    return {**rag.sync(), "chunks": len(rag.store)}


@app.post("/ingest", response_model=SyncResponse)
def ingest():
    """Re-scan the data folder and index new, changed or deleted files."""
    return {**rag.sync(), "chunks": len(rag.store)}
