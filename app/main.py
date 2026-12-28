from contextlib import asynccontextmanager
from pathlib import Path
from fastapi.responses import FileResponse
from uuid import UUID
from fastapi import FastAPI, File, HTTPException, UploadFile
from app.core.chunker import chunk_pages
from app.core.embeddings import embed_documents, embed_query
from app.core.generation import generate_cited_answer, rewrite_query
from app.core.parser import parse_file
from app.core.retrieval import hybrid_search
from app.db import close_db_pool, get_pool, init_db_pool
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentResponse,
    NotebookCreate,
    NotebookResponse,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_db_pool()
    yield
    await close_db_pool()


app = FastAPI(title="Grounded RAG Notebook", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/notebooks", response_model=NotebookResponse)
async def create_notebook(payload: NotebookCreate):
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "INSERT INTO notebooks (name) VALUES ($1) RETURNING id, name, created_at",
            payload.name,
        )
    return NotebookResponse(**dict(row))


@app.get("/notebooks", response_model=list[NotebookResponse])
async def list_notebooks():
    pool = get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id, name, created_at FROM notebooks ORDER BY created_at DESC"
        )
    return [NotebookResponse(**dict(r)) for r in rows]


@app.post("/notebooks/{notebook_id}/documents", response_model=DocumentResponse)
async def upload_document(notebook_id: UUID, file: UploadFile = File(...)):
    pool = get_pool()
    file_bytes = await file.read()
    filename = file.filename or "document.txt"

    try:
        pages = parse_file(filename, file_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No selectable text found (this PDF may be scanned; OCR comes in Phase 2).",
        )

    vectors = embed_documents([c["content"] for c in chunks])

    async with pool.acquire() as conn:
        exists = await conn.fetchval(
            "SELECT 1 FROM notebooks WHERE id = $1", notebook_id
        )
        if not exists:
            raise HTTPException(status_code=404, detail="Notebook not found.")

        async with conn.transaction():
            doc_row = await conn.fetchrow(
                """
                INSERT INTO documents (notebook_id, filename, status, page_count)
                VALUES ($1, $2, 'indexed', $3)
                RETURNING id, notebook_id, filename, status, page_count
                """,
                notebook_id,
                filename,
                len(pages),
            )
            await conn.executemany(
                """
                INSERT INTO chunks (notebook_id, document_id, page_number, heading, content, embedding)
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                [
                    (
                        notebook_id,
                        doc_row["id"],
                        chunk["page_number"],
                        chunk["heading"],
                        chunk["content"],
                        vec,
                    )
                    for chunk, vec in zip(chunks, vectors)
                ],
            )

    return DocumentResponse(**dict(doc_row), chunk_count=len(chunks))


@app.post("/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest):
    standalone = rewrite_query(payload.question, payload.history)
    query_vec = embed_query(standalone)
    sources = await hybrid_search(payload.notebook_id, standalone, query_vec, top_k=8)
    return generate_cited_answer(standalone, sources)
from pathlib import Path
from fastapi.responses import FileResponse


@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/notebooks/{notebook_id}/documents", response_model=list[DocumentResponse])
async def list_documents(notebook_id: UUID):
    pool = get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, notebook_id, filename, status, page_count
            FROM documents
            WHERE notebook_id = $1
            ORDER BY created_at DESC
            """,
            notebook_id,
        )
    return [DocumentResponse(**dict(r)) for r in rows]
