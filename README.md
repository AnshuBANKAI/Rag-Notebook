# Grounded RAG Notebook

A citation-verified Retrieval-Augmented Generation (RAG) notebook app built with **FastAPI**, **PostgreSQL (`pgvector` + Full-Text Search)**, and the **Gemini API**.

Every sentence in an answer must cite the exact uploaded file and page number (`[n]`). When your sources do not contain the answer, the app refuses to guess and responds with `"This information is not in your sources."`

> **Core rule — NO SOURCE, NO SENTENCE:** Prompts are probabilistic; citation checking is deterministic. Every LLM response is returned as structured JSON and validated in Python before anything renders in the UI.
> 

## Problems Solved

| Problem in Naive RAG | How This Project Solves It |
| :--- | :--- |
| **Hallucinated or fake citations** | Structured JSON output (`sentences: [{text, source_ids}]`) + a deterministic validator that strips invalid IDs, drops unsourced sentences, and flags warnings. |
| **Exact-match blindness** | Single-database hybrid retrieval combines dense semantic search (`pgvector`) with lexical full-text search (`tsvector`), catching both paraphrases and exact IDs/terms. |
| **Incompatible retriever score scales** | Distribution-free **Reciprocal Rank Fusion (RRF, $k=60$)** merges ordinal ranks rather than adding uncalibrated cosine and lexical scores. |
| **Multi-turn context drift** | Follow-up questions (e.g., *"explain the second point"*) are rewritten into standalone queries only when conversation history exists. |
| **Cross-subject leakage** | Every chunk stores a denormalized `notebook_id` and every retrieval query filters strictly inside that notebook. |


## Architecture & Request Flow

Two pipelines sharing one PostgreSQL database (`pgvector` HNSW + `tsvector` GIN):

```mermaid
flowchart LR
    subgraph Ingest["Ingest Pipeline (POST /notebooks/{id}/documents)"]
        A["Upload (PDF, MD, TXT)"] --> B["Page-Aware Parser (PyMuPDF)"]
        B --> C["Heading + Token Chunker (overlap)"]
        C --> D["Batch Embeddings (gemini-embedding-001, 768-dim)"]
        D --> E[("PostgreSQL: pgvector HNSW + FTS GIN")]
    end

    subgraph Answer["Answer Pipeline (POST /ask)"]
        Q["Question + History"] --> R["Conditional Query Rewrite"]
        R --> V["Vector Search (top 30)"]
        R --> K["Full-Text Search (top 30)"]
        V --> F["RRF Fusion (k = 60)"]
        K --> F
        E -.-> V
        E -.-> K
        F --> G["Strict JSON LLM Prompt"]
        G --> C2["Deterministic Citation Gate"]
        C2 --> U["UI: Clickable [n] Citations + Refusal Badge"]
    end
```


### Citation Gate Decision Flow (`NO SOURCE, NO SENTENCE`)

```mermaid
flowchart TD
    L["LLM JSON Draft (answered, sentences)"] --> A1{"answered == true?"}
    A1 -- "No" --> REF["Return refusal: 'This information is not in your sources.'"]
    A1 -- "Yes" --> V1["Intersect each sentence's source_ids with sent sources"]
    V1 --> V2{"Any invalid IDs removed?"}
    V2 -- "Yes" --> WARN["Set citation_warning = true"]
    V2 -- "No" --> V3{"Sentence has >= 1 valid ID?"}
    WARN --> V3
    V3 -- "No" --> DROP["Drop sentence & increment dropped_sentences"]
    V3 -- "Yes" --> KEEP["Keep verified sentence + [n] chips"]
    DROP --> CHK{"Any verified sentences left?"}
    KEEP --> CHK
    CHK -- "No" --> REF
    CHK -- "Yes" --> OUT["Render cited answer + source drawer"]
```


### Database Schema

```mermaid
erDiagram
    NOTEBOOKS ||--o{ DOCUMENTS : contains
    NOTEBOOKS ||--o{ CHUNKS : scopes
    DOCUMENTS ||--o{ CHUNKS : split_into

    NOTEBOOKS {
        uuid id PK
        text name
        timestamptz created_at
    }
    DOCUMENTS {
        uuid id PK
        uuid notebook_id FK
        text filename
        text object_key
        text status
        text error_msg
        int page_count
        timestamptz created_at
    }
    CHUNKS {
        bigserial id PK
        uuid notebook_id FK
        uuid document_id FK
        int page_number
        text heading
        text content
        vector_768 embedding "HNSW cosine index"
        tsvector tsv "GIN full-text index"
    }
```


### Key Technical & Statistical Choices

* **Cosine Distance (`<=>`):** Measures angular similarity independent of chunk length: `1 - (u · v) / (||u|| ||v||)`.
* **HNSW Approximate Nearest Neighbors:** Trades minimal recall loss for roughly $O(\log N)$ vector lookup time instead of linear scans.
* **Matryoshka Embeddings (768 dims):** Uses `gemini-embedding-001` with `output_dimensionality=768`, cutting storage and HNSW index memory ~4x compared to 3072-dim vectors.
* **Reciprocal Rank Fusion ($k=60$):** `score = Σ 1 / (60 + rank)` dampens single-retriever outliers and rewards chunks ranked consistently high by both vector and keyword search.
* **Scan Detection:** PDF pages with `< 40` extracted characters are flagged `needs_ocr=True` for OCR integration.

## Project Structure

```text
rag-notebook/
├── .env                          # Local API keys & DB URL (gitignored)
├── .gitignore
├── docker-compose.yml            # PostgreSQL 16 + pgvector container
├── requirements.txt              # Python dependencies
├── schema.sql                    # Tables + HNSW & GIN indexes
├── app/
│   ├── main.py                   # FastAPI routes + serves web UI at /
│   ├── config.py                 # Pydantic settings loader (.env)
│   ├── db.py                     # Asyncpg connection pool + pgvector codec
│   ├── schemas.py                # Request/response & strict citation models
│   ├── static/
│   │   └── index.html            # Zero-dependency NotebookLM-style UI
│   ├── core/
│   │   ├── parser.py             # Page-aware PDF/MD/TXT parser + scan flag
│   │   ├── chunker.py            # Heading/paragraph token packer w/ overlap
│   │   ├── embeddings.py         # Batch Gemini embeddings w/ 429 backoff
│   │   ├── retrieval.py          # Scoped hybrid search + RRF SQL query
│   │   └── generation.py         # Query rewrite + JSON prompt + validator
│   └── workers/                  # Planned: async background ingest + OCR
└── tests/                        # Planned: citation & refusal eval suite
```


## Getting Started (Windows / PowerShell)

### Prerequisites

* Python 3.11+
* Docker Desktop (with WSL 2 backend)
* Free API key from [Google AI Studio](https://www.google.com/search?q=https%3A%2F%2Faistudio.google.com)
* 

### 1. Clone & Set Up Virtual Environment

```powershell
git clone <your-repo-url>
cd rag-notebook
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```


### 2. Configure Environment (`.env`)

```env
DATABASE_URL=postgresql://rag:ragpass@localhost:5433/ragdb
GEMINI_API_KEY=your_aistudio_key_here
EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIM=768
CHAT_MODEL=gemini-3.5-flash-lite
REWRITE_MODEL=gemini-3.5-flash-lite
```

*(Port `5433` is mapped in `docker-compose.yml` to avoid conflicts with any local Windows PostgreSQL on `5432`.)*


### 3. Start PostgreSQL (`pgvector`) & Apply Schema

```powershell
docker compose up -d
Get-Content schema.sql | docker exec -i rag_postgres psql -U rag -d ragdb
```


### 4. Run the App

```powershell
uvicorn app.main:app --reload
```

* **Web UI:** `http://127.0.0.1:8000/`
* **API Docs (Swagger):** `http://127.0.0.1:8000/docs`


## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the single-page RAG Notebook web UI |
| `GET` | `/health` | Health check |
| `POST` | `/notebooks` | Create a new notebook |
| `GET` | `/notebooks` | List all notebooks |
| `GET` | `/notebooks/{notebook_id}/documents` | List documents in a notebook |
| `POST` | `/notebooks/{notebook_id}/documents` | Parse, chunk, embed, and index PDF/MD/TXT |
| `POST` | `/ask` | Rewrite query, run hybrid RRF search, return verified cited JSON |


## Roadmap (Phase 2)

* **Background Ingestion Queue:** Add Redis + object storage (MinIO/S3) with `202 Accepted` and status polling.
* **OCR for Scanned PDFs:** Hook Tesseract into pages flagged with `needs_ocr=True`.
* **Cross-Encoder Reranker:** Rerank top-20 RRF candidates down to the best 5–6 and enforce a score floor to refuse irrelevant queries before calling the LLM.
* **Citation Eval Suite (`tests/eval_citations.py`):** Track Recall@k, citation validity rate, and refusal accuracy across answerable and unanswerable test cases.

## Privacy Note

The free Gemini API tier enforces rate limits and may use prompts and responses to improve Google products. Avoid uploading confidential or sensitive documents while using the free tier.#   R a g - N o t e b o o k 
 
 
