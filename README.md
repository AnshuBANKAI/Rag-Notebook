### 
RAG Notebook | Python, FastAPI, PostgreSQL (pgvector), Gemini API, PyMuPDF, Docker

Built a citation-verified RAG app with notebook-level isolation, page-aware PDF/Markdown chunking, and a web UI displaying clickable [n] source citations mapped to exact files and pages.

Implemented single-DB hybrid retrieval fusing HNSW cosine vector search (768-dim Matryoshka embeddings, 4× smaller index vs. 3072-dim) and tsvector full-text search via distribution-free Reciprocal Rank Fusion (k=60), solving exact-match blindness without fragile score calibration.

Enforced zero-hallucination citation integrity (NO SOURCE, NO SENTENCE) using structured JSON output, a deterministic post-generation validator that strips invalid IDs and drops unsourced claims, and conditional follow-up query rewriting.

Problems Solved
Problem in Naive RAG                                                  How This Project Solves 
ItHallucinated or fake citations                                 Structured JSON output (sentences: [{text, source_ids}]) + a deterministic validator that strips invalid IDs,
                                                                 drops unsourced sentences, and flags warnings.
Exact-match blindness                                            Single-database hybrid retrieval combines dense semantic search (pgvector) with lexical full-text search 
                                                                 (tsvector), catching both paraphrases and exact IDs/terms.
Incompatible retriever score scales                              Distribution-free Reciprocal Rank Fusion (RRF, $k=60$) merges ordinal ranks rather than adding uncalibrated cosine and lexical scores.
Multi-turn context drift                                         Follow-up questions (e.g., "explain the second point") are rewritten into standalone queries only when conversation history exists.
Cross-subject leakage                                            Every chunk stores a denormalized notebook_id and every retrieval query filters strictly inside that notebook.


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


Run The App:- uvicorn app.main:app --reload

### Anshu Sharma
