from uuid import UUID
from app.db import get_pool
from app.schemas import SourceChunk

_RRF_QUERY = """
WITH vec_search AS (
    SELECT id,
           ROW_NUMBER() OVER (ORDER BY embedding <=> $1) AS rank
    FROM chunks
    WHERE notebook_id = $2
    ORDER BY embedding <=> $1
    LIMIT 30
),
fts_search AS (
    SELECT id,
           ROW_NUMBER() OVER (
               ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', $3)) DESC
           ) AS rank
    FROM chunks
    WHERE notebook_id = $2
      AND tsv @@ plainto_tsquery('english', $3)
    ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', $3)) DESC
    LIMIT 30
),
fused AS (
    SELECT COALESCE(v.id, f.id) AS chunk_id,
           COALESCE(1.0 / (60.0 + v.rank), 0.0) +
           COALESCE(1.0 / (60.0 + f.rank), 0.0) AS rrf_score
    FROM vec_search v
    FULL OUTER JOIN fts_search f ON v.id = f.id
)
SELECT d.filename, c.page_number, c.content, fused.rrf_score
FROM fused
JOIN chunks c ON c.id = fused.chunk_id
JOIN documents d ON d.id = c.document_id
ORDER BY fused.rrf_score DESC
LIMIT $4;
"""


async def hybrid_search(
    notebook_id: UUID,
    query_text: str,
    query_embedding: list[float],
    top_k: int = 8,
) -> list[SourceChunk]:
    pool = get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            _RRF_QUERY,
            query_embedding,
            notebook_id,
            query_text,
            top_k,
        )

    return [
        SourceChunk(
            source_id=idx,
            filename=row["filename"],
            page_number=row["page_number"],
            content=row["content"],
            score=float(row["rrf_score"]),
        )
        for idx, row in enumerate(rows, start=1)
    ]