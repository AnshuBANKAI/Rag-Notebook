import time
from google import genai
from google.genai import types
from google.genai.errors import APIError
from app.config import settings

_client = genai.Client(api_key=settings.gemini_api_key)


def _embed_batch_with_retry(
    texts: list[str],
    task_type: str,
    max_retries: int = 5,
) -> list[list[float]]:
    delay = 2.0
    for attempt in range(max_retries):
        try:
            response = _client.models.embed_content(
                model=settings.embedding_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    output_dimensionality=settings.embedding_dim,
                    task_type=task_type,
                ),
            )
            return [emb.values for emb in response.embeddings]
        except APIError as exc:
            if exc.code == 429 and attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError("Embedding failed after retries.")


def embed_documents(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        vectors.extend(_embed_batch_with_retry(batch, task_type="RETRIEVAL_DOCUMENT"))
    return vectors


def embed_query(query: str) -> list[float]:
    return _embed_batch_with_retry([query], task_type="RETRIEVAL_QUERY")[0]