import time
from google import genai
from google.genai import types
from google.genai.errors import APIError
from app.config import settings
from app.schemas import AskResponse, ChatMessage, CitedSentence, LLMCitedDraft, SourceChunk

_client = genai.Client(api_key=settings.gemini_api_key)

_REFUSAL_TEXT = "This information is not in your sources."

_SYSTEM_PROMPT = """You are a strictly grounded research assistant.
Follow these rules without exception:
1. Answer ONLY using the numbered sources provided below. Never use outside knowledge.
2. Output JSON matching the schema with a list of sentences.
3. Every sentence MUST include one or more valid source_ids (e.g., [1, 3]) pointing to the exact source(s) that support that sentence.
4. If the provided sources do not contain enough information to answer the question, set answered=false and return a single sentence: "This information is not in your sources." with source_ids=[].
5. Never invent facts, numbers, or source IDs."""


def _call_with_retry(fn, max_retries: int = 4):
    delay = 2.0
    for attempt in range(max_retries):
        try:
            return fn()
        except APIError as exc:
            if exc.code == 429 and attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError("Gemini API call failed after retries.")


def rewrite_query(question: str, history: list[ChatMessage]) -> str:
    if not history:
        return question

    recent = "\n".join(f"{m.role}: {m.content}" for m in history[-6:])
    prompt = (
        "Rewrite the user's latest question into a standalone search query using the conversation history. "
        "Return ONLY the rewritten query text, nothing else.\n\n"
        f"Conversation:\n{recent}\n\n"
        f"Latest question: {question}"
    )

    resp = _call_with_retry(
        lambda: _client.models.generate_content(
            model=settings.rewrite_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
    )
    rewritten = (resp.text or "").strip()
    return rewritten or question


def generate_cited_answer(
    standalone_query: str,
    sources: list[SourceChunk],
) -> AskResponse:
    if not sources:
        return AskResponse(
            answered=False,
            standalone_query=standalone_query,
            sentences=[CitedSentence(text=_REFUSAL_TEXT, source_ids=[])],
            sources=[],
        )

    formatted_sources = "\n\n".join(
        f"[{s.source_id}] {s.filename} p.{s.page_number}\n{s.content}"
        for s in sources
    )

    user_prompt = (
        f"SOURCES:\n{formatted_sources}\n\n"
        f"QUESTION: {standalone_query}"
    )

    resp = _call_with_retry(
        lambda: _client.models.generate_content(
            model=settings.chat_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=LLMCitedDraft,
                temperature=0.0,
            ),
        )
    )

    draft = LLMCitedDraft.model_validate_json(resp.text)

    if not draft.answered:
        return AskResponse(
            answered=False,
            standalone_query=standalone_query,
            sentences=[CitedSentence(text=_REFUSAL_TEXT, source_ids=[])],
            sources=sources,
        )

    # Hard citation gate: NO SOURCE, NO SENTENCE
    allowed_ids = {s.source_id for s in sources}
    verified_sentences: list[CitedSentence] = []
    citation_warning = False
    dropped_sentences = 0

    for sent in draft.sentences:
        valid_ids = sorted({sid for sid in sent.source_ids if sid in allowed_ids})
        if len(valid_ids) != len(set(sent.source_ids)):
            citation_warning = True

        if not valid_ids:
            dropped_sentences += 1
            citation_warning = True
            continue

        verified_sentences.append(
            CitedSentence(text=sent.text.strip(), source_ids=valid_ids)
        )

    if not verified_sentences:
        return AskResponse(
            answered=False,
            standalone_query=standalone_query,
            sentences=[CitedSentence(text=_REFUSAL_TEXT, source_ids=[])],
            sources=sources,
            citation_warning=True,
            dropped_sentences=dropped_sentences,
        )

    return AskResponse(
        answered=True,
        standalone_query=standalone_query,
        sentences=verified_sentences,
        sources=sources,
        citation_warning=citation_warning,
        dropped_sentences=dropped_sentences,
    )