from datetime import datetime
from uuid import UUID
from pydantic import BaseModel, Field


class NotebookCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class NotebookResponse(BaseModel):
    id: UUID
    name: str
    created_at: datetime


class DocumentResponse(BaseModel):
    id: UUID
    notebook_id: UUID
    filename: str
    status: str
    page_count: int | None = None
    chunk_count: int = 0


class SourceChunk(BaseModel):
    source_id: int
    filename: str
    page_number: int
    content: str
    score: float


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class AskRequest(BaseModel):
    notebook_id: UUID
    question: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)


class CitedSentence(BaseModel):
    text: str
    source_ids: list[int]


class LLMCitedDraft(BaseModel):
    answered: bool
    sentences: list[CitedSentence]


class AskResponse(BaseModel):
    answered: bool
    standalone_query: str
    sentences: list[CitedSentence]
    sources: list[SourceChunk]
    citation_warning: bool = False
    dropped_sentences: int = 0