from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["answered", "not_found", "ambiguous"]


@dataclass(frozen=True)
class Chunk:
    document_id: str
    chunk_id: str
    page: int
    text: str


class Turn(BaseModel):
    question: str = Field(max_length=1000)
    answer: str = Field(max_length=4000)


class Conversation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=4)


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=1000)


class DocumentInfo(BaseModel):
    document_id: str
    pages: int
    chunks: int


class Quote(BaseModel):
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=800)


class Draft(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    status: Status
    answer: str = Field(min_length=1, max_length=4000)
    citations: list[Quote] = Field(max_length=20)


class ClauseSummary(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    number: int
    summary: str = Field(min_length=1, max_length=500)
    citation: Quote


class ClauseSummaries(BaseModel):
    summaries: list[ClauseSummary]


class AgentDraft(Draft):
    assumptions: list[str] = Field(max_length=8)
    calculation_ids: list[str] = Field(max_length=4)


class Citation(Quote):
    page: int


class Answer(BaseModel):
    status: Status
    answer: str
    citations: list[Citation]


class Calculation(BaseModel):
    tool: Literal["add_calendar_days", "calculate_total_cost"]
    result: dict[str, str]


class AgentAnswer(Answer):
    assumptions: list[str] = Field(default_factory=list)
    calculations: list[Calculation] = Field(default_factory=list)

