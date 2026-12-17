from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, Field
import os

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AGENT_TOOL_LIMIT = 8


class Settings(BaseModel):
    top_k: int = Field(default=4, ge=1, le=20)
    max_pdf_mb: int = Field(default=10, ge=1, le=100)
    max_pages: int = Field(default=50, ge=1)
    max_documents: int = Field(default=10, ge=1)
    agent_tool_limit: int = Field(default=DEFAULT_AGENT_TOOL_LIMIT, ge=4, le=12)
    api_key: str = Field(default="", repr=False)
    gemini_model: str = ""

    @classmethod
    def load(cls):
        env = {**dotenv_values(ROOT / ".env"), **os.environ}
        return cls(
            top_k=env.get("TOP_K", 4),
            max_pdf_mb=env.get("MAX_PDF_MB", 10),
            agent_tool_limit=env.get("AGENT_TOOL_LIMIT", DEFAULT_AGENT_TOOL_LIMIT),
            api_key=env.get("GOOGLE_API_KEY") or "",
            gemini_model=env.get("GEMINI_MODEL") or "",
        )

