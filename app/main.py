import asyncio
from collections.abc import Callable
from functools import lru_cache
from uuid import uuid4

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse

from app.workflow import respond, plan_query
from app.config import Settings
from app.errors import LeaseError
from app.ingestion import parse_pdf
from app.qa import gemini_model
from app.retrieval import LeaseRetriever
from app.schemas import AgentAnswer, Answer, DocumentInfo, Conversation


def create_app(
    settings: Settings | None = None,
    retriever: LeaseRetriever | None = None,
    model_factory: Callable | None = None,
    planner: Callable = plan_query,
) -> FastAPI:
    settings = settings or Settings.load()
    retriever = retriever or LeaseRetriever(settings.max_documents)
    if model_factory is None:
        @lru_cache(maxsize=1)
        def model_factory():
            return gemini_model(settings)

    app = FastAPI(title="LeaseQA", version="0.3.0")

    @app.exception_handler(LeaseError)
    async def lease_error(request: Request, error: LeaseError):
        return JSONResponse(
            status_code=error.status, content={"detail": {"code": error.code, "message": str(error)}},
        )

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/documents", response_model=DocumentInfo, status_code=201)
    async def upload(file: UploadFile = File(...), ocr: bool = False):
        limit = settings.max_pdf_mb * 1024 * 1024
        try:
            data = await file.read(limit + 1)
        finally:
            await file.close()
        if len(data) > limit:
            raise LeaseError(413, "file_too_large", f"The PDF exceeds {settings.max_pdf_mb} MB.")
        document_id = uuid4().hex
        pages, chunks = await asyncio.to_thread(parse_pdf, data, document_id, settings.max_pages, ocr)
        await asyncio.to_thread(retriever.index, document_id, chunks)
        return DocumentInfo(document_id=document_id, pages=pages, chunks=len(chunks))

    async def run(document_id, body, mode):
        try:
            async with asyncio.timeout(60):
                return await respond(model_factory, retriever, document_id, body, settings, mode, planner)
        except TimeoutError:
            raise LeaseError(504, "model_timeout", "Question processing timed out.") from None

    @app.post("/documents/{document_id}/ask", response_model=Answer)
    async def ask_endpoint(document_id: str, body: Conversation):
        return await run(document_id, body, "rag")

    @app.post("/documents/{document_id}/agent", response_model=AgentAnswer)
    async def agent_endpoint(document_id: str, body: Conversation):
        result = await run(document_id, body, "agent")
        return AgentAnswer.model_validate(result.model_dump())

    @app.delete("/documents/{document_id}", status_code=204)
    async def delete(document_id: str):
        retriever.delete(document_id)

    return app


app = create_app()

