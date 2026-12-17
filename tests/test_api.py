import json

import pytest
from fastapi.testclient import TestClient
from google.genai.errors import ClientError
from langchain_core.runnables import RunnableLambda

from app.config import Settings
from app.main import create_app
from app.schemas import Chunk
from tests.fakes import ScriptedModel, fixed_plan


def upload(client, data):
    return client.post("/documents", files={"file": ("lease.pdf", data, "application/pdf")})


def test_upload_ask_delete(sample, retriever):
    model = ScriptedModel(draft={
        "status": "answered", "answer": "Monthly rent is $900.",
        "citations": [{"chunk_id": "p1-c1", "quote": "Monthly rent is $900."}],
    })
    with TestClient(create_app(retriever=retriever, model_factory=lambda: model, planner=fixed_plan())) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = upload(client, sample)
        assert response.status_code == 201
        assert response.json()["pages"] == response.json()["chunks"] == 6
        path = "/documents/" + response.json()["document_id"]
        answer = client.post(path + "/ask", json={"question": "What is the monthly rent?"})
        assert answer.status_code == 200
        assert answer.json()["citations"][0]["page"] == 1
        assert client.delete(path).status_code == 204
        assert client.post(path + "/ask", json={"question": "What is the rent?"}).status_code == 404
        assert client.post(path + "/agent", json={"question": "What is the rent?"}).status_code == 404


@pytest.mark.parametrize("failure,expected", [(TimeoutError(), 504), (ValueError(), 502)])
def test_generation_errors(sample, retriever, failure, expected):
    model = ScriptedModel(fail=failure)
    with TestClient(create_app(retriever=retriever, model_factory=lambda: model, planner=fixed_plan())) as client:
        doc = upload(client, sample).json()["document_id"]
        assert client.post(f"/documents/{doc}/ask", json={"question": "Rent?"}).status_code == expected


@pytest.mark.parametrize("status,expected", [(401, 503), (429, 503), (408, 504), (400, 502)])
def test_wrapped_gemini_errors(sample, retriever, status, expected):
    try:
        try:
            raise ClientError(status, {"error": {"message": "Provider error details"}})
        except ClientError as error:
            raise ValueError("Wrapped provider error") from error
    except ValueError as failure:
        model = ScriptedModel(fail=failure)
    with TestClient(create_app(retriever=retriever, model_factory=lambda: model, planner=fixed_plan())) as client:
        doc = upload(client, sample).json()["document_id"]
        response = client.post(f"/documents/{doc}/ask", json={"question": "Rent?"})
        assert response.status_code == expected
        assert "Provider error details" not in response.text


def test_bad_input_and_missing_model(sample, retriever):
    with TestClient(create_app(Settings(max_pdf_mb=1), retriever)) as client:
        assert upload(client, b"other").status_code == 422
        assert upload(client, b"X" * (1024 * 1024 + 1)).status_code == 413
        doc = upload(client, sample).json()["document_id"]
        assert client.post(f"/documents/{doc}/ask", json={"question": " "}).status_code == 422
        assert client.post(f"/documents/{doc}/ask", json={"question": "a" * 1001}).status_code == 422
        assert client.post(f"/documents/{doc}/ask", json={"question": "Rent?"}).status_code == 503
    with TestClient(create_app(Settings(max_pages=1), retriever)) as client:
        assert upload(client, sample).json()["detail"]["code"] == "page_limit"


def test_rag_recovers_address_after_vector_search_misses(retriever, monkeypatch):
    address = Chunk("one", "p1-c1", 1, "Property address: 100 Example Lane.")
    irrelevant = Chunk("one", "p1-c2", 1, "Keep the house clean.")
    retriever.index("one", [address, irrelevant])
    monkeypatch.setattr(retriever, "search", lambda *args: [irrelevant])
    seen = []

    class EvidenceModel:
        def with_structured_output(self, schema):
            def respond(messages):
                excerpts = json.loads(messages[-1].content)["lease_excerpts"]
                seen.append([excerpt["chunk_id"] for excerpt in excerpts])
                if address.chunk_id in seen[-1]:
                    return schema(status="answered", answer="100 Example Lane.", citations=[
                        {"chunk_id": address.chunk_id, "quote": address.text},
                    ])
                return schema(status="not_found", answer="No address found.", citations=[])

            return RunnableLambda(respond)

    with TestClient(create_app(Settings(top_k=1), retriever, EvidenceModel, fixed_plan())) as client:
        answer = client.post("/documents/one/ask", json={"question": "What is the address of the house?"})
        assert answer.status_code == 200
        assert answer.json()["citations"][0]["chunk_id"] == "p1-c1"
        assert seen == [["p1-c2"], ["p1-c1"]]


def test_rag_looks_up_numbered_clauses_and_counts_distinct_labels(retriever, monkeypatch):
    headings = [
        Chunk("one", "p1-c1", 1, "1. Rent\n2. Utilities\n3. Parking"),
        Chunk("one", "p1-c2", 1, "3. Parking\n4. Guest access"),
    ]
    retriever.index("one", headings)
    def unexpected_vector_search(*args):
        pytest.fail("A recognized clause reference should use its local heading index.")

    monkeypatch.setattr(retriever, "search", unexpected_vector_search)
    model = ScriptedModel(draft={"status": "answered", "answer": "Guest access.", "citations": [
        {"chunk_id": "p1-c2", "quote": "4. Guest access"},
    ]})
    plans = iter([fixed_plan("count"), fixed_plan("count", language="zh")] + [fixed_plan(sections=[4])] * 5)

    async def planner(*args):
        return await next(plans)(*args)

    with TestClient(create_app(Settings(top_k=1), retriever, lambda: model, planner)) as client:
        count = client.post("/documents/one/ask", json={"question": "How many rules are in the contract?"})
        assert count.status_code == 200
        assert "4 distinct numbered clause labels" in count.json()["answer"]
        count_zh = client.post("/documents/one/ask", json={"question": "这个合同里有多少条款"})
        assert count_zh.status_code == 200
        assert "4 个不同的编号条款" in count_zh.json()["answer"]
        assert not model.seen
        for question in (
            "What is the 4th rule in the contract?",
            "What is the fourth rule in the contract?",
            "what is the forth rule in the contract",
            "第四条规则是什么",
            "第４条讲什么？",
        ):
            result = client.post("/documents/one/ask", json={"question": question})
            assert result.status_code == 200
            assert result.json()["citations"][0]["chunk_id"] == "p1-c2"
            assert json.loads(model.seen[-1][-1].content)["matched_clause_number"] == 4


@pytest.mark.parametrize("question", [
    "tell me what them is in a simple sentence from 1th to 6th",
    "tell me what they say in a simple sentence from 1 to 6",
    "Summarize clauses 1–6.",
    "Explain the first through sixth rules.",
    "从第一条到第六条，每条用一句话概括",
])
def test_rag_summarizes_every_clause_in_a_range(retriever, question):
    retriever.index("one", [
        Chunk("one", "p1-c1", 1, "1. First topic.\n2. Second topic.\n3. Third topic."),
        Chunk("one", "p2-c1", 2, "4. Fourth topic.\n5. Fifth topic.\n6. Sixth topic.\n7. Excluded topic."),
    ])

    class RangeModel:
        def with_structured_output(self, schema):
            def respond(messages):
                payload = json.loads(messages[-1].content)
                sections = payload["numbered_clauses"]
                assert [item["number"] for item in sections] == list(range(1, 7))
                summaries = []
                for section in reversed(sections):
                    fragment, = section["excerpts"]
                    number = section["number"]
                    assert fragment["text"].startswith(f"{number}. ")
                    assert "\n" not in fragment["text"]
                    summaries.append({
                        "number": number,
                        "summary": f"This is topic number {number}.",
                        "citation": {"chunk_id": fragment["chunk_id"], "quote": fragment["text"]},
                    })
                return schema.model_validate({"summaries": summaries})

            return RunnableLambda(respond)

    with TestClient(create_app(retriever=retriever, model_factory=RangeModel, planner=fixed_plan("summarize_each", range(1, 7)))) as client:
        result = client.post("/documents/one/ask", json={"question": question})
        assert result.status_code == 200
        assert result.json()["answer"].splitlines() == [f"{n}. This is topic number {n}." for n in range(1, 7)]
        assert [c["page"] for c in result.json()["citations"]] == [1, 1, 1, 2, 2, 2]


def test_rag_range_lists_missing_clause_numbers(retriever):
    retriever.index("one", [Chunk("one", "p1-c1", 1, "1. Rent.\n3. Parking.")])
    with TestClient(create_app(Settings(), retriever, planner=fixed_plan("summarize_each", range(1, 4)))) as client:
        result = client.post("/documents/one/ask", json={"question": "Summarize clauses 1 to 3."})
        assert result.status_code == 200
        assert result.json()["status"] == "not_found"
        assert result.json()["answer"].endswith(": 2.")

