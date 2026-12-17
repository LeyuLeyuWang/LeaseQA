import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.agent import ask_agent
from app.config import Settings
from app.errors import LeaseError
from app.main import create_app
from app.schemas import Chunk
from tests.fakes import ScriptedModel, call, final, fixed_plan

RENT = {"chunk_id": "p1-c1", "quote": "Monthly rent is $900."}
DEPOSIT = {"chunk_id": "p2-c1", "quote": "The security deposit is $900."}
NOTICE = {"chunk_id": "p4-c1", "quote": "The tenant must give 30 calendar days of written notice."}


@pytest.fixture
def indexed(retriever):
    retriever.index("one", [
        Chunk("one", cite["chunk_id"], page, cite["quote"])
        for page, cite in [(1, RENT), (2, DEPOSIT), (4, NOTICE)]
    ])
    retriever.index("two", [Chunk("two", "p1-c1", 1, "Monthly rent is $1300.")])
    return retriever


def run(indexed, steps, question="What does the lease say?", *, tool_limit=None):
    model = ScriptedModel(steps=steps)
    settings = Settings() if tool_limit is None else Settings(agent_tool_limit=tool_limit)
    result = asyncio.run(ask_agent(model, indexed, "one", question, 4, tool_limit=settings.agent_tool_limit))
    return result, model


def test_rent_and_document_isolation(indexed):
    result, model = run(indexed, [
        [call("search_lease", question="rent")], final("Monthly rent is $900.", citations=[RENT]),
    ])
    assert result.citations[0].page == 1
    tool_message = model.seen[1][-1]
    assert "$1300" not in tool_message.content
    assert "$900" in tool_message.content


@pytest.mark.parametrize("tool,args,citations,expected", [
    ("calculate_total_cost", {"amounts": ["900", "900"]}, [RENT, DEPOSIT], {"currency": "USD", "total": "1800.00"}),
    ("add_calendar_days", {"start_date": "2026-12-20", "days": 30}, [NOTICE], {"date": "2027-01-19"}),
])
def test_agent_uses_verified_results(indexed, tool, args, citations, expected):
    result, model = run(indexed, [
        [call("search_lease", question="rent deposit notice")], [call(tool, **args)],
        final("The result is 123456789.", citations=citations, assumptions=["Use the given inputs."],
              calculation_ids=["calculation-2"]),
    ], question="Using the lease, what are my costs or move-out date if I give notice on 2026-12-20?")
    assert result.calculations[0].result == expected
    assert "123456789" not in result.answer
    assert json.loads(model.seen[2][-1].content)["calculation_id"] == "calculation-2"


def test_missing_notice_does_not_imply_a_default(retriever):
    retriever.index("one", [Chunk("one", "p1-c1", 1, RENT["quote"])])
    result, _ = run(retriever, [
        [call("search_lease", question="move out notice")], final("A deadline is unavailable.", status="not_found"),
    ])
    assert result.status == "not_found"
    assert result.calculations == []


@pytest.mark.parametrize("name,args", [
    ("calculate_total_cost", {"amounts": ["-1"]}),
    ("add_calendar_days", {"start_date": "not a date", "days": 12}),
    ("search_lease", {"document_id": "two", "question": "rent"}),
])
def test_invalid_tool_args_are_counted_and_return_error(indexed, name, args):
    result, model = run(indexed, [[call(name, **args)], final("Please clarify the request.", status="ambiguous")])
    assert result.status == "ambiguous"
    assert model.seen[1][-1].status == "error"
    assert "$1300" not in model.seen[1][-1].content


def test_ninth_tool_call_does_not_execute_with_default_budget(indexed, monkeypatch):
    search = indexed.search
    calls = []

    def record(*args):
        calls.append(args)
        return search(*args)

    monkeypatch.setattr(indexed, "search", record)
    steps = [[call("search_lease", question=f"attempt {index}") for index in range(9)]]
    client = TestClient(create_app(Settings(), indexed, model_factory=lambda: ScriptedModel(steps=steps), planner=fixed_plan()))
    response = client.post("/documents/one/agent", json={"question": "Find the rent."})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "agent_step_limit"
    assert "8 tool attempts" in response.json()["detail"]["message"]
    assert len(calls) == 8


@pytest.mark.parametrize("tool_limit", [4, 8, 12])
def test_agent_can_answer_after_every_configured_tool_round(indexed, tool_limit):
    steps = [[call("search_lease", question=f"rent query {index}")] for index in range(tool_limit)]
    steps.append(final("Monthly rent is $900.", citations=[RENT]))
    result, model = run(indexed, steps, tool_limit=tool_limit)
    assert result.status == "answered"
    assert len(model.seen) == tool_limit + 1


def test_failed_attempts_count_towards_limit(indexed):
    steps = [[call("calculate_total_cost", amounts=["-1"])] for _ in range(5)]
    with pytest.raises(LeaseError) as error:
        run(indexed, steps, tool_limit=4)
    assert error.value.code == "agent_step_limit"


def test_agent_tool_limit_config(monkeypatch):
    monkeypatch.setenv("AGENT_TOOL_LIMIT", "12")
    assert Settings.load().agent_tool_limit == 12
    monkeypatch.setenv("AGENT_TOOL_LIMIT", "13")
    with pytest.raises(ValidationError):
        Settings.load()


def test_standalone_calculation_uses_explicit_user_inputs(indexed):
    steps = [
        [call("calculate_total_cost", amounts=["15", "35.25"])],
        final("Total", assumptions=["Sum the two supplied amounts."], calculation_ids=["calculation-1"]),
    ]
    result, _ = run(indexed, steps, question="What is $15 plus $35.25?")
    assert result.calculations[0].result["total"] == "50.25"
    with pytest.raises(LeaseError) as error:
        run(indexed, steps, question="What is my rent and deposit?")
    assert error.value.status == 502


@pytest.mark.parametrize("steps", [
    [final("Rent is $900.", citations=[RENT])],
    [[call("search_lease", question="rent")],
     final("Rent is $1300.", citations=[{"chunk_id": "p1-c1", "quote": "Monthly rent is $1300."}])],
    [[call("search_lease", question="rent")],
     final("Total is $900.", citations=[RENT], assumptions=["One month."], calculation_ids=["calculation-7"])],
])
def test_unverified_claims_are_rejected(indexed, steps):
    with pytest.raises(LeaseError) as error:
        run(indexed, steps)
    assert error.value.status == 502

