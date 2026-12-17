import argparse
import asyncio
import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

from app.workflow import respond, plan_query
from app.schemas import Conversation
from app.config import Settings
from app.errors import LeaseError
from app.ingestion import parse_pdf
from app.qa import gemini_model
from app.retrieval import EMBEDDING, LeaseRetriever

ROOT = Path(__file__).resolve().parents[1]


def fixture_model(case, mode):
    from tests.fakes import ScriptedModel, call, final

    citations = case["fixture"]
    answer = " ".join(citation["quote"] for citation in citations) or "The excerpts do not establish this."
    if mode == "rag":
        return ScriptedModel(draft={"status": case["status"], "answer": answer, "citations": citations})
    steps = [[call("search_lease", question=case["question"])]]
    options = {}
    if "tool" in case:
        steps.append([call(case["tool"]["name"], **case["tool"]["args"])])
        options = {"assumptions": [case["assumption"]], "calculation_ids": ["calculation-2"]}
    steps.append(final(answer, status=case["status"], citations=citations, **options))
    return ScriptedModel(steps=steps)


def score_answer(case, answer):
    expected_pages = set(case["pages"])
    cited_pages = {citation.page for citation in answer.citations}
    text = answer.answer.replace(",", "")
    reasons = []
    if answer.status != case["status"]:
        reasons.append(f"Expected status {case['status']}, got {answer.status}.")
    if not all(re.search(pattern, text, re.IGNORECASE) for pattern in case["expected"]):
        reasons.append("Expected answer facts missing.")
    if expected_pages and not expected_pages.issubset(cited_pages):
        reasons.append(f"Expected referenced pages {sorted(expected_pages)}, got {sorted(cited_pages)}.")
    if "tool" in case:
        if not getattr(answer, "assumptions", []):
            reasons.append("Expected a calculation assumption.")
        if not any(
            item.tool == case["tool"]["name"] and item.result == case["tool"]["result"]
            for item in getattr(answer, "calculations", [])
        ):
            reasons.append("Expected a verified calculation.")
    return reasons


async def evaluate(args):
    from tests.fakes import fixed_plan
    specs = json.loads((ROOT / "evals" / "cases.json").read_text(encoding="utf-8"))
    document_id = "synthetic-eval"
    _, chunks = parse_pdf((ROOT / "samples" / "synthetic_lease.pdf").read_bytes(), document_id, 50)
    settings = Settings.load()
    model = gemini_model(settings) if args.live else None
    retriever = LeaseRetriever(1)
    retriever.index(document_id, chunks)
    counts = Counter()
    rows = []
    for mode, cases in specs.items():
        for case in cases[:1] if args.smoke else cases:
            generator = model if args.live else fixture_model(case, mode)
            category = f"{mode}_abstention" if case["status"] == "not_found" else f"{mode}_facts"
            counts[category + "_trials"] += 1
            matches = retriever.search(document_id, case["question"], 4) if mode == "rag" else []
            if mode == "rag" and case["status"] == "answered":
                counts["recall_trials"] += 1
                counts["recall_hits"] += bool(set(case["pages"]) & {c.page for c in matches})
            started = perf_counter()
            row = {"id": case["id"], "mode": mode}
            try:
                answer = await respond(
                    lambda: generator, retriever, document_id, Conversation(question=case["question"]),
                    settings, mode, plan_query if args.live else fixed_plan(),
                )
                row["failures"] = score_answer(case, answer)
                counts["verified_quotes"] += sum(
                    any(c.page == citation.page and c.chunk_id == citation.chunk_id
                        and citation.quote in " ".join(c.text.split()) for c in chunks)
                    for citation in answer.citations
                )
                counts["emitted_quotes"] += len(answer.citations)
                counts[category + "_passed"] += not row["failures"]
                row.update(status=answer.status, cited_pages=sorted({c.page for c in answer.citations}))
            except LeaseError as error:
                row["failures"] = [error.code]
            row["elapsed_ms"] = round((perf_counter() - started) * 1000, 1)
            rows.append(row)

    def ratio(numerator, denominator):
        return {"passed": counts[numerator], "total": counts[denominator]}

    def average(mode):
        values = [row["elapsed_ms"] for row in rows if row["mode"] == mode]
        return round(sum(values) / len(values), 1) if values else None

    report = {
        "generation": "Gemini" if args.live else "scripted fixtures",
        "embedding": EMBEDDING,
        "recall_at_4_answerable_rag": ratio("recall_hits", "recall_trials"),
        "rag_factual_and_conflict_correctness": ratio("rag_facts_passed", "rag_facts_trials"),
        "rag_abstention_correctness": ratio("rag_abstention_passed", "rag_abstention_trials"),
        "agent_factual_and_calculation_correctness": ratio("agent_facts_passed", "agent_facts_trials"),
        "agent_abstention_correctness": ratio("agent_abstention_passed", "agent_abstention_trials"),
        "returned_quote_validation": ratio("verified_quotes", "emitted_quotes"),
        "invalid_output_cases": sum("invalid_model_output" in row["failures"] for row in rows),
        "mean_rag_runtime_ms": average("rag"),
        "mean_agent_runtime_ms": average("agent"),
        "cases": rows,
    }
    print(json.dumps(report, indent=2))
    return 1 if any(row["failures"] for row in rows) else 0


def main():
    parser = argparse.ArgumentParser(description="Evaluate LeaseQA against the synthetic lease.")
    parser.add_argument("--live", action="store_true", help="Opt in to real Gemini calls.")
    parser.add_argument("--smoke", action="store_true", help="Run one question per endpoint.")
    args = parser.parse_args()
    try:
        raise SystemExit(asyncio.run(evaluate(args)))
    except LeaseError as error:
        parser.exit(status=1, message=f"{error.code}: {error}\n")


if __name__ == "__main__":
    main()

