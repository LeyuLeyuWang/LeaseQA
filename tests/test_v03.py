import asyncio
import json
import shutil
from io import BytesIO

import pytest
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from app.agent import calculation_has_support
from app.ingestion import parse_pdf
from app.retrieval import build_sections
from app.schemas import Chunk, Conversation, Calculation
from app.workflow import plan_query
from tests.fakes import ScriptedModel


def test_index_tracks_long_sections_across_pages():
    chunks = [Chunk("d", str(i), i, text) for i, text in enumerate([
        "第十二条 费用", "A", "B", "C", "D", "E", "F\n第十三条 期限"
    ], 1)]
    sections = build_sections(chunks)
    assert len(sections[12]) == 7
    assert sections[12][-1].text == "F"
    assert sections[13][0].text == "第十三条 期限"


def test_planner_receives_latest_turn_and_structure():
    body = Conversation(question="Rephrase it", history=[{"question": "Clause 9?", "answer": "Water"}])
    model = ScriptedModel(draft=dict(intent="answer", standalone="Explain clause 9",
                                     sections=[9], queries=["water"], language="en"))
    plan = asyncio.run(plan_query(lambda: model, body, {9: []}))
    payload = json.loads(model.seen[0][-1].content)
    assert payload["history"] == body.model_dump()["history"]
    assert payload["latest_question"] == body.question
    assert payload["available_labels"] == plan.sections == [9]


def test_cannot_reuse_one_amount_twice():
    calculation = Calculation(tool="calculate_total_cost", result={"total": "200"})
    inputs = {"amounts": ["100", "100"]}
    assert not calculation_has_support(calculation, inputs, "Rent $100")
    assert calculation_has_support(calculation, inputs, "Rent $100, deposit $100")


@pytest.mark.skipif(not shutil.which("tesseract"), reason="Optional local OCR")
def test_image_only_pdf():
    image = Image.new("RGB", (1200, 300), "white")
    ImageDraw.Draw(image).text((60, 80), "Monthly rent is 950 dollars.", fill="black",
                               font=ImageFont.load_default(size=60))
    buf = BytesIO()
    canvas = Canvas(buf)
    canvas.drawImage(ImageReader(image), 20, 200, width=550, height=138)
    canvas.save()
    _, chunks = parse_pdf(buf.getvalue(), "ocr", 1, ocr=True)
    assert "950" in chunks[0].text


def test_scope_excludes_neighbor_even_on_same_page():
    from app.errors import LeaseError
    from app.qa import validate_answer
    from app.schemas import Draft

    chunk = Chunk("d", "p1-c1", 1, "1. Rent\n2. Deposit\n3. Utilities")
    sections = build_sections([chunk])
    allowed = sections[1] + sections[3]
    for text in ("Rent", "Utilities", "Deposit"):
        draft = Draft(status="answered", answer=text, citations=[{"chunk_id": chunk.chunk_id, "quote": text}])
        if text == "Deposit":
            with pytest.raises(LeaseError):
                validate_answer(draft, {chunk.chunk_id: chunk}, "d", fragments=allowed)
        else:
            validate_answer(draft, {chunk.chunk_id: chunk}, "d", fragments=allowed)
