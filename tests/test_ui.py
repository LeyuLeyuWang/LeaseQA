from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui.streamlit_app import ApiError, api_request

UI = Path(__file__).resolve().parents[1] / "ui" / "streamlit_app.py"
DOC = {"document_id": "one", "name": "example.pdf", "pages": 6, "chunks": 6}


def button(at, label):
    return next(widget for widget in at.button if widget.label == label)


def test_chat_mode_citations_clear_and_rerun(monkeypatch):
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, url))
        if method == "DELETE":
            return httpx.Response(204)
        result = {
            "status": "answered", "answer": "Monthly rent is $900.",
            "citations": [{"page": 1, "chunk_id": "p1-c1", "quote": "Monthly rent is $900."}],
        }
        if url.endswith("/agent"):
            result.update(assumptions=["One month."], calculations=[
                {"tool": "calculate_total_cost", "result": {"currency": "USD", "total": "900.00"}},
            ])
        return httpx.Response(200, json=result)

    monkeypatch.setattr(httpx, "request", request)
    at = AppTest.from_file(UI).run()
    assert not at.exception
    assert at.chat_input[0].disabled
    assert calls == []
    at.session_state["document"] = DOC
    at.run()
    at.chat_input[0].set_value("Rent?").run()
    assert calls[-1][1].endswith("/documents/one/ask")
    assert any("PDF page 1" in caption.value for caption in at.caption)
    at.radio[0].set_value("Agent").run()
    assert len(calls) == 1
    at.chat_input[0].set_value("Total?").run()
    assert calls[-1][1].endswith("/documents/one/agent")
    assert any("USD 900.00" in value.value for value in at.text)
    assert any("One month." in value.value for value in at.text)
    button(at, "Clear document").click().run()
    assert calls[-1][0] == "DELETE"
    assert at.session_state["history"] == []
    assert at.chat_input[0].disabled


def test_replaced_document_and_failed_upload(monkeypatch):
    from types import SimpleNamespace
    import streamlit as st

    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: SimpleNamespace(
        name="new.pdf", getvalue=lambda: b"%PDF-",
    ))
    calls = []
    upload_fails = True
    delete_fails = True

    def request(method, url, **kwargs):
        calls.append((method, url))
        if method == "POST":
            assert kwargs["files"]["file"] == ("new.pdf", b"%PDF-", "application/pdf")
            if upload_fails:
                return httpx.Response(422, json={"detail": {"message": "Invalid PDF."}})
            return httpx.Response(201, json={"document_id": "two", "pages": 2, "chunks": 3})
        if delete_fails:
            return httpx.Response(503, json={"detail": {"message": "Retry delete."}})
        return httpx.Response(204)

    monkeypatch.setattr(httpx, "request", request)
    at = AppTest.from_file(UI).run()
    at.session_state["document"] = DOC
    at.session_state["history"] = []
    button(at, "Process document").click().run()
    assert at.session_state["document"]["document_id"] == "one"
    assert at.error[0].value == "Invalid PDF."
    upload_fails = False
    button(at, "Process document").click().run()
    assert at.session_state["document"]["document_id"] == "two"
    assert at.session_state["pending_cleanup"] == ["one"]
    delete_fails = False
    button(at, "Retry index cleanup").click().run()
    assert at.session_state["pending_cleanup"] == []
    assert len(calls) == 4


@pytest.mark.parametrize("failure,message", [
    (httpx.ConnectError("offline"), "Start FastAPI"),
    (httpx.ReadTimeout("too long"), "timed out"),
])
def test_connection_messages(monkeypatch, failure, message):
    def request(*args, **kwargs):
        raise failure

    monkeypatch.setattr(httpx, "request", request)
    with pytest.raises(ApiError, match=message):
        api_request("GET", "/health", 5)

