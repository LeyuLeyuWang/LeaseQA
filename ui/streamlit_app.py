import os
from pathlib import Path

import httpx
import streamlit as st
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
MODES = {"RAG": ("ask", 70), "Agent": ("agent", 75)}


class ApiError(Exception):
    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


def api_request(method: str, path: str, timeout: int, **kwargs):
    base_url = os.environ.get("LEASEQA_API_URL") or dotenv_values(ROOT / ".env").get(
        "LEASEQA_API_URL", "http://127.0.0.1:8000",
    )
    try:
        response = httpx.request(method, f"{base_url.rstrip('/')}{path}", timeout=timeout, **kwargs)
        if response.is_error:
            detail = response.json().get("detail")
            if isinstance(detail, dict) and detail.get("message"):
                message = detail["message"]
            else:
                message = f"Request failed (HTTP {response.status_code}). Check the input and try again."
            raise ApiError(message, response.status_code)
        return None if response.status_code == 204 else response.json()
    except httpx.TimeoutException:
        raise ApiError("The backend request timed out. Try again.") from None
    except httpx.RequestError:
        raise ApiError("Cannot reach the API. Start FastAPI and check LEASEQA_API_URL.") from None
    except (ValueError, AttributeError):
        raise ApiError("The API returned an unreadable response.") from None


def remove_document(document_id):
    try:
        api_request("DELETE", f"/documents/{document_id}", 10)
    except ApiError as error:
        if error.status != 404:
            raise


def render_answer(response, mode):
    st.caption(f"{mode} · {response['status'].replace('_', ' ').title()}")
    if response["status"] == "ambiguous":
        st.warning("The available information is ambiguous or needs clarification.")
    elif response["status"] == "not_found":
        st.info("The available excerpts did not support an answer.")
    st.text(response["answer"])
    if response["citations"]:
        with st.expander("Contract citations"):
            for citation in response["citations"]:
                st.caption(f"PDF page {citation['page']} · {citation['chunk_id']}")
                st.text(citation["quote"])
    for item in response.get("calculations", []):
        result = item["result"]
        if item["tool"] == "add_calendar_days":
            st.text(f"Result date: {result['date']}")
        else:
            st.text(f"Total: {result['currency']} {result['total']}")
    if response.get("assumptions"):
        st.caption("Calculation assumptions")
        for assumption in response["assumptions"]:
            st.text(assumption)


def main():
    st.set_page_config(page_title="LeaseQA", page_icon="📄")
    st.title("Ask your rental agreement")
    state = st.session_state
    state.setdefault("document", None)
    state.setdefault("history", [])
    state.setdefault("pending_cleanup", [])

    with st.sidebar:
        st.header("LeaseQA v0.3")
        st.caption("Upload synthetic or redacted leases only. Questions, recent turns and excerpts may be sent to Gemini.")
        if st.button("Check backend"):
            try:
                api_request("GET", "/health", 5)
                st.success("Backend is reachable.")
            except ApiError as error:
                st.error(str(error))

        ocr = st.checkbox("Use local OCR for scanned pages")
        selected = st.file_uploader("Upload a sample PDF", type=["pdf"])
        if st.button("Process document", disabled=selected is None):
            try:
                with st.spinner("Indexing PDF..."):
                    info = api_request(
                        "POST", "/documents?ocr=true" if ocr else "/documents", 1600 if ocr else 180,
                        files={"file": (selected.name, selected.getvalue(), "application/pdf")},
                    )
                if state.document:
                    old_id = state.document["document_id"]
                    try:
                        remove_document(old_id)
                    except ApiError:
                        state.pending_cleanup.append(old_id)
                state.document = {**info, "name": selected.name}
                state.history = []
            except ApiError as error:
                st.error(str(error))

        if state.pending_cleanup:
            st.warning("A previous index could not be removed.")
            if st.button("Retry index cleanup"):
                for old_id in list(state.pending_cleanup):
                    try:
                        remove_document(old_id)
                        state.pending_cleanup.remove(old_id)
                    except ApiError as error:
                        st.error(str(error))
                if not state.pending_cleanup:
                    st.success("Previous indexes removed.")

        if state.document and st.button("Clear document"):
            try:
                remove_document(state.document["document_id"])
                state.document = None
                state.history = []
            except ApiError as error:
                st.error(str(error))

        if state.document:
            st.success("Ready")
            st.text(state.document["name"])
            st.caption(f"{state.document['pages']} pages · {state.document['chunks']} excerpts")

        mode = st.radio("Mode", tuple(MODES), horizontal=True)

    for question, answer, answer_mode in state.history:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            render_answer(answer, answer_mode)

    if not state.document:
        st.info("Process a text-based PDF to start asking questions.")
    question = st.chat_input(
        "Ask a question about your lease", max_chars=1000, disabled=not state.document,
    )
    if question and question.strip() and state.document:
        document_id = state.document["document_id"]
        endpoint, timeout = MODES[mode]
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Checking the lease..."):
                    answer = api_request(
                        "POST", f"/documents/{document_id}/{endpoint}", timeout,
                        json={"question": question, "history": [
                            {"question": q, "answer": response["answer"][:4000]}
                            for q, response, _ in state.history[-4:]
                        ]},
                    )
                state.history.append((question, answer, mode))
                render_answer(answer, mode)
            except ApiError as error:
                st.error("The document expired. Process the PDF again." if error.status == 404 else str(error))


if __name__ == "__main__":
    main()

