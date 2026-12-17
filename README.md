# LeaseQA

[![Tests](https://github.com/LeyuLeyuWang/LeaseQA/actions/workflows/test.yml/badge.svg)](https://github.com/LeyuLeyuWang/LeaseQA/actions/workflows/test.yml)

Ask questions about a rental agreement, check the original wording on the cited PDF page, and calculate costs from the terms you find. LeaseQA runs locally with a Streamlit interface and a FastAPI backend. Google Gemini handles question planning and answer generation.

## Try the sample lease

Upload the [synthetic lease](samples/synthetic_lease.pdf), click **Process document**, and try these questions.

| Mode | Question | Expected result |
| --- | --- | --- |
| RAG | What is the monthly rent? | $900, page 1 |
| Agent | What is one month's rent plus the security deposit? | $900 + $900 = $1,800, pages 1 and 2 |
| RAG | How many nights per month can guests stay? | Flags conflicting terms on page 6 |
| RAG | How many pets can I keep? | Reports insufficient evidence |

## How it works

1. **Read the PDF.** pypdf extracts text by page. For scans, enable local Tesseract OCR. The index tracks numbered clauses across page breaks and stores chunks of up to 800 characters with a target overlap of 120.
2. **Resolve the question.** Gemini uses up to four recent turns to interpret follow-ups. Both modes share a structured plan for clause lookup, counting, summaries, and clarification. Conversation history supplies context only.
3. **Find evidence.** Retrieval-augmented generation (RAG) combines multilingual MiniLM embeddings and BM25Plus keyword rankings through reciprocal rank fusion. An English cross-encoder reranks ASCII queries. Each query returns up to four chunks by default.
4. **Choose tools when needed.** The LangChain agent can search repeatedly, add dollar amounts, and count calendar days. The backend checks calculation inputs against the question and quoted evidence. Gemini also reviews their meaning.
5. **Check citations.** Pydantic validates response structure. The backend checks each quote against its source and attaches the PDF page number. A matching quote alone cannot establish that every conclusion is correct.

## Evaluation

**Page-level Recall@4 was 96.9% (157/162)** on a [synthetic retrieval benchmark](evals/retrieval_results.json). We tested 54 English and Chinese questions against three lease variants with different values and page orders. Each page contained one chunk. A hit means the expected page appeared in the first four results. This benchmark measures retrieval only and excludes PDF parsing, query planning, and answer generation.

The [16-case regression suite](evals/fixture_results.json) uses real embeddings and scripted model responses to test facts, conflicts, abstentions, and calculations. The [live conversation log](evals/conversation_results.txt) shows two runs with Gemini, including failures and follow-up questions.

## Quick start

Use Python 3.11 or 3.12. Run these commands from the repository root.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell users should activate with .\.venv\Scripts\Activate.ps1 instead
python -m pip install -e ".[dev]"
```

For the tested Windows Python 3.11 dependency versions, use `python -m pip install -c requirements.lock -e ".[dev]"`.

Copy [.env.example](.env.example) to `.env`. Set `GOOGLE_API_KEY` and `GEMINI_MODEL` to a valid key and an available Gemini model that supports structured output and tool calling. Keep the key out of version control.

**Privacy:** Use synthetic or redacted leases. Questions, recent conversation turns, and selected excerpts may be sent to Gemini. Each question can trigger several model calls. Review [Gemini API pricing and data use](https://ai.google.dev/gemini-api/docs/pricing) before use.

Start each service in a separate terminal with the virtual environment activated.

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
python -m streamlit run ui/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open [LeaseQA](http://127.0.0.1:8501) or the [interactive API docs](http://127.0.0.1:8000/docs). The first upload and first reranked search may download model weights. For OCR, install Tesseract with English and Simplified Chinese language data (`eng` and `chi_sim`) and add it to PATH.

### Docker Compose

With Docker running and the same environment variables configured, run `docker compose up --build` to start both services on the same ports. Stop any local instances first.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Check backend availability |
| POST | `/documents` | Upload a PDF as multipart field `file`. Append `?ocr=true` to enable OCR |
| POST | `/documents/{document_id}/ask` | Ask a RAG question |
| POST | `/documents/{document_id}/agent` | Ask a question with tool access |
| DELETE | `/documents/{document_id}` | Remove the in-memory index |

Both question endpoints accept the same JSON body. Omit `history` for a new conversation.

```json
{
  "question": "When is it due?",
  "history": [{"question": "What is the monthly rent?", "answer": "$900."}]
}
```

## Reproduce the tests

```bash
python -m pytest -q
python -m evals.retrieval
python -m evals.run_eval
```

Pytest runs without a Gemini key. The retrieval and regression benchmarks use local models. The following commands make live Gemini calls using synthetic data. The conversation test also requires the backend to be running.

```bash
python -m evals.run_eval --live --smoke
python -m evals.run_eval --live
python -m evals.conversation
```

## Limits

- Indexes live in memory. Use one API worker and re-upload documents after restarting. Default capacity is 10 documents, 10 MB and 50 pages per PDF.
- Clause counts depend on continuous numbering. Nested lists, repeated numbering in addenda, and OCR errors can distort section boundaries.
- Questions have a 60-second deadline. The agent allows eight tool attempts by default. Set `AGENT_TOOL_LIMIT` from 4 to 12 to adjust it.
- Verify important terms in the original lease. Calendar arithmetic does not account for legal notice rules.
