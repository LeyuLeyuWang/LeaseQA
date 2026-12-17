import re
from dataclasses import dataclass, replace
from collections import Counter
from rank_bm25 import BM25Plus
from threading import Lock

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from app.errors import LeaseError
from app.schemas import Chunk

EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_HEADING = re.compile(
    r"(?im)^[ \t]*(?:(?:section|article|clause)\s+(\d{1,3})\b(?!\.\d)"
    r"|(\d{1,3})[.)、](?!\d)|第\s*(\d+|[一二三四五六七八九十百零〇两]+)\s*条)"
)


def tokens(text):
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.casefold()) or [""]


def section_number(marker):
    label = next(value for value in marker.groups() if value)
    if label.isdecimal():
        return int(label)
    total = current = 0
    for char in label.translate(str.maketrans("〇两", "零二")):
        if char in "十百":
            total += (current or 1) * (10 if char == "十" else 100)
            current = 0
        else:
            current = "零一二三四五六七八九".index(char)
    return total + current


def build_sections(chunks):
    sections = {}
    active = None
    for chunk in chunks:
        start = 0
        for marker in _HEADING.finditer(chunk.text):
            prefix = chunk.text[start:marker.start()].strip()
            if active is not None and prefix:
                sections[active].append(replace(chunk, text=prefix))
            active = section_number(marker)
            sections.setdefault(active, [])
            start = marker.start()
        if active is not None and chunk.text[start:].strip():
            sections[active].append(replace(chunk, text=chunk.text[start:].strip()))
    return {number: parts for number, parts in sections.items() if parts}


@dataclass(frozen=True)
class LeaseIndex:
    vector_store: InMemoryVectorStore
    chunks: tuple[Chunk, ...]
    lexical: BM25Plus
    sections: dict[int, list[Chunk]]


class MiniLMEmbeddings(Embeddings):
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = SentenceTransformer(EMBEDDING, device="cpu")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class LeaseRetriever:
    def __init__(self, max_documents: int, embedding: Embeddings | None = None):
        self._max_documents = max_documents
        self._embedding = embedding
        self._use_reranker = embedding is None
        self._reranker = None
        self._indexes: dict[str, LeaseIndex] = {}
        self._pending: set[str] = set()
        self._lock = Lock()
        self._embedding_lock = Lock()

    def index(self, document_id: str, chunks: list[Chunk]):
        if not chunks or any(chunk.document_id != document_id for chunk in chunks):
            raise ValueError("Chunks must belong to the indexed document.")
        with self._lock:
            if document_id in self._indexes or document_id in self._pending:
                raise ValueError("Document is already indexed or being indexed.")
            if len(self._indexes) + len(self._pending) >= self._max_documents:
                raise LeaseError(503, "document_limit", "Document capacity reached. Clear a document and try again.")
            self._pending.add(document_id)
        try:
            with self._embedding_lock:
                if self._embedding is None:
                    self._embedding = MiniLMEmbeddings()
                store = InMemoryVectorStore(self._embedding)
                store.add_documents([
                    Document(id=c.chunk_id, page_content=c.text, metadata={"page": c.page})
                    for c in chunks
                ])
            with self._lock:
                self._indexes[document_id] = LeaseIndex(
                    store, tuple(chunks), BM25Plus([tokens(c.text) for c in chunks]), build_sections(chunks),
                )
                self._pending.remove(document_id)
        except Exception:
            with self._lock:
                self._pending.discard(document_id)
            raise LeaseError(503, "embedding_unavailable", "The document index could not be built.") from None

    def require_document(self, document_id: str) -> LeaseIndex:
        with self._lock:
            store = self._indexes.get(document_id)
        if store is None:
            raise LeaseError(404, "document_not_found", "Document not found. Upload the PDF again.")
        return store

    def search(self, document_id: str, question: str, k: int = 4) -> list[Chunk]:
        store = self.require_document(document_id)
        limit = min(len(store.chunks), max(k * 3, 12))
        if len(store.chunks) <= k:
            return list(store.chunks)
        lexical = self.keyword_matches(document_id, question, limit)
        try:
            with self._embedding_lock:
                dense = store.vector_store.similarity_search(question, k=limit)
                scores = Counter()
                for ranking in ([doc.id for doc in dense], [c.chunk_id for c in lexical]):
                    for rank, key in enumerate(ranking, 1):
                        scores[key] += 1 / (60 + rank)
                by_id = {c.chunk_id: c for c in store.chunks}
                candidates = [by_id[key] for key, _ in scores.most_common(limit)]
                if self._use_reranker and question.isascii():
                    if self._reranker is None:
                        from sentence_transformers import CrossEncoder
                        self._reranker = CrossEncoder(RERANKER, device="cpu", max_length=384)
                    predictions = self._reranker.predict([(question, c.text) for c in candidates])
                    candidates = sorted(candidates, key=dict(zip(candidates, predictions)).get, reverse=True)
                return candidates[:k]
        except Exception as error:
            raise LeaseError(503, "embedding_unavailable", "The document index could not be searched.") from error

    def keyword_matches(self, document_id: str, question: str, k: int) -> list[Chunk]:
        store = self.require_document(document_id)
        terms = set(tokens(question))
        scores = store.lexical.get_scores(sorted(terms))
        matches = sorted(zip(scores, store.chunks), key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in matches if terms.intersection(tokens(chunk.text))][:k]

    def delete(self, document_id: str):
        with self._lock:
            if self._indexes.pop(document_id, None) is not None:
                return
        raise LeaseError(404, "document_not_found", "Document not found. Upload the PDF again.")

