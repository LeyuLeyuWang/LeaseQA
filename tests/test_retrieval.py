import pytest

from app.errors import LeaseError
from app.retrieval import LeaseRetriever
from app.schemas import Chunk
from tests.fakes import DeterministicEmbeddings


def test_isolation_capacity_and_delete():
    retriever = LeaseRetriever(2, DeterministicEmbeddings())
    retriever.index("a", [Chunk("a", "p1-c1", 1, "Rent is $900.")])
    retriever.index("b", [Chunk("b", "p1-c1", 1, "Rent is $1700.")])
    assert [c.text for c in retriever.search("a", "Rent")] == ["Rent is $900."]
    assert [c.text for c in retriever.search("b", "Rent")] == ["Rent is $1700."]
    with pytest.raises(LeaseError) as error:
        retriever.index("c", [Chunk("c", "p1-c1", 1, "Rent is $400.")])
    assert error.value.status == 503
    retriever.delete("a")
    with pytest.raises(LeaseError) as error:
        retriever.search("a", "Rent")
    assert error.value.status == 404
    retriever.index("c", [Chunk("c", "p1-c1", 1, "Rent is $400.")])


def test_failed_index_releases_capacity():
    class BrokenOnce(DeterministicEmbeddings):
        broken = True

        def embed_documents(self, texts):
            if self.broken:
                self.broken = False
                raise RuntimeError("model unavailable")
            return super().embed_documents(texts)

    retriever = LeaseRetriever(1, BrokenOnce())
    with pytest.raises(LeaseError):
        retriever.index("a", [Chunk("a", "p1-c1", 1, "Rent")])
    with pytest.raises(LeaseError) as error:
        retriever.require_document("a")
    assert error.value.status == 404
    retriever.index("b", [Chunk("b", "p1-c1", 1, "Rent")])

