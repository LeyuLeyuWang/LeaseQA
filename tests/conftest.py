from pathlib import Path

import pytest

from app.retrieval import LeaseRetriever
from tests.fakes import DeterministicEmbeddings

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "synthetic_lease.pdf"


@pytest.fixture
def sample():
    return SAMPLE.read_bytes()


@pytest.fixture
def retriever():
    return LeaseRetriever(10, DeterministicEmbeddings())

