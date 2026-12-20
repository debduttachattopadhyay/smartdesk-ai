from app.config import settings
from app.rag.escalation import EscalationPolicy
from app.rag.retriever import RetrievalResult, RetrievedChunk


def _result(score: float, n: int = 1) -> RetrievalResult:
    chunks = [RetrievedChunk(id=f"IT-00{i}", title="t", category="IT", content="c", dense_score=score)
              for i in range(n)]
    return RetrievalResult(query="q", chunks=chunks, top_dense_score=score)


def test_no_chunks_escalates():
    d = EscalationPolicy(grader_enabled=False).assess("q", RetrievalResult(query="q"))
    assert not d.answerable and d.confidence == "none"


def test_low_score_escalates():
    d = EscalationPolicy(grader_enabled=False).assess("q", _result(settings.low_threshold - 0.05))
    assert not d.answerable and d.confidence == "low"


def test_medium_and_high_confidence():
    p = EscalationPolicy(grader_enabled=False)
    assert p.assess("q", _result(settings.low_threshold + 0.01)).confidence == "medium"
    assert p.assess("q", _result(settings.high_threshold + 0.01)).confidence == "high"
