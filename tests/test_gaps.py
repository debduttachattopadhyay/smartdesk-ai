"""Knowledge-gap logging, grouping and report access (no API keys)."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import app.agent.agent as agent_module
from app.agent.agent import SmartDeskAgent
from app.config import settings
from app.gap_page import render
from app.gaps import DAY, TRIAGE, GapLog, build_report
from app.main import SESSIONS, STATE, app
from app.rag.escalation import Decision, EscalationPolicy
from app.rag.retriever import RetrievalResult, RetrievedChunk
from tests.test_hitl import ScriptedLLM, call

CHUNKS = [RetrievedChunk("HR-001", "Leave", "HR", "c", dense_score=0.40),
          RetrievedChunk("IT-007", "Laptop refresh", "IT", "c", dense_score=0.46)]
NEAR_MISS = Decision(False, "medium", "Grader: Linux is not covered.")
OFF_TOPIC = Decision(False, "low", "Top similarity 0.14 is below threshold 0.3.")
NOW = 1_800_000_000.0


def result(q="q"):
    return RetrievalResult(query=q, chunks=CHUNKS, top_dense_score=0.46)


@pytest.fixture
def gaps(tmp_path):
    return GapLog(str(tmp_path / "gaps.db"))


def report(gaps, embed=None):
    return build_report(gaps.rows(7, NOW), 7, embed, 0.6)


def test_only_real_gaps_are_logged(gaps):
    gaps.record("answered", result(), Decision(True, "high", "ok", CHUNKS), "a", NOW)
    gaps.record("outage", result(), Decision(False, "high", "Grader error", error=True), "a", NOW)
    gaps.record("Linux laptop?", result(), NEAR_MISS, "a", NOW)
    assert [r["question"] for r in gaps.rows(7, NOW)] == ["Linux laptop?"]


def test_grader_failure_is_flagged_as_an_error():
    policy = EscalationPolicy(grader_enabled=False)
    policy.grader_enabled = True  # no grader model is set, so grading raises
    decision = policy.assess("q", result())
    assert not decision.answerable and decision.error


def test_team_comes_from_closest_entry_and_far_questions_go_to_triage(gaps):
    gaps.record("Linux laptop?", result(), NEAR_MISS, "a", NOW)
    gaps.record("Football?", result(), OFF_TOPIC, "a", NOW)
    by_question = {g["question"]: g for g in report(gaps)["gaps"]}
    assert by_question["Linux laptop?"]["team"] == "IT"
    assert by_question["Linux laptop?"]["nearest_entry"] == "IT-007 Laptop refresh"
    assert by_question["Football?"]["team"] == TRIAGE and by_question["Football?"]["nearest_entry"] is None
    assert by_question["Football?"]["reason"] == "No close match in the knowledge base."


def test_ranked_by_conversations_not_repeats(gaps):
    for _ in range(5):
        gaps.record("one person repeating", result(), NEAR_MISS, "a", NOW)
    for who in "bc":
        gaps.record("two people asking", result(), NEAR_MISS, who, NOW)
    first, second = report(gaps)["gaps"]
    assert (first["question"], first["conversations"]) == ("two people asking", 2)
    assert (second["conversations"], second["times_asked"]) == (1, 5)


def test_similar_wordings_are_grouped(gaps):
    for q in ("Linux laptop?", "linux laptop", "Ubuntu laptop?", "Sabbatical?"):
        gaps.record(q, result(), NEAR_MISS, q, NOW)
    embed = lambda texts: [[0.0, 1.0] if "sabbatical" in t else [1.0, 0.1 * ("ubuntu" in t)] for t in texts]
    grouped = report(gaps, embed)
    assert grouped["topics"] == 2 and grouped["gaps"][0]["conversations"] == 3
    assert report(gaps)["topics"] == 3  # no embeddings: case and punctuation only


def test_personal_details_are_removed(gaps):
    gaps.record("I'm carol@acme.example, call +1 (415) 555-0100 about 401k in 2026", result(), NEAR_MISS, "a", NOW)
    assert gaps.rows(7, NOW)[0]["question"] == "I'm [email], call [number] about 401k in 2026"


def test_old_rows_are_deleted_and_total_is_capped(gaps, monkeypatch):
    gaps.record("old", result(), NEAR_MISS, "a", NOW - 91 * DAY)
    gaps.record("last month", result(), NEAR_MISS, "a", NOW - 30 * DAY)
    gaps.record("new", result(), NEAR_MISS, "a", NOW)
    assert [r["question"] for r in gaps.rows(999, NOW)] == ["last month", "new"]
    assert [r["question"] for r in gaps.rows(7, NOW)] == ["new"]
    monkeypatch.setattr("app.gaps.MAX_ROWS", 2)
    gaps.record("newest", result(), NEAR_MISS, "a", NOW)
    assert [r["question"] for r in gaps.rows(999, NOW)] == ["new", "newest"]


def test_page_escapes_logged_text(gaps):
    gaps.record("<script>alert(1)</script>", result(), NEAR_MISS, "a", NOW)
    page = render(report(gaps))
    assert "<script>" not in page and "&lt;script&gt;" in page


@pytest.fixture
def chat_client(gaps, monkeypatch):
    class Retriever:
        def search(self, query):
            return result(query)

    class Policy:
        def assess(self, query, res):
            return NEAR_MISS

    monkeypatch.setattr(agent_module, "get_chat_model", lambda: ScriptedLLM(
        [call("search_knowledge_base", {"query": "Linux laptop?"}), AIMessage("I don't know.")]))
    monkeypatch.setitem(STATE, "gaps", gaps)
    monkeypatch.setitem(STATE, "agent", SmartDeskAgent(Retriever(), Policy(), None, gaps))
    monkeypatch.delitem(STATE, "embed", raising=False)
    SESSIONS.clear()
    return TestClient(app)


def ask(client):
    return client.post("/chat", json={"session_id": "browser-id", "message": "Linux?"}).json()["reply"]


def test_chat_logs_gap_and_report_is_open_unless_password_set(chat_client, gaps, monkeypatch):
    assert ask(chat_client) == "I don't know."
    assert "browser-id" not in str(gaps.rows(7))
    for path in ("/reports/gaps", "/reports/gaps.json"):
        monkeypatch.setattr(settings, "report_password", "")
        is_open = chat_client.get(path)
        assert is_open.status_code == 200 and "Linux laptop?" in is_open.text
        monkeypatch.setattr(settings, "report_password", "s3cret")
        assert chat_client.get(path).status_code == 401
        assert chat_client.get(path, auth=("x", "wrong")).status_code == 401
        ok = chat_client.get(path, auth=("x", "s3cret"))
        assert ok.status_code == 200 and "Linux laptop?" in ok.text


def test_report_survives_embedding_outage(chat_client, monkeypatch):
    def down(texts):
        raise RuntimeError("down")
    ask(chat_client)
    monkeypatch.setitem(STATE, "embed", down)
    monkeypatch.setattr(settings, "report_password", "s3cret")
    assert chat_client.get("/reports/gaps.json", auth=("x", "s3cret")).json()["topics"] == 1


def test_logging_failure_does_not_break_chat(chat_client, gaps, monkeypatch):
    def broken(*args):
        raise OSError("disk full")
    monkeypatch.setattr(gaps, "record", broken)
    assert ask(chat_client) == "I don't know."
