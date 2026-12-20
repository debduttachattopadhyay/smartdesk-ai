"""The human-in-the-loop gate, tested over HTTP with a scripted LLM (no API keys)."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import app.agent.agent as agent_module
from app.agent.agent import SmartDeskAgent
from app.main import SESSIONS, STATE, app
from app.tickets.mock_client import MockTicketClient

DRAFT = {"email": "carol@acme.example", "summary": "Linux laptop request",
         "description": "I need Ubuntu for machine learning work", "category": "IT"}


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "c1"}])


@pytest.fixture
def setup(tmp_path, monkeypatch):
    def _setup(*replies):
        monkeypatch.setattr(agent_module, "get_chat_model", lambda: ScriptedLLM(replies))
        tickets = MockTicketClient(str(tmp_path / "t.json"))
        SESSIONS.clear()
        STATE["agent"] = SmartDeskAgent(None, None, tickets)
        return TestClient(app), tickets  # no `with`: skips the lifespan that needs API keys
    return _setup


def say(client, message):
    return client.post("/chat", json={"session_id": "s", "message": message}).json()


def confirm(client, approve):
    return client.post("/tickets/confirm", json={"session_id": "s", "approve": approve}).json()


def test_draft_is_not_submitted_until_confirmed_and_only_once(setup):
    client, tickets = setup(call("draft_ticket", DRAFT), AIMessage("Please review."))
    assert say(client, "file it")["pending_ticket"]["email"] == "carol@acme.example"
    assert tickets.list_tickets("carol@acme.example") == []

    assert confirm(client, True)["ticket"]["id"] == "SD-1004"
    assert confirm(client, True)["ticket"] is None
    assert len(tickets.list_tickets("carol@acme.example")) == 1


def test_cancel_and_typed_no_discard_draft(setup):
    client, tickets = setup(call("draft_ticket", DRAFT), AIMessage("Review."),
                            call("draft_ticket", DRAFT), AIMessage("Review."))
    say(client, "file it")
    assert confirm(client, False)["ticket"] is None
    say(client, "file it")
    assert "discarded" in say(client, "no")["reply"]
    assert tickets.list_tickets("carol@acme.example") == []


def test_cannot_read_someone_elses_ticket(setup):
    client, _ = setup(call("get_ticket_details", {"ticket_id": "SD-1003", "email": "alice@acme.example"}),
                      AIMessage("Not found."))
    say(client, "status of SD-1003")
    tool_output = SESSIONS["s"].messages[2].content
    assert tool_output == "No ticket SD-1003 found for alice@acme.example."


def test_llm_failure_leaves_history_clean(setup):
    client, _ = setup(RuntimeError("down"), AIMessage("Hello"))
    assert "try again" in say(client, "hi")["reply"]
    assert SESSIONS["s"].messages == []
    assert say(client, "hi")["reply"] == "Hello"
