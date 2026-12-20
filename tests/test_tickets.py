import pytest
from pydantic import ValidationError

from app.tickets.mock_client import MockTicketClient
from app.tickets.models import TicketDraft


def test_invalid_email_rejected():
    with pytest.raises(ValidationError):
        TicketDraft(email="not-an-email", summary="Need help", description="Something broke badly", category="IT")


def test_create_and_lookup(tmp_path):
    client = MockTicketClient(str(tmp_path / "t.json"))
    t = client.create_ticket(TicketDraft(email="Carol@Acme.example", summary="Linux laptop",
                                         description="I need a Linux laptop for dev work", category="IT"))
    assert t.id == "SD-1004" and t.status == "Open"
    assert [x.id for x in client.list_tickets("carol@acme.example")] == ["SD-1004"]


def test_multiple_tickets_for_disambiguation(tmp_path):
    client = MockTicketClient(str(tmp_path / "t.json"))
    assert len(client.list_tickets("alice@acme.example")) == 2
    detail = client.get_ticket("SD-1001")
    assert detail.status == "In Progress" and detail.comments
