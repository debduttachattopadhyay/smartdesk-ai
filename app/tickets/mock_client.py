import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.tickets.models import Comment, Ticket, TicketDetail, TicketDraft

# Seed data makes the multi-ticket disambiguation path testable on day one.
SEED = [
    {"id": "SD-1001", "email": "alice@acme.example", "summary": "VPN disconnects every 10 minutes",
     "description": "GlobalProtect drops connection frequently when working from home.",
     "category": "IT", "priority": "high", "status": "In Progress", "created_at": "2026-12-01T09:12:00Z",
     "comments": [{"author": "IT Support (Ravi)", "created_at": "2026-12-02T10:00:00Z",
                   "body": "We pushed a new GlobalProtect profile. Please reboot and confirm."}]},
    {"id": "SD-1002", "email": "alice@acme.example", "summary": "Conference reimbursement over 90 days",
     "description": "I missed the 90-day Concur deadline for a conference in August.",
     "category": "HR", "priority": "medium", "status": "Open", "created_at": "2026-12-05T14:30:00Z",
     "comments": []},
    {"id": "SD-1003", "email": "bob@acme.example", "summary": "Second monitor request",
     "description": "Need a second monitor for home office.", "category": "IT", "priority": "low",
     "status": "Resolved", "created_at": "2026-11-20T08:00:00Z",
     "comments": [{"author": "IT Support (Mei)", "created_at": "2026-11-22T16:45:00Z",
                   "body": "Monitor shipped, tracking number sent to your email."}]},
]


class MockTicketClient:
    def __init__(self, path: str):
        self.path = Path(path)
        self._lock = threading.Lock()
        if not self.path.exists():
            self._save(SEED)

    def _load(self) -> list[dict]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, data: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def create_ticket(self, draft: TicketDraft) -> Ticket:
        with self._lock:
            return self._create(draft)

    def _create(self, draft: TicketDraft) -> Ticket:
        data = self._load()
        next_num = max((int(t["id"].split("-")[1]) for t in data), default=1000) + 1
        record = {
            "id": f"SD-{next_num}",
            **draft.model_dump(),
            "status": "Open",
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "comments": [],
        }
        data.append(record)
        self._save(data)
        return Ticket(**{k: v for k, v in record.items() if k not in ("description", "comments")})

    def list_tickets(self, email: str) -> list[Ticket]:
        email = email.strip().lower()
        return [
            Ticket(**{k: v for k, v in t.items() if k not in ("description", "comments")})
            for t in self._load()
            if t["email"] == email
        ]

    def get_ticket(self, ticket_id: str) -> TicketDetail | None:
        for t in self._load():
            if t["id"].lower() == ticket_id.strip().lower():
                return TicketDetail(**{**t, "comments": [Comment(**c) for c in t["comments"]]})
        return None
