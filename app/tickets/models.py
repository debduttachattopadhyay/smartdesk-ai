import re
from typing import Literal, Protocol

from pydantic import BaseModel, Field, field_validator

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class TicketDraft(BaseModel):
    email: str
    summary: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=10, max_length=4000)
    category: Literal["IT", "HR"]
    priority: Literal["low", "medium", "high"] = "medium"

    @field_validator("email")
    @classmethod
    def _valid_email(cls, v: str) -> str:
        v = v.strip().lower()
        if not EMAIL_RE.match(v):
            raise ValueError(f"'{v}' is not a valid email address")
        return v


class Comment(BaseModel):
    author: str
    body: str
    created_at: str


class Ticket(BaseModel):
    id: str
    url: str | None = None
    email: str
    summary: str
    category: str
    priority: str
    status: str
    created_at: str


class TicketDetail(Ticket):
    description: str
    comments: list[Comment] = []


class TicketClient(Protocol):
    def create_ticket(self, draft: TicketDraft) -> Ticket: ...
    def list_tickets(self, email: str) -> list[Ticket]: ...
    def get_ticket(self, ticket_id: str) -> TicketDetail | None: ...
