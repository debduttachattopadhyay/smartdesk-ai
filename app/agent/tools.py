import json
import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Literal

import httpx
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from pydantic import ValidationError

from app.gaps import GapLog
from app.rag.escalation import EscalationPolicy
from app.rag.retriever import HybridRetriever
from app.tickets.models import TicketClient, TicketDraft


log = logging.getLogger("uvicorn.error")


@dataclass
class Session:
    messages: list[BaseMessage] = field(default_factory=list)
    pending_ticket: TicketDraft | None = None
    last_sources: list[str] = field(default_factory=list)
    gap_key: str = field(default_factory=lambda: uuid.uuid4().hex)  # counts conversations; not the browser's session ID
    lock: threading.Lock = field(default_factory=threading.Lock)  # one request per session at a time


def build_tools(session: Session, retriever: HybridRetriever,
                policy: EscalationPolicy, tickets: TicketClient, gaps: GapLog | None = None):
    """Tools are built per request so they can close over the session."""

    @tool
    def search_knowledge_base(query: str) -> str:
        """Search the Acme IT & HR knowledge base. Use for ANY IT or HR policy / how-to question.
        Returns JSON with 'answerable' and, if answerable, the relevant chunks to cite."""
        result = retriever.search(query)
        decision = policy.assess(query, result)
        if not decision.answerable:
            session.last_sources = []
            if gaps:
                try:
                    gaps.record(query, result, decision, session.gap_key)
                except Exception:  # reporting must never break the chat
                    log.exception("Could not log a knowledge gap")
            return json.dumps({
                "answerable": False,
                "confidence": decision.confidence,
                "reason": decision.reason,
                "instruction": "Tell the employee you don't know and offer to file a ticket.",
            })
        session.last_sources = [c.id for c in decision.chunks]
        return json.dumps({
            "answerable": True,
            "confidence": decision.confidence,
            "chunks": [{"id": c.id, "title": c.title, "content": c.content} for c in decision.chunks],
        })

    @tool
    def draft_ticket(
        email: str,
        summary: str,
        description: str,
        category: Literal["IT", "HR"],
        priority: Literal["low", "medium", "high"] = "medium",
    ) -> str:
        """Prepare a support ticket draft for the employee to confirm. Does NOT submit it.
        Call only when email, summary, description and category are all known."""
        try:
            draft = TicketDraft(email=email, summary=summary, description=description,
                                category=category, priority=priority)
        except ValidationError as e:
            return "Draft rejected, ask the employee to fix: " + "; ".join(
                f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()
            )
        session.pending_ticket = draft
        return "Draft saved. A confirmation card is now shown to the employee; ask them to review and confirm."

    @tool
    def lookup_tickets(email: str) -> str:
        """List all support tickets raised by an employee, by their work email."""
        try:
            found = tickets.list_tickets(email)
        except httpx.HTTPError as e:
            return f"Ticketing system error: {e}. Apologise and ask them to try later."
        if not found:
            return f"No tickets found for {email}."
        lines = [f"{i}. {t.id} | {t.summary} | {t.status} | {t.category} | created {t.created_at[:10]}"
                 for i, t in enumerate(found, 1)]
        return f"{len(found)} ticket(s) for {email}:\n" + "\n".join(lines)

    @tool
    def get_ticket_details(ticket_id: str, email: str) -> str:
        """Get status, description and team comments for one ticket. Requires the employee's email
        so only their own tickets can be viewed."""
        try:
            t = tickets.get_ticket(ticket_id)
        except httpx.HTTPError as e:
            return f"Ticketing system error: {e}."
        if t is None or t.email.lower() != email.strip().lower():
            return f"No ticket {ticket_id} found for {email}."
        comments = "\n".join(f"- {c.author} ({c.created_at[:10]}): {c.body}" for c in t.comments) or "No comments yet."
        return (f"Ticket {t.id}: {t.summary}\nStatus: {t.status}\nCategory: {t.category} | "
                f"Priority: {t.priority}\nLink: {t.url or 'n/a'}\nDescription: {t.description}\n"
                f"Team comments:\n{comments}")

    return [search_knowledge_base, draft_ticket, lookup_tickets, get_ticket_details]
