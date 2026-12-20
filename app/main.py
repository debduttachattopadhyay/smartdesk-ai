import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.agent.agent import SmartDeskAgent
from app.agent.tools import Session
from app.config import settings
from app.llm import active_model, active_provider
from app.rag.escalation import EscalationPolicy
from app.rag.retriever import HybridRetriever
from app.tickets import get_ticket_client
from app.tickets.models import Ticket, TicketDraft

log = logging.getLogger("uvicorn.error")
STATE: dict = {}
SESSIONS: dict[str, Session] = {}
YES = re.compile(r"^\s*(yes|y|yep|confirm|submit|go ahead|looks good)[\s.!]*$", re.I)
NO = re.compile(r"^\s*(no|n|cancel|discard)[\s.!]*$", re.I)


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["agent"] = SmartDeskAgent(HybridRetriever(), EscalationPolicy(), get_ticket_client())
    yield


app = FastAPI(title="SmartDesk AI", version="1.0", lifespan=lifespan)


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    reply: str
    pending_ticket: TicketDraft | None = None
    sources: list[str] = []


class ConfirmRequest(BaseModel):
    session_id: str
    approve: bool


class ConfirmResponse(BaseModel):
    reply: str
    ticket: Ticket | None = None


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok", "search_mode": settings.search_mode,
            "ticket_backend": settings.ticket_backend, "llm_provider": active_provider(), "model": active_model()}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    agent: SmartDeskAgent = STATE["agent"]
    session = SESSIONS.setdefault(req.session_id, Session())

    # Typed "yes"/"no" while a draft is pending → same HITL gate as the buttons
    with session.lock:
        if session.pending_ticket and (YES.match(req.message) or NO.match(req.message)):
            reply, _ = agent.resolve_pending_ticket(session, approve=bool(YES.match(req.message)))
            return ChatResponse(reply=reply)

        before = session.pending_ticket
        try:
            reply = agent.chat(session, req.message)
        except Exception:
            log.exception("Chat request failed")
            session.pending_ticket = before
            return ChatResponse(reply="Sorry, I couldn't reach the AI service. Please try again in a moment.")
        new_draft = session.pending_ticket if session.pending_ticket is not before else None
        return ChatResponse(reply=reply, pending_ticket=new_draft, sources=session.last_sources)


@app.post("/tickets/confirm", response_model=ConfirmResponse)
def confirm(req: ConfirmRequest):
    agent: SmartDeskAgent = STATE["agent"]
    session = SESSIONS.setdefault(req.session_id, Session())
    with session.lock:  # a double click must not file two tickets
        reply, ticket = agent.resolve_pending_ticket(session, req.approve)
    return ConfirmResponse(reply=reply, ticket=ticket)


@app.delete("/sessions/{session_id}")
def reset(session_id: str):
    SESSIONS.pop(session_id, None)
    return {"status": "reset"}
