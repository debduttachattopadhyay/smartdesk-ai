from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.tools import Session, build_tools
from app.config import settings
from app.gaps import GapLog
from app.llm import get_chat_model
from app.rag.escalation import EscalationPolicy
from app.rag.retriever import HybridRetriever
from app.tickets.models import Ticket, TicketClient


def message_text(msg: AIMessage) -> str:
    """Claude may return a list of content blocks; extract the text parts."""
    if isinstance(msg.content, str):
        return msg.content
    return "".join(b.get("text", "") for b in msg.content if isinstance(b, dict) and b.get("type") == "text")


class SmartDeskAgent:
    def __init__(self, retriever: HybridRetriever, policy: EscalationPolicy, tickets: TicketClient,
                 gaps: GapLog | None = None):
        self.retriever, self.policy, self.tickets, self.gaps = retriever, policy, tickets, gaps
        self.llm = get_chat_model()

    def chat(self, session: Session, user_message: str) -> str:
        session.last_sources = []  # don't carry citations over from an earlier turn
        checkpoint = len(session.messages)
        try:
            return self._run(session, user_message)
        except Exception:
            del session.messages[checkpoint:]  # keep history valid if the LLM call fails
            raise

    def _run(self, session: Session, user_message: str) -> str:
        tools = build_tools(session, self.retriever, self.policy, self.tickets, self.gaps)
        tool_map = {t.name: t for t in tools}
        llm = self.llm.bind_tools(tools)

        session.messages.append(HumanMessage(user_message))
        for _ in range(settings.max_agent_steps):
            ai: AIMessage = llm.invoke([SystemMessage(SYSTEM_PROMPT), *session.messages])
            session.messages.append(ai)
            if not ai.tool_calls:
                return message_text(ai)
            for call in ai.tool_calls:
                fn = tool_map.get(call["name"])
                try:
                    output = fn.invoke(call["args"]) if fn else f"Unknown tool {call['name']}"
                except Exception as exc:  # never crash the conversation on a tool error
                    output = f"Tool error: {exc}"
                session.messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))

        fallback = "Sorry, I couldn't complete that. Would you like me to file a ticket instead?"
        session.messages.append(AIMessage(fallback))
        return fallback

    def resolve_pending_ticket(self, session: Session, approve: bool) -> tuple[str, Ticket | None]:
        """Human-in-the-loop gate: the ONLY code path that submits a ticket."""
        draft = session.pending_ticket
        if draft is None:
            return "There is no ticket waiting for confirmation.", None

        if not approve:
            session.pending_ticket = None
            reply = "No problem — I've discarded that ticket draft. Anything else I can help with?"
            session.messages += [HumanMessage("(I cancelled the ticket draft.)"), AIMessage(reply)]
            return reply, None

        try:
            ticket = self.tickets.create_ticket(draft)
        except Exception as exc:
            return f"Sorry, the ticketing system returned an error ({exc}). Please try confirming again.", None

        session.pending_ticket = None
        link = f" — {ticket.url}" if ticket.url else ""
        reply = (f"✅ Ticket **{ticket.id}** has been created for the {ticket.category} team{link}. "
                 f"You can ask me for its status anytime using {ticket.email}.")
        session.messages += [HumanMessage("(I confirmed and submitted the ticket draft.)"), AIMessage(reply)]
        return reply, ticket
