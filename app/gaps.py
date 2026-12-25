"""Knowledge-gap log and report.

Every search the escalation policy rejects is logged here. The report groups similar
questions and ranks them, so HR and IT can see which policies to write next.
Stores the redacted question only: no email, session ID or chat history.
"""
import re
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.rag.escalation import Decision
from app.rag.retriever import RetrievalResult

DAY = 86400
MAX_ROWS = 5000  # the demo is public, so cap what a stranger can make us store
TRIAGE = "To triage"
EMAIL = re.compile(r"[^\s@<>]+@[^\s@<>]+\.\w+")
LONG_NUMBER = re.compile(r"\+?\d(?:[\s().-]{0,3}\d){5,}")

Embed = Callable[[list[str]], list[list[float]]]


def redact(text: str) -> str:
    text = EMAIL.sub("[email]", text)
    return LONG_NUMBER.sub("[number]", " ".join(text.split()))[:300]


class GapLog:
    def __init__(self, path: str, retention_days: int = 90):
        self.path, self.retention_days = Path(path), retention_days
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS gaps (
                id INTEGER PRIMARY KEY, asked_at REAL NOT NULL, conversation TEXT NOT NULL,
                question TEXT NOT NULL, team TEXT NOT NULL, reason TEXT NOT NULL,
                nearest_id TEXT, nearest_title TEXT)""")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    def record(self, question: str, result: RetrievalResult, decision: Decision,
               conversation: str, now: float | None = None) -> None:
        """Log one rejected search. Answered questions and grader outages are not gaps."""
        if decision.answerable or decision.error:
            return
        now = time.time() if now is None else now
        # Below the threshold nothing in the KB is close, so its nearest entry says nothing useful.
        near = None
        if decision.confidence in ("medium", "high"):
            near = max(result.chunks, key=lambda c: c.dense_score, default=None)
        row = (now, conversation, redact(question), near.category if near else TRIAGE,
               redact(decision.reason), near.id if near else None, near.title if near else None)
        with self._lock, closing(self._connect()) as db, db:
            db.execute("""INSERT INTO gaps (asked_at, conversation, question, team, reason,
                          nearest_id, nearest_title) VALUES (?,?,?,?,?,?,?)""", row)
            db.execute("DELETE FROM gaps WHERE asked_at < ?", (now - self.retention_days * DAY,))
            db.execute("DELETE FROM gaps WHERE id <= (SELECT MAX(id) FROM gaps) - ?", (MAX_ROWS,))

    def rows(self, days: int, now: float | None = None) -> list[dict]:
        since = (time.time() if now is None else now) - days * DAY
        with closing(self._connect()) as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute("SELECT * FROM gaps WHERE asked_at >= ? ORDER BY asked_at", (since,))]


def group_questions(questions: list[str], embed: Embed | None, min_similarity: float) -> list[int]:
    """Return a group number per question. Without embeddings, only identical wording is grouped."""
    keys = [q.lower().rstrip(" ?.!") for q in questions]
    ranked = [k for k, _ in Counter(keys).most_common()]
    if not ranked or embed is None:
        return [ranked.index(k) for k in keys]
    vectors = np.array(embed(ranked), dtype=float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    leaders: list[int] = []  # the most-asked wording leads each group
    group_of: dict[str, int] = {}
    for i, key in enumerate(ranked):
        scores = vectors[leaders] @ vectors[i] if leaders else np.array([])
        if len(scores) and scores.max() >= min_similarity:
            group_of[key] = int(scores.argmax())
        else:
            group_of[key] = len(leaders)
            leaders.append(i)
    return [group_of[k] for k in keys]


def build_report(rows: list[dict], days: int, embed: Embed | None, min_similarity: float) -> dict:
    groups: dict[int, list[dict]] = {}
    for row, g in zip(rows, group_questions([r["question"] for r in rows], embed, min_similarity)):
        groups.setdefault(g, []).append(row)

    gaps = []
    for members in groups.values():
        wordings = [q for q, _ in Counter(m["question"] for m in members).most_common()]
        latest = members[-1]
        team = Counter(m["team"] for m in members).most_common(1)[0][0]
        near = next((m for m in reversed(members) if m["team"] == team and m["nearest_id"]), None)
        gaps.append({
            "question": wordings[0],
            "other_wordings": wordings[1:6],
            "team": team,
            "conversations": len({m["conversation"] for m in members}),
            "times_asked": len(members),
            "last_asked": datetime.fromtimestamp(latest["asked_at"], timezone.utc).strftime("%Y-%m-%d"),
            "reason": near["reason"].removeprefix("Grader: ") if near else "No close match in the knowledge base.",
            "nearest_entry": f"{near['nearest_id']} {near['nearest_title']}" if near else None,
        })
    # Rank by conversations, so one person repeating a question can't push it to the top.
    gaps.sort(key=lambda g: (-g["conversations"], -g["times_asked"], g["question"]))
    return {"days": days, "unanswered": len(rows), "topics": len(gaps),
            "by_team": dict(Counter(g["team"] for g in gaps)), "gaps": gaps}
