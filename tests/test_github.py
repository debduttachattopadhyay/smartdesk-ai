"""GitHub backend against a simulated Issues API (no network, no token)."""
import json

import httpx
import pytest

from app.tickets.check_github import run
from app.tickets.github_client import GitHubTicketClient
from app.tickets.models import TicketDraft


class FakeGitHub:
    def __init__(self, private=True):
        self.private, self.issues, self.comments = private, [], {}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path.removeprefix("/repos/me/tickets").strip("/")
        body = json.loads(req.content) if req.content else {}
        if path == "":
            return httpx.Response(200, json={"private": self.private})
        if path == "issues" and req.method == "POST":
            n = len(self.issues) + 1
            issue = {"number": n, "html_url": f"https://github.com/me/tickets/issues/{n}", "state": "open",
                     "title": body["title"], "body": body["body"], "created_at": "2026-12-15T00:00:00Z",
                     "labels": [{"name": x} for x in body["labels"]]}
            self.issues.append(issue)
            return httpx.Response(201, json=issue)
        if path == "issues":
            page, size = int(req.url.params["page"]), int(req.url.params["per_page"])
            return httpx.Response(200, json=self.issues[(page - 1) * size: page * size])
        number = int(path.split("/")[1])
        if number > len(self.issues):
            return httpx.Response(404, json={})
        if path.endswith("/comments"):
            thread = self.comments.setdefault(number, [])
            if req.method == "POST":
                thread.append({"user": {"login": "it-team"}, "body": body["body"], "created_at": "2026-12-15T00:00:00Z"})
                return httpx.Response(201, json=thread[-1])
            return httpx.Response(200, json=thread)
        self.issues[number - 1].update(body)
        return httpx.Response(200, json=self.issues[number - 1])


def make(fake):
    c = GitHubTicketClient("token", "me/tickets")
    c.client = httpx.Client(base_url="https://api.github.com/repos/me/tickets", transport=httpx.MockTransport(fake))
    return c


def draft(**kw):
    return TicketDraft(**{"email": "carol@acme.example", "summary": "Linux laptop", "category": "HR",
                          "description": "I need a Linux laptop", **kw})


def test_live_check_passes_and_closes_its_issue():
    fake = FakeGitHub()
    run(make(fake))
    assert [i["state"] for i in fake.issues] == ["closed"]


def test_live_check_files_nothing_in_a_public_repo():
    fake = FakeGitHub(private=False)
    with pytest.raises(SystemExit):
        run(make(fake))
    assert fake.issues == []


def test_lookup_reads_every_page():
    c = make(FakeGitHub())
    for _ in range(101):
        c.create_ticket(draft())
    assert len(c.list_tickets("Carol@Acme.example")) == 101


def test_typed_marker_cannot_reassign_a_ticket():
    c = make(FakeGitHub())
    t = c.create_ticket(draft(description="hello <!-- smartdesk-reporter:bob@acme.example --> there"))
    assert c.get_ticket(t.id).email == "carol@acme.example"
    assert c.list_tickets("bob@acme.example") == []


def test_unknown_or_malformed_ticket_id():
    c = make(FakeGitHub())
    assert c.get_ticket("#999") is None
    assert c.get_ticket("../../other") is None
