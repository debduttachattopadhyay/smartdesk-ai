"""Live check of the GitHub Issues backend.  Run:  python -m app.tickets.check_github

Files one clearly labelled test issue in GITHUB_REPO, reads it back every way the agent does,
then closes it.
"""
import sys
import time

import httpx

from app.config import settings
from app.tickets.github_client import GitHubTicketClient
from app.tickets.models import TicketDraft

EMAIL = "smartdesk-check@acme.example"
HINTS = {
    401: "GITHUB_TOKEN is invalid or expired.",
    403: "The token lacks permission. It needs Issues: Read and write on this repository.",
    404: "Repository not found. Check GITHUB_REPO (owner/name) and that the token is allowed to access it.",
    410: "Issues are disabled for this repository. Enable them in Settings > General > Features.",
}


def step(name: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        raise SystemExit(1)


def run(client: GitHubTicketClient) -> None:
    repo = client.client.get("")
    repo.raise_for_status()
    step("repository is private (issues contain employee emails)", repo.json()["private"])

    ticket = client.create_ticket(TicketDraft(
        email=EMAIL, summary="SmartDesk connection test", category="IT", priority="low",
        description="Automated check of the SmartDesk GitHub integration. Safe to delete."))
    print(f"      created {ticket.url}")
    try:
        step("new ticket is Open with the right category and priority",
             (ticket.status, ticket.category, ticket.priority) == ("Open", "IT", "low"))

        found = False
        for _ in range(10):  # GitHub's issue list can lag a few seconds behind a create
            found = ticket.id in [t.id for t in client.list_tickets(EMAIL.upper())]
            if found:
                break
            time.sleep(2)
        step("ticket is found by email", found)
        step("another email does not see it",
             ticket.id not in [t.id for t in client.list_tickets("someone-else@acme.example")])

        client.client.post(f"/issues/{ticket.id}/comments", json={"body": "Test comment"}).raise_for_status()
        detail = client.get_ticket(ticket.id)
        step("details include reporter and team comment",
             detail.email == EMAIL and [c.body for c in detail.comments] == ["Test comment"])
    finally:
        client.client.patch(f"/issues/{ticket.id}", json={"state": "closed"}).raise_for_status()
    step("closed issue is reported as Resolved", client.get_ticket(ticket.id).status == "Resolved")


def main() -> None:
    if not settings.github_token or not settings.github_repo:
        sys.exit("Set GITHUB_TOKEN and GITHUB_REPO in .env first.")
    try:
        run(GitHubTicketClient(settings.github_token, settings.github_repo))
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        sys.exit(f"FAIL  GitHub returned {code}. {HINTS.get(code, e.response.text[:300])}")
    except httpx.HTTPError as e:
        sys.exit(f"FAIL  Could not reach GitHub: {e}")
    print(f"\nGitHub ticketing works on {settings.github_repo}.")


if __name__ == "__main__":
    main()
