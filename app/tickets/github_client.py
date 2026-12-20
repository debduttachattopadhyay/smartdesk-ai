import httpx

from app.tickets.models import Comment, Ticket, TicketDetail, TicketDraft

API = "https://api.github.com"
APP_LABEL = "smartdesk"


def _marker(email: str) -> str:
    # Hidden HTML comment in the issue body → reliable lookup by email
    return f"<!-- smartdesk-reporter:{email.strip().lower()} -->"


def _reporter(issue: dict) -> str:
    # We append our marker last, so the last one wins over any typed into the description
    body = issue.get("body") or ""
    if "<!-- smartdesk-reporter:" not in body:
        return ""
    return body.rsplit("<!-- smartdesk-reporter:", 1)[1].split(" -->", 1)[0].strip()


def _status(issue: dict) -> str:
    if issue["state"] == "closed":
        return "Resolved"
    labels = {lbl["name"] for lbl in issue.get("labels", [])}
    if "status:waiting-on-employee" in labels:
        return "Waiting on you"
    if "status:in-progress" in labels:
        return "In Progress"
    return "Open"


def _label_value(issue: dict, prefix: str, default: str) -> str:
    for lbl in issue.get("labels", []):
        if lbl["name"].startswith(prefix):
            return lbl["name"][len(prefix):]
    return default


class GitHubTicketClient:
    """Tickets as GitHub Issues. Auth: fine-grained PAT with Issues read/write."""

    def __init__(self, token: str, repo: str):
        if not token or not repo:
            raise ValueError("GITHUB_TOKEN and GITHUB_REPO must be set for the github backend")
        self.repo = repo
        self.client = httpx.Client(
            base_url=f"{API}/repos/{repo}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=15,
        )

    def _to_ticket(self, issue: dict, email: str) -> Ticket:
        title = issue["title"]
        category = "HR" if title.startswith("[HR]") else "IT"
        return Ticket(
            id=str(issue["number"]),
            url=issue["html_url"],
            email=email,
            summary=title.split("] ", 1)[-1],
            category=category,
            priority=_label_value(issue, "priority:", "medium"),
            status=_status(issue),
            created_at=issue["created_at"],
        )

    def create_ticket(self, draft: TicketDraft) -> Ticket:
        body = (
            f"**Reporter:** {draft.email}\n"
            f"**Category:** {draft.category}\n"
            f"**Priority:** {draft.priority}\n\n"
            f"### Description\n{draft.description}\n\n"
            f"_Filed by SmartDesk AI_\n{_marker(draft.email)}"
        )
        resp = self.client.post(
            "/issues",
            json={
                "title": f"[{draft.category}] {draft.summary}",
                "body": body,
                "labels": [APP_LABEL, draft.category.lower(), f"priority:{draft.priority}"],
            },
        )
        resp.raise_for_status()
        return self._to_ticket(resp.json(), draft.email)

    def list_tickets(self, email: str) -> list[Ticket]:
        email = email.strip().lower()
        tickets, page = [], 1
        while True:
            resp = self.client.get(
                "/issues",
                params={"state": "all", "labels": APP_LABEL, "per_page": 100, "page": page},
            )
            resp.raise_for_status()
            batch = resp.json()
            for issue in batch:
                if "pull_request" not in issue and _reporter(issue) == email:
                    tickets.append(self._to_ticket(issue, email))
            if len(batch) < 100:
                break
            page += 1
        return tickets

    def get_ticket(self, ticket_id: str) -> TicketDetail | None:
        number = ticket_id.strip().lstrip("#")
        if not number.isdigit():
            return None
        resp = self.client.get(f"/issues/{number}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        issue = resp.json()
        body = issue.get("body") or ""
        email = _reporter(issue)
        description = body.split("### Description\n", 1)[-1].split("\n\n_Filed by", 1)[0]

        c = self.client.get(f"/issues/{number}/comments", params={"per_page": 100})
        c.raise_for_status()
        comments = [
            Comment(author=x["user"]["login"], body=x["body"], created_at=x["created_at"])
            for x in c.json()
        ]
        base = self._to_ticket(issue, email)
        return TicketDetail(**base.model_dump(), description=description, comments=comments)
