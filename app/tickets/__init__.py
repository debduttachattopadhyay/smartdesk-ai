from app.config import settings
from app.tickets.models import TicketClient


def get_ticket_client() -> TicketClient:
    if settings.ticket_backend == "github":
        from app.tickets.github_client import GitHubTicketClient
        return GitHubTicketClient(settings.github_token, settings.github_repo)
    from app.tickets.mock_client import MockTicketClient
    return MockTicketClient(settings.mock_ticket_file)
