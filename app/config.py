from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")  # also exports keys to os.environ for SDKs / LangSmith


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # LLM / embeddings
    llm_provider: Literal["auto", "anthropic", "openai"] = "auto"  # auto: Claude if key set, else OpenAI
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    llm_model: str = "claude-sonnet-5-5"
    openai_llm_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"

    # Storage
    kb_path: str = str(BASE_DIR / "data" / "knowledge_base.json")
    chroma_dir: str = str(BASE_DIR / "chroma_db")
    chroma_collection: str = "smartdesk_kb"

    # Retrieval + escalation
    search_mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    top_k: int = 4
    low_threshold: float = 0.30
    high_threshold: float = 0.55
    grader_enabled: bool = True

    # Ticketing
    ticket_backend: Literal["mock", "github"] = "mock"
    github_token: str = ""
    github_repo: str = ""
    mock_ticket_file: str = str(BASE_DIR / "data" / "mock_tickets.json")

    # Knowledge-gap report (open to anyone with the link unless a password is set)
    gap_db: str = str(BASE_DIR / "data" / "gaps.db")
    gap_retention_days: int = 90
    gap_similarity: float = 0.60  # questions at least this similar are grouped
    report_password: str = ""

    # Agent
    max_agent_steps: int = 6


settings = Settings()
