"""Single place where chat models are built.

Claude is the design's LLM. If no ANTHROPIC_API_KEY is configured, LLM_PROVIDER=auto
falls back to OpenAI so the app still runs end to end.
"""
from langchain_core.language_models import BaseChatModel

from app.config import settings


def active_provider() -> str:
    if settings.llm_provider != "auto":
        return settings.llm_provider
    return "anthropic" if settings.anthropic_api_key else "openai"


def active_model() -> str:
    return settings.llm_model if active_provider() == "anthropic" else settings.openai_llm_model


def get_chat_model() -> BaseChatModel:
    if active_provider() == "anthropic":
        from langchain_anthropic import ChatAnthropic

        # Current Claude models reject `temperature`, and thinking tokens count towards
        # max_tokens, so leave headroom and control depth with effort instead.
        return ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=16000,
            output_config={"effort": "low"},
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.openai_llm_model, api_key=settings.openai_api_key, temperature=0, max_tokens=1024
    )
