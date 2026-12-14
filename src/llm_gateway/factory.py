
import os

from llm_gateway.providers.openai_provider import OpenAIAdapter
from llm_gateway.providers.anthropic_provider import AnthropicAdapter
from llm_gateway.providers.gemini_provider import GeminiAdapter
from llm_gateway.providers.ollama_provider import OllamaAdapter


def create_provider(provider: str):

    provider = provider.lower()

    if provider == "openai":
        return OpenAIAdapter(
            api_key=os.environ["OPENAI_API_KEY"],
            model=os.environ["OPENAI_MODEL"]
        )

    elif provider == "anthropic":
        return AnthropicAdapter(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            model=os.environ["ANTHROPIC_MODEL"]
        )

    elif provider == "gemini":
        return GeminiAdapter(
            api_key=os.environ["GEMINI_API_KEY"],
            model=os.environ["GEMINI_MODEL"]
        )

    elif provider == "ollama":
        return OllamaAdapter(
            base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434"
            ),
            model=os.getenv(
                "OLLAMA_MODEL",
                "gemma4"
            )
        )

    raise ValueError(
        f"Unsupported provider: {provider}"
    )
