 
from llm_gateway.llm_types import ModelConfig


MODEL_REGISTRY = {

    "openai_default": ModelConfig(
        provider="openai",
        model_id="YOUR_OPENAI_MODEL",
        supports_temperature=True,
        supports_top_p=True
    ),

    "claude_default": ModelConfig(
        provider="anthropic",
        model_id="YOUR_CLAUDE_MODEL",
        supports_temperature=False,
        supports_top_p=False
    ),

    "gemini_default": ModelConfig(
        provider="gemini",
        model_id="YOUR_GEMINI_MODEL",
        supports_temperature=False,
        supports_top_p=False
    ),

    "local_default": ModelConfig(
        provider="ollama",
        model_id="gemma4",
        supports_temperature=True,
        supports_top_p=True,
        supports_top_k=True,
        supports_seed=True
    )
}


def get_model(name: str) -> ModelConfig:

    try:
        return MODEL_REGISTRY[name]

    except KeyError:
        raise ValueError(
            f"Unknown model configuration: {name}"
        )
