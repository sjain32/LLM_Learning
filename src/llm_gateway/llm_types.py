# Why are we doing this?
# Because our application should communicate using our own data structures.#

# It should not need to understand OpenAI's response classes or Anthropic's content blocks.


from dataclasses import dataclass
from typing import Literal


Role = Literal[
    "system", "developer", "user", "assistant"
]

@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    
@dataclass(frozen=True)
class LLMRequest:
    messages: list[Message]
    model:str|None=None
    max_output_tokens: int = 512
    
@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    content: str
    provider: str
    model: str
    usage: TokenUsage | None = None
    finish_reason: str | None = None 
    
@dataclass(frozen=True)
class GenerationConfig:

    temperature: float | None = None

    top_p: float | None = None

    top_k: int | None = None

    max_output_tokens: int = 512

    stop_sequences: tuple[str, ...] = ()

    seed: int | None = None


@dataclass(frozen=True)
class ModelConfig:

    provider: str

    model_id: str

    supports_temperature: bool = False

    supports_top_p: bool = False

    supports_top_k: bool = False

    supports_seed: bool = False

@dataclass
class StreamEvent:
    type: Literal["text", "completed", "error"]
    text: str = ""
    error: str | None = None