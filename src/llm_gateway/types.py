from dataclasses import dataclass
from typing import literal

Role = Literal[
    "system", "developer", "user", "assistant"
]

@dataclass
class Message:
    role:Role
    content:str
    
@dataclass
class LLMResponse:
    content: str
    model:str
    finish_reason:str|None=None