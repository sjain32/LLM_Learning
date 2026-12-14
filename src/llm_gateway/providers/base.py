# This is an abstract base class.
# It establishes a contract that every provider adapter must follow.

# Why use an abstract class?
# Because we want to prevent a provider implementation from accidentally omitting an essential method.
# It also gives us a common type for dependency injection and testing.

from abc import ABC, abstractmethod
from collections.abc import Iterator
from llm_gateway.llm_types import(
    LLMRequest, LLMResponse, StreamEvent
)

class BaseProvider(ABC):
    @abstractmethod
    def generate(self, request: LLMRequest)->LLMResponse:
        """Genrate a response using the provider."""
        raise NotImplementedError
    
    @abstractmethod
    def close(self)->None:
        """Release provider Resources"""
        raise NotImplementedError
    
    @abstractmethod
    def stream(
        self,
        prompt: str,
    ) -> Iterator[StreamEvent]:
        pass