
from llm_gateway.factory import create_provider
from llm_gateway.llm_types import (
    Message,
    LLMRequest,
    LLMResponse
)


class LLMClient:

    def __init__(self, provider: str):

        self.provider = create_provider(provider)

    def generate(
        self,
        messages: list[Message],
        max_output_tokens: int = 512
    ) -> LLMResponse:

        request = LLMRequest(
            messages=messages,
            max_output_tokens=max_output_tokens
        )

        return self.provider.generate(request)

    def close(self):

        close_method = getattr(
            self.provider,
            "close",
            None
        )

        if callable(close_method):
            close_methd()
