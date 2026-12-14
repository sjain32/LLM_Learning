
from anthropic import Anthropic

from llm_gateway.providers.base import BaseProvider
from llm_gateway.llm_types import (
    LLMRequest,
    LLMResponse,
    TokenUsage
)


class AnthropicAdapter(BaseProvider):

    def __init__(self, api_key: str, model: str):

        self.model = model
        self.client = Anthropic(api_key=api_key)

    def generate(
        self,
        request: LLMRequest
    ) -> LLMResponse:

        instructions = "\n\n".join(
            message.content
            for message in request.messages
            if message.role in ("system", "developer")
        )

        conversation = [
            {
                "role": message.role,
                "content": message.content
            }
            for message in request.messages
            if message.role in ("user", "assistant")
        ]

        response = self.client.messages.create(
            model=request.model or self.model,
            max_tokens=request.max_output_tokens,
            system=instructions or "",
            messages=conversation
        )

        content = "".join(
            block.text
            for block in response.content
            if block.type == "text"
        )

        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens
        )

        return LLMResponse(
            content=content,
            provider="anthropic",
            model=response.model,
            usage=usage,
            finish_reason=response.stop_reason
        )

    def close(self):
        self.client.close()
