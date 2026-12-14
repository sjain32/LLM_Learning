
from google import genai

from llm_gateway.providers.base import BaseProvider
from llm_gateway.llm_types import (
    LLMRequest,
    LLMResponse,
    TokenUsage
)


class GeminiAdapter(BaseProvider):

    def __init__(self, api_key: str, model: str):

        self.model = model
        self.client = genai.Client(api_key=api_key)

    def generate(
        self,
        request: LLMRequest
    ) -> LLMResponse:

        instructions = "\n\n".join(
            message.content
            for message in request.messages
            if message.role in ("system", "developer")
        )

        conversation = "\n\n".join(
            f"{message.role.upper()}:\n{message.content}"
            for message in request.messages
            if message.role in ("user", "assistant")
        )

        interaction = self.client.interactions.create(
            model=request.model or self.model,
            system_instruction=instructions or None,
            input=conversation,
            generation_config={
                "max_output_tokens": request.max_output_tokens
            }
        )

        usage = None

        if interaction.usage is not None:
            usage = TokenUsage(
                input_tokens=getattr(
                    interaction.usage, "total_input_tokens", None
                ),
                output_tokens=getattr(
                    interaction.usage, "total_output_tokens", None
                )
            )

        return LLMResponse(
            content=interaction.output_text or "",
            provider="gemini",
            model=request.model or self.model,
            usage=usage
        )

    def close(self):
        self.client.close()
