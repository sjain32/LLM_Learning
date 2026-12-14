
from ollama import Client
from collections.abc import Iterator
from llm_gateway.providers.base import BaseProvider
from llm_gateway.llm_types import (
    LLMRequest,
    LLMResponse,
    StreamEvent
)


class OllamaAdapter(BaseProvider):

    def __init__(self, base_url: str, model: str):

        self.model = model

        self.client = Client(
            host=base_url,
            timeout=120
        )

    def generate(
        self,
        request: LLMRequest
    ) -> LLMResponse:

        system_instruction = "\n\n".join(
            message.content
            for message in request.messages
            if message.role in ("system", "developer")
        )

        messages = []

        if system_instruction:
            messages.append({
                "role": "system",
                "content": system_instruction
            })

        messages.extend([
            {
                "role": message.role,
                "content": message.content
            }
            for message in request.messages
            if message.role in ("user", "assistant")
        ])

        response = self.client.chat(
            model=request.model or self.model,
            messages=messages,
            stream=False,
            options={
                "num_predict": request.max_output_tokens
            }
        )

        return LLMResponse(
            content=response.message.content,
            provider="ollama",
            model=response.model,
            finish_reason=response.done_reason
        )

    def stream(
        self,
        prompt: str,
    ) -> Iterator[StreamEvent]:

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                stream=True,
            )

            for chunk in response:
                text = chunk.message.content

                if text:
                    yield StreamEvent(
                        type="text",
                        text=text,
                    )

            yield StreamEvent(type="completed")

        except Exception as error:
            yield StreamEvent(
                type="error",
                error=str(error),
            )

    def close(self):
        self.client.close()
