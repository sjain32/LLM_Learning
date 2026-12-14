from openai import OpenAI
from llm_gateway.llm_types import(LLMRequest, LLMResponse, TokenUsage)

class OpenAIAdapter(BaseProvider):
    def __init__(self, api_key: str, model: str):
        self.model = model
        self.client = OpenAI(api_key=api_key)
        
    def genrate(self, request: LLMRequest) -> LLMResponse:
        instructions = "\n\n".join(
            message.content
            for message in request.messages
            if message.role in ("system", "developer")
        )
        
        user_input = [
            {
                "role":messages.role,
                "content":message.content
            }
            for message in request.messages
            if message.role in ("user", "assistant")
        ]
        response = self.client.responses.create(
            model=request.model or self.model,
            instructions=instructions or None,
            input=user_input,
            max_output_tokens=request.max_output_tokens
        )
        usage=None
        if response.usage is not None:
            usage = TokenUsage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens
            )
        return LLMResponse(
            content=response.output_text or "",
            provider="openai",
            model=response.model,
            usage=usage
        )
    def close(self):
        self.client.close()