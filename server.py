import json
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Lets Python find the llm_gateway package inside the src folder
sys.path.insert(0, str(Path(__file__).parent / "src"))

from llm_gateway.providers.ollama import OllamaAdapter


app = FastAPI()

provider = OllamaAdapter(
    base_url="http://localhost:11434",
    model="qwen3:4b"
)


class ChatRequest(BaseModel):
    prompt: str


def event_stream(prompt: str):
    for event in provider.stream(prompt):

        if event.type == "text":
            payload = json.dumps({
                "text": event.text
            })

            yield f"event: text\ndata: {payload}\n\n"

        elif event.type == "completed":
            yield "event: done\ndata: {}\n\n"
            return

        elif event.type == "error":
            payload = json.dumps({
                "error": event.error
            })

            yield f"event: error\ndata: {payload}\n\n"
            return


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):

    return StreamingResponse(
        event_stream(request.prompt),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )