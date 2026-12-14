
import sys
from pathlib import Path

# Lets Python find the llm_gateway package inside the src folder
sys.path.insert(0, str(Path(__file__).parent / "src"))

from llm_gateway.conversation.manager import ConversationManager
from llm_gateway.providers.ollama import OllamaAdapter


def stream_demo():

    provider = OllamaAdapter(
        base_url="http://localhost:11434",
        model="qwen3:4b"
    )

    try:
        for event in provider.stream(
            "Explain how Redis sorted sets work."
        ):

            if event.type == "text":
                print(event.text, end="", flush=True)

            elif event.type == "completed":
                print("\n[Completed]")

            elif event.type == "error":
                print(f"\n[Error] {event.error}")

    finally:
        provider.close()


def main():

    conversation = ConversationManager(
        system_instruction=(
            "You are a helpful Python tutor. "
            "Explain concepts using simple examples."
        )
    )

    llm = OllamaAdapter(
        base_url="http://localhost:11434",
        model="gemma4"
    )

    try:

        while True:

            user_input = input("\nYou: ")

            if user_input.lower() in ["exit", "quit"]:
                break

            conversation.add_user_message(
                user_input
            )

            response = llm.generate(
                conversation.get_messages()
            )

            conversation.add_assistant_message(
                response.content
            )

            print("\nAssistant:", response.content)

    finally:
        llm.close()

if __name__ == "__main__":
    stream_demo()
    main()