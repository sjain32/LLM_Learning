
from types import Message

class ConversationManager:

    def __init__(self, system_instruction: str):

        self.messages: list[Message] = [
            Message(
                role="system",
                content=system_instruction
            )
        ]

    def add_user_message(self, content: str):

        self.messages.append(
            Message(
                role="user",
                content=content
            )
        )

    def add_assistant_message(self, content: str):

        self.messages.append(
            Message(
                role="assistant",
                content=content
            )
        )

    def get_messages(self) -> list[Message]:

        return list(self.messages)

    def clear(self):

        system_message = self.messages[0]

        self.messages = [system_message]