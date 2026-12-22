from app.llm.base import Completion, Message


class MockProvider:
    """Answers without any network call. Useful for local development and tests."""

    name = "mock"

    async def complete(self, messages: list[Message]) -> Completion:
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        turns = sum(1 for m in messages if m.role == "user")
        return Completion(
            text=f"[mock] You said: {last_user}",
            model="mock-1",
            prompt_tokens=sum(len(m.content.split()) for m in messages),
            completion_tokens=len(last_user.split()) + 3,
            extra={"turns": turns},
        )
