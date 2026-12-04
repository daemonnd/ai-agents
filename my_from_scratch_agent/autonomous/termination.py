from my_from_scratch_agent.messages import Message, SystemMessage


class TextMentionTermination:
    def __init__(self, termination_text: str) -> None:
        self.termination_text = termination_text
    def is_met(self, messages: list[Message]) -> bool:
        for message in messages:
            if hasattr(message, "content"):
                if not isinstance(message, SystemMessage) and self.termination_text in message.content:
                    return True
        return False