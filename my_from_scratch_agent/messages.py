import json
from typing import Self, cast

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, Field

from my_from_scratch_agent.tools import ToolCall


class Message(BaseModel):
    @classmethod
    def to_message_list(cls, task: str | Message | list[Message]) -> list[Message]:
        if isinstance(task, str):
            return [UserMessage(content=task)]
        if isinstance(task, Message):
            return [task]
        return task

    @classmethod
    def convert_to_openai(
        cls, messages: list[Self]
    ) -> list[ChatCompletionMessageParam]:
        result: list[dict] = []
        for message in messages:
            if isinstance(message, SystemMessage):
                result.append({"role": "system", "content": message.content})
            elif isinstance(message, UserMessage):
                result.append(
                    {"role": "user", "name": message.source, "content": message.content}
                )
            elif isinstance(message, AssistantMessage):
                result.append(
                    {
                        "role": "assistant",
                        "content": message.content or None,
                        "name": message.source,
                    }
                )
                if message.tool_calls:
                    result[-1]["tool_calls"] = []
                    for call in message.tool_calls:
                        result[-1]["tool_calls"].append(
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": json.dumps(call.arguments),
                                },
                            }
                        )
            elif isinstance(message, ToolMessage):
                result.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.tool_call.id,
                        "content": message.result,
                    }
                )
        return cast(list[ChatCompletionMessageParam], result)

    source: str = Field(description="What or who generated / provided the message")


class SystemMessage(Message):
    content: str
    source: str = Field(default="system")


class UserMessage(Message):
    content: str
    source: str = Field(default="user")


class AssistantMessage(Message):
    content: str | None = None
    source: str
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ToolMessage(Message):
    tool_name: str
    result: str
    success: bool
    tool_call: ToolCall
