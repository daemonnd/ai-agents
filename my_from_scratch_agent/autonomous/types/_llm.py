from datetime import datetime

from pydantic import BaseModel, Field

from my_from_scratch_agent.tools import ToolCall


class LLMUsage(BaseModel):
    tokens_input: int
    tokens_output: int


class ChatCompletionResponse(BaseModel):
    start_time: datetime = Field(description="When the model started generating")
    end_time: datetime = Field(
        description="When the llm finished generating", default_factory=datetime.now
    )
    response_message: str
    model_parameters: dict
    tool_calls: list[ToolCall] = []
    usage: LLMUsage | None
    model: str
    stop_reason: str
    structured_output: BaseModel | None = None


class ChatCompletionResponseChunk(BaseModel):
    tool_call: ToolCall | None
    response_chunk: str | None
    stop_reason: str | None
    usage: LLMUsage | None
    model: str
    model_parameters: dict
