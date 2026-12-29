from datetime import datetime

from pydantic import BaseModel, Field

from my_from_scratch_agent.autonomous.types._llm import ChatCompletionResponse
from my_from_scratch_agent.messages import Message


class AgentUsage(BaseModel):
    llm_calls: int
    tokens_input: int
    tokens_output: int
    tool_calls: int = 0
    memory_operations: int = 0
    # cost_estimate: float = 0


class AgentResponse(BaseModel):
    """class for an agent response"""

    chat_completion_responses: list[ChatCompletionResponse] = Field(
        default_factory=list
    )
    messages: list[Message] = Field(default_factory=list)
    usage: AgentUsage = Field(description="The total usage that the agent consumed")
    name: str = Field(description="The name of the agent")
    # uses start_time and end_time so it is clear when it ran,
    # duration or end time alone are not able to provide this
    start_time: datetime = Field(description="When the agent started / got the task")
    end_time: datetime = Field(
        description="When the agent response finished generating",
        default_factory=datetime.now,
    )
    finish_reason: str
