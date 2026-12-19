
from datetime import datetime
from typing import Literal
from uuid import uuid7

from pydantic import UUID7, BaseModel, Field

from my_from_scratch_agent.agent import BaseAgent
from my_from_scratch_agent.autonomous.termination import BaseTermination
from my_from_scratch_agent.autonomous.types._agent import AgentUsage
from my_from_scratch_agent.chat_completion_client import BaseChatCompletionClient
from my_from_scratch_agent.messages import Message


class StopMessage(BaseModel):
    reason: str = Field(description="The reason why the orchestration loop should be terminated")
    source: str = Field(description="What termination condition(s) caused the termination")

    def __add__(self, other: StopMessage):
        
        if not isinstance(other, StopMessage):
            raise TypeError(f"Expected {other} to be a StopMessage, not {other.__class__.__name__}")
        return StopMessage(
            reason=f"Reason of {self.source}: {self.reason}, Reason of {other.source}: {other.reason}",
            source=f"{self.source}, {other.source}",
        )
class OrchestratorResponse(BaseModel):
    """class for an orchestrator response"""
    run_id: UUID7 = Field(default_factory=uuid7)
    messages: list[Message] = Field(default_factory=list)
    agent_usages: dict[str, AgentUsage] = Field(description="The usage that each agent consumed, name of the agent is the key")
    total_agent_usage: AgentUsage = Field(description="Contains the totals of the input/output tokens, llm calls, tool calls, messages, ...")
    source: str = Field(description="The Agent that produced the final response")
    start_time: datetime = Field(description="When the orchestrator started executing")
    end_time: datetime = Field(description="When the orchestrator finished", default_factory=datetime.now)
    stop_message: StopMessage = Field(description="Why the orchestrator stopped and did not continue")
    execution_success: bool = Field(description="Whether the execution succeeded")

class OrchestrationConfig(BaseModel):
    """configuration of an orchestrator"""
    pattern_name: Literal["round-robin", "ai-driven", "plan-based"]
    agents: list[BaseAgent]
    termination: BaseTermination
    max_iterations: int
    llm_client: BaseChatCompletionClient | None = Field(default=None)
    max_step_retries: int | None = Field(default=None)


class TaskConfig(BaseModel):
    """class for holding the configuration of a task"""
    run_id: UUID7 = Field(default_factory=uuid7)
    orchestrator_config: OrchestrationConfig
    user_task: str

class Event(BaseModel):
    pass

class OrchestratorEvents(BaseModel):
    events: dict[datetime, Event]

class Trajectory(BaseModel):
    task_config: TaskConfig
    orchestrator_response: OrchestratorResponse
    events: OrchestratorEvents