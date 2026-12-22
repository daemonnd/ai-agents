
from datetime import datetime
from uuid import uuid7

from pydantic import UUID7, BaseModel, Field

from my_from_scratch_agent.autonomous.termination import StopMessage
from my_from_scratch_agent.autonomous.types._agent import AgentResponse
from my_from_scratch_agent.messages import Message


class OrchestratorResponse(BaseModel):
    """class for an orchestrator response"""
    run_id: UUID7 = Field(default_factory=uuid7)
    shared_orchestrator_context: list[Message]
    agent_responses: list[AgentResponse] 
    source: str = Field(description="The Agent that produced the final response")
    start_time: datetime = Field(description="When the orchestrator started executing")
    end_time: datetime = Field(description="When the orchestrator finished", default_factory=datetime.now)
    stop_message: StopMessage = Field(description="Why the orchestrator stopped and did not continue")
    execution_success: bool = Field(description="Whether the execution succeeded")

#class OrchestrationConfig(BaseModel):
    #"""configuration of an orchestrator"""
    #pattern_name: Literal["round-robin", "ai-driven", "plan-based"]
    #agents: list[BaseAgent]
    #termination: BaseTermination
    #max_iterations: int
    #llm_client: BaseChatCompletionClient | None = Field(default=None)
    #max_step_retries: int | None = Field(default=None)


#class TaskConfig(BaseModel):
    #"""class for holding the configuration of a task"""
    #run_id: UUID7 = Field(default_factory=uuid7)
    #orchestrator_config: OrchestrationConfig
    #user_task: str

#class Event(BaseModel):
    #pass

#class OrchestratorEvents(BaseModel):
    #events: dict[datetime, Event]

#class Trajectory(BaseModel):
    #task_config: TaskConfig
    #orchestrator_response: OrchestratorResponse
    #events: OrchestratorEvents