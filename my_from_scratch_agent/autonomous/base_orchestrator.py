
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from datetime import datetime

from pydantic import BaseModel, Field

from my_from_scratch_agent import log_config  # noqa: F401
from my_from_scratch_agent.agent import BaseAgent
from my_from_scratch_agent.autonomous.errors import AgentNotFoundError, NoNextAgentError
from my_from_scratch_agent.autonomous.termination import BaseTermination, StopMessage
from my_from_scratch_agent.chat_completion_client import LLMUsage
from my_from_scratch_agent.messages import Message, UserMessage

logger = logging.getLogger(__name__)


def _format_messages_for_log(messages: list[Message], content_limit: int = 50) -> list[dict[str, object]]:
    """Return a compact, readable summary of messages for debug logging."""
    formatted: list[dict[str, object]] = []
    for i, message in enumerate(messages):
        content = getattr(message, "content", None)
        if isinstance(content, str):
            preview = content.replace("\n", "\\n")
            content_preview = preview[:content_limit] + ("..." if len(preview) > content_limit else "")
        else:
            content_preview = content
        formatted.append(
            {
                "index": i,
                "type": message.__class__.__name__,
                "source": getattr(message, "source", None),
                "role": getattr(message, "role", None),
                "content_preview": content_preview,
            }
        )
    return formatted


class AgentUsage(BaseModel):
    duration: float 
    llm_calls: int
    tokens_input: int
    tokens_output: int
    tool_calls: int = 0
    memory_operations: int = 0
    cost_estimate: float = 0



class AgentResponse(BaseModel):
    """class for an agent response"""
    messages: list[Message] = Field(default_factory=list)
    usage: LLMUsage = Field(description="The total usage that the agent consumed")
    name: str = Field(description="The name of the agent")
    # uses start_time and end_time so it is clear when it ran, 
    # duration or end time alone are not able to provide this
    start_time: datetime = Field(description="When the agent started / got the task") 
    end_time: datetime = Field(description="When the agent response finished generating", default_factory=datetime.now)
    stop_message: StopMessage = Field(description="Why the agent replied and did not continue")

class OrchestratorResponse(BaseModel):
    """class for an orchestrator response"""
    messages: list[Message] = Field(default_factory=list)
    usage: AgentUsage = Field(description="The total usage that the agent consumed")
    source: str = Field(description="The Agent that produced the final response")
    timestamp: datetime = Field(description="When the agent response finished generating", default_factory=datetime.now)
    stop_message: StopMessage = Field(description="Why the agent replied and did not continue")

class BaseOrchestrator(ABC):
    def __init__(self, agents: list[BaseAgent], termination: BaseTermination, max_iterations: int = 50) -> None:
        super().__init__()
        self.agents = agents
        self.termination = termination
        self.max_iterations = max_iterations
        self.iterations_passed = 0
        self.shared_context: list[Message] = []
    @abstractmethod
    async def select_next_agent(self, task: list[Message], previous_messages_summary: list[Message] | None, last_result: dict[str, list[Message]] | None, previous_agent: BaseAgent | None) -> BaseAgent:
        pass
    @abstractmethod
    async def prepare_context_for_agent(self, shared_context: list[Message]) -> list[Message]:
        """
        Prepares the context with that the next agent will be executed with.
        It receives a copy of the `shared_context` attribute as input and returns the context that the next agent should run with.
        """

    @abstractmethod
    async def update_shared_state(self, new_messages: dict[str, list[Message]], last_agent_context: list[Message]) -> None:
        """
        Update the shared state of the orchestrator. For updating the shared context, use the attribute shared_context
        The `new_messages` contains the response messages from the executed agent as values, 
        `shared_context` gets appended to each agent's context that get executed (from `agents`)
        Parameters:
            - new_messages: The new messages from the last agent that executed. the keys are the agents names, the values the messages produced
            - last_agent_context: The context that agent received in order to get the result in new_messages
        """

    def get_previous_events_summary_for_selection(self, context: list[Message]) -> list[Message]:
        """
        Method that gets the full context as Parameter input and returns a summary of them in a list of Messages for the selection of the next agent
        By default, it will return an empty list
        Recommended to use if an llm selects the next agent
        """
        return []
    def reset(self):
        self.termination.reset()
        self.iterations_passed = 0

    async def execute_agent(self, agent: BaseAgent, messages: list[Message]) -> AsyncGenerator[Message]:
        async for message in agent.run_stream(messages, user_task=self.user_task):
            yield message

    def extract_user_task(
        self,
        task: str | Message | list[Message],
    ) -> str | None:
        if isinstance(task, str):
            return task

        if isinstance(task, UserMessage):
            return task.content

        if isinstance(task, Message):
            return None

        if isinstance(task, list):
            for message in reversed(task): # use the latest UserMessage if there is multiple, 
                #this method gets executed in the beginning so there will be no UserMessages from the orchestrator
                if isinstance(message, UserMessage):
                    return message.content

            return None

        raise TypeError(f"Unsupported task type: {type(task).__name__}")
    async def run_stream(self, task: str | Message | list[Message]) -> AsyncGenerator[Message | AgentResponse]:
        logger.debug("Starting orchestration loop")
        self.user_task = self.extract_user_task(task)
        self.task = task
        start_time: float = time.perf_counter()
        task = Message.to_message_list(task)
        self.shared_context = task.copy()
        logger.debug(
            "Initial shared context (%d message(s)): %s",
            len(self.shared_context),
            _format_messages_for_log(self.shared_context),
        )
        next_agent: BaseAgent | None = None
        new_messages: dict[str, list[Message]] = {}
        stop_message: StopMessage | None = None
        while self.iterations_passed < self.max_iterations:
            logger.info("Starting iteration %d of %d", self.iterations_passed + 1, self.max_iterations)
            next_agent = await self.select_next_agent(
                task=task, 
                last_result=new_messages, 
                previous_agent=next_agent, 
                previous_messages_summary=self.get_previous_events_summary_for_selection(self.shared_context)
            ) # new_messages are the messages from the last iteration
            new_messages.clear()
            if not next_agent:
                raise NoNextAgentError("There is no next agent, because select_next_agent returned None")
            logger.info("Selected next agent: %s", next_agent.name)
            agent_context: list[Message] = await self.prepare_context_for_agent(self.shared_context.copy())
            logger.debug(
                "Prepared context for next agent '%s' (%d message(s)): %s",
                next_agent.name,
                len(agent_context),
                _format_messages_for_log(agent_context),
            )
            async for message in self.execute_agent(next_agent, agent_context):
                try:
                    new_messages[next_agent.name].append(message)
                except KeyError:
                    new_messages[next_agent.name] = []
                    new_messages[next_agent.name].append(message)
                yield message

            logger.debug(
                "Agent '%s' produced %d message(s) in iteration %d: %s",
                next_agent.name,
                len(new_messages.get(next_agent.name, [])),
                self.iterations_passed + 1,
                _format_messages_for_log(new_messages.get(next_agent.name, [])),
            )
            await self.update_shared_state(new_messages, agent_context)
            self.iterations_passed += 1
            stop_message = self.termination.check(new_messages)
            if stop_message:
                logger.info("Termination condition met: %s", stop_message.reason)
                break

        yield AgentResponse(
            messages=self.shared_context,
            usage=AgentUsage(duration=time.perf_counter() - start_time, llm_calls=0, tokens_input=0, tokens_output=0),
            source=next_agent.name if next_agent else "Unknown",
            stop_message=stop_message or StopMessage(
                reason=f"Max iteration amount of {self.max_iterations} reached",
                source="MaxIterationsReached"
            )
        )
    
    def get_capabilities_summary(self) -> str:
        capabilities_summary: str = ""
        for agent in self.agents:
            capabilities_summary += f"\n- {agent.name}: {agent.description}"
            if agent.available_tools:
                capabilities_summary += "   Available Tools to that agent:"
                for tool in agent.available_tools:
                    capabilities_summary += f"  - {tool.name}: {tool.description}"
        return capabilities_summary

    def get_agent_by_name(self, name: str) -> BaseAgent:
        for agent in self.agents:
            if agent.name == name:
                return agent
        raise AgentNotFoundError(f"No Agent named '{name}'")

