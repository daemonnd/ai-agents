import asyncio
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from datetime import datetime

from pydantic import BaseModel, Field
from rich import print

from my_from_scratch_agent import log_config  # noqa: F401
from my_from_scratch_agent.agent import BaseAgent, BasicAgent
from my_from_scratch_agent.autonomous.termination import (
    BaseTermination,
    MaxMessageTermination,
    StopMessage,
    TextMentionTermination,
)
from my_from_scratch_agent.cancellation import CancellationToken
from my_from_scratch_agent.chat_completion_client import (
    OllamaChatCompletionClient,
)
from my_from_scratch_agent.context import AgentContext
from my_from_scratch_agent.messages import Message, SystemMessage

logger = logging.getLogger(__name__)

class NoNextAgentError(Exception):
    def __init__(self, *args):
        super().__init__(*args)
class AgentNotFoundError(Exception):
    def __init__(self, *args):
        super().__init__(*args)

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
    @abstractmethod
    async def select_next_agent(self, previous_result: list[Message] | None, previous_agent: BaseAgent | None) -> BaseAgent:
        pass
    @abstractmethod
    async def prepare_context_for_agent(self, context: list[Message]) -> list[Message]:
        pass
    @abstractmethod
    async def update_shared_state(self, context: list[Message]) -> None:
        pass

    def reset(self):
        self.termination.reset()
        self.iterations_passed = 0

    async def execute_agent(self, agent: BaseAgent, messages: list[Message]) -> AsyncGenerator[Message]:
        async for message in agent.run_stream(messages):
            yield message


    async def run_stream(self, task: str | Message | list[Message]) -> AsyncGenerator[Message | AgentResponse]:
        start_time: float = time.perf_counter()
        context = Message.to_message_list(task)
        next_agent: BaseAgent | None = None
        new_messages: list[Message] = []
        stop_message: StopMessage | None = None
        while self.iterations_passed < self.max_iterations:
            logger.info(f"Starting iteration {self.iterations_passed + 1} of {self.max_iterations}")
            next_agent = await self.select_next_agent(new_messages, next_agent) # new_messages are the messages from the last iteration
            new_messages.clear()
            if not next_agent:
                raise NoNextAgentError("There is no next agent, because select_next_agent returned None")
            logger.debug(f"Selected next agent: {next_agent.name}")
            context: list[Message] = await self.prepare_context_for_agent(context)
            logger.debug("Prepared context for next agent, executing it.")
            async for message in self.execute_agent(next_agent, context):
                new_messages.append(message)
                yield message

            context.extend(new_messages)
            self.iterations_passed += 1
            stop_message = self.termination.check(new_messages)
            await self.update_shared_state(context)
            if stop_message:
                logger.info("Termination condition met, interrupting the loop")
                break

        yield AgentResponse(
            messages=context,
            usage=AgentUsage(duration=time.perf_counter() - start_time, llm_calls=0, tokens_input=0, tokens_output=0),
            source=next_agent.name if next_agent else "Unknown",
            stop_message=stop_message or StopMessage(
                reason=f"Max iteration amount of {self.max_iterations} reached",
                source="MaxIterationsReached"
            )
        )

class RoundRobinOrchestrator(BaseOrchestrator):
    def __init__(self, agents: list[BaseAgent], termination: BaseTermination, max_iterations: int = 50) -> None:
        super().__init__(agents, termination, max_iterations)
    async def select_next_agent(self, previous_result: list[Message] | None, previous_agent: BaseAgent | None) -> BaseAgent:
        the_next_one: bool = False
        if not previous_agent:
            return self.agents[0]
        if previous_agent not in self.agents:
            raise AgentNotFoundError(f"The previous agent {previous_agent.name} is not in the agent list: {[agent.name for agent in self.agents]}")
        if previous_agent:
            for agent in self.agents:
                if the_next_one:
                    return agent
                if agent == previous_agent:
                    the_next_one = True
        return self.agents[0]

    async def prepare_context_for_agent(self, context: list[Message]) -> list[Message]:
        context = context.copy()
        to_remove: list[Message] = []
        for message in context:
            if isinstance(message, SystemMessage) and message.source == "orchestrator":
                to_remove.append(message)
        for message in to_remove:
            context.remove(message)
        context.insert(0, SystemMessage(content="Team progress so far:", source="orchestrator"))
        context.append(SystemMessage(content="Now it is your turn", source="orchestrator"))
        return context
    async def update_shared_state(self, context) -> None:
        pass

async def main():
    chat_completion_client = OllamaChatCompletionClient()
    writer = BasicAgent(
        model=chat_completion_client,
        name="writer",
        cancellation_token=CancellationToken(),
        instructions="You are a professional writer of short articles",
        available_tools=[],
        context=AgentContext()
    )
    critic = BasicAgent(
        model=chat_completion_client,
        name="critic",
        cancellation_token=CancellationToken(),
        instructions=("You are a professional critic of short articles. "
        "If the written article from the writer is good enough, make sure to mention 'DONE', which will terminate the process "
        #"Make sure to only use 'DONE' if the article is really good enough. The first time you review the article you should give constructive "
        #"feedback instead of replying with 'DONE' immediately. "
        "IMPORTANT: \n To know when this agent loop is done, the orchestrator will check for the word 'DONE' in your response. so do NOT use 'DONE' if the article is not good enough. "
        "For example, 'your article is not DONE' is something that will trigger the mechanism that the article is done."

        ),
        available_tools=[],
        context=AgentContext()
    )

    orchestrator = RoundRobinOrchestrator(
        agents=[writer, critic],
        termination=(TextMentionTermination("DONE") | MaxMessageTermination(4)),
        max_iterations=50
    )
    async for event in orchestrator.run_stream(task="Write a short article about the benefits of local AI"):
        print(event)
        print()

if __name__ == "__main__":
    asyncio.run(main())