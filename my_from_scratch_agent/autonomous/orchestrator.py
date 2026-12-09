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
    BaseChatCompletionClient,
    OllamaChatCompletionClient,
)
from my_from_scratch_agent.context import AgentContext
from my_from_scratch_agent.messages import (
    Message,
    SystemMessage,
    UserMessage,
)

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
        self.shared_context: list[Message] = []
    @abstractmethod
    async def select_next_agent(self, task: list[Message], previous_messages_summary: list[Message] | None, last_result: list[Message] | None, previous_agent: BaseAgent | None) -> BaseAgent:
        pass
    @abstractmethod
    async def prepare_context_for_agent(self, shared_context: list[Message]) -> list[Message]:
        """
        Prepares the context with that the next agent will be executed with.
        It receives a copy of the `shared_context` attribute as input and returns the context that the next agent should run with.
        """

    @abstractmethod
    async def update_shared_state(self, new_messages: list[Message]) -> None:
        """
        Update the shared state of the orchestrator. For updating the shared context, use the attribute shared_context
        The `new_messages` contains the response messages from the executed agent, without any agent-specific messages
        `shared_context` gets appended to each agent's context that get executed (from `agents`)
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

    async def execute_agent(self, agent: BaseAgent, messages: list[Message], user_task: str | None) -> AsyncGenerator[Message]:
        async for message in agent.run_stream(messages, user_task=user_task):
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
        user_task = self.extract_user_task(task)
        start_time: float = time.perf_counter()
        task = Message.to_message_list(task)
        self.shared_context = task.copy()
        next_agent: BaseAgent | None = None
        new_messages: list[Message] = []
        stop_message: StopMessage | None = None
        while self.iterations_passed < self.max_iterations:
            print(f"Starting iteration {self.iterations_passed + 1} of {self.max_iterations}")
            next_agent = await self.select_next_agent(
                task=task, 
                last_result=new_messages, 
                previous_agent=next_agent, 
                previous_messages_summary=self.get_previous_events_summary_for_selection(self.shared_context)
            ) # new_messages are the messages from the last iteration
            new_messages.clear()
            if not next_agent:
                raise NoNextAgentError("There is no next agent, because select_next_agent returned None")
            print(f"Selected next agent: {next_agent.name}")
            agent_context: list[Message] = await self.prepare_context_for_agent(self.shared_context.copy())
            print("Prepared context for next agent, executing it.")
            async for message in self.execute_agent(next_agent, agent_context, user_task=user_task):
                new_messages.append(message)
                yield message

            await self.update_shared_state(new_messages)
            self.iterations_passed += 1
            stop_message = self.termination.check(new_messages)
            if stop_message:
                print("Termination condition met, interrupting the loop")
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

class RoundRobinOrchestrator(BaseOrchestrator):
    def __init__(self, agents: list[BaseAgent], termination: BaseTermination, max_iterations: int = 50) -> None:
        super().__init__(agents, termination, max_iterations)
    async def select_next_agent(self, task: list[Message], previous_messages_summary: list[Message] | None, last_result: list[Message] | None, previous_agent: BaseAgent | None) -> BaseAgent:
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

    async def prepare_context_for_agent(self, shared_context: list[Message]) -> list[Message]:
        context = shared_context
        to_remove: list[Message] = []
        for message in context:
            if isinstance(message, SystemMessage) and message.source == "orchestrator":
                to_remove.append(message)
        for message in to_remove:
            context.remove(message)
        context.insert(0, SystemMessage(content="Team progress so far:", source="orchestrator"))
        context.append(SystemMessage(content="Now it is your turn", source="orchestrator"))
        return context
    async def update_shared_state(self, new_messages) -> None:
        self.shared_context.extend(new_messages)

class NextAgentSelection(BaseModel):
    name: str = Field(description="The next agent's name")
    reasoning: str = Field(description="Why this agent got selected")
    confidence: float = Field(ge=0.0, le=1.0, description="The selection confidence. 0.0: not confident at all, 1.0: very confident")


class AIOrchestrator(BaseOrchestrator):
    """
    AI-driven Orchestrator class
    It uses the model from `llm_client` to intelligently and dynamically select the next model
    in order to complete the task.

    Known issue:
    it is not fully clear what happened, but there is a problem with the selection or agent execution mechanism.
    With qwen3.5:9b/mimov2.9:9b, the selection was always pretty much correct.
    When switching to qwen3.5:4b, the selection was researcher -> critic which does not make real sense because:
    - the critic is there for reviewing the article, not the research
    - the researcher's output was article-like or was an article which led to the selector to choose the critic to review the "article"
    it is not clear why or which one of these 2 happened.
    """
    def __init__(self, agents: list[BaseAgent], termination: BaseTermination, llm_client: BaseChatCompletionClient, max_iterations: int = 50, ) -> None:
        super().__init__(agents, termination, max_iterations)
        self.llm_client = llm_client
        self._test_selection_index = 0
    async def prepare_context_for_agent(self, shared_context: list[Message]) -> list[Message]:
        context = shared_context
        context.insert(0, SystemMessage(content="Team progress so far:", source="orchestrator"))
        context.append(SystemMessage(content="Now it is your turn", source="orchestrator"))
        return context
    async def update_shared_state(self, new_messages: list[Message]) -> None:
        self.shared_context.extend(new_messages)
    def get_previous_events_summary_for_selection(self, context: list[Message]) -> list[Message]:
        #formatted_messages = [
            #m.model_copy(update={"content": f"{m.content[:100]}... "})
            #if isinstance(m, AssistantMessage)
            #else m
            #for m in context 
        #]
        #return formatted_messages
        return context.copy()
        

    def format_next_agent_selection(
        self,
        conversation_history: list[Message],
        selection_prompt: str,
    ) -> list[Message]:
        return [
            *conversation_history,
            UserMessage(
                source="orchestrator",
                content=selection_prompt,
            ),
        ]

    async def sselect_next_agent(
        self,
        task,
        previous_messages_summary,
        last_result,
        previous_agent,
    ) -> BaseAgent:

        sequence = ["researcher", "writer", "researcher"]

        if self._test_selection_index >= len(sequence):
            raise RuntimeError("Test selection sequence exhausted")

        agent_name = sequence[self._test_selection_index]
        self._test_selection_index += 1

        print(f"[TEST SELECTOR] Selecting: {agent_name}")

        return self.get_agent_by_name(agent_name)

    async def select_next_agent(
            self, 
            task: list[Message], 
            previous_messages_summary: list[Message] | None, 
            last_result: list[Message] | None, 
            previous_agent: BaseAgent | None
        ) -> BaseAgent:
        selection_prompt = f"""You are coordinating a team of AI agents working collaboratively on a task.

Available agents and their capabilities:
{self.get_capabilities_summary()}

Recent conversation history:
above

Based on the conversation context and each agent's specific capabilities, choose which agent should respond next to move the conversation or task forward. Consider:
- What type of response is needed right now?
- Which agent's skills/tools best match the current need?
- Natural flow of the conversation
- Avoiding repetitive selections unless justified

Select the most appropriate agent and explain your reasoning. Your reason should be a single clean and clear line."""

        next_agent_selection_context = self.format_next_agent_selection(
            selection_prompt=selection_prompt,
            conversation_history=self.shared_context
        )
        debug_messages = [
            m.model_copy(update={"content": m.content[:100]})
            if getattr(m, "content", None)
            else m
            for m in next_agent_selection_context
        ]
        
        print(f"context for agent selection: {debug_messages}")
        response = await self.llm_client.create(
            messages=next_agent_selection_context,
            cancellation_token=CancellationToken(),
            tools=[],
            output_format=NextAgentSelection,
        )

        if not response.response_message:
            raise ValueError("LLM returned no content to parse into NextAgentSelection.")
        

        result: NextAgentSelection = NextAgentSelection.model_validate_json(
            response.response_message
        )

        print(f"Selected next agent: {result}")
        return self.get_agent_by_name(result.name)
    def get_agent_by_name(self, name: str) -> BaseAgent:
        for agent in self.agents:
            if agent.name == name:
                return agent
        raise AgentNotFoundError(f"No Agent named '{name}'")
    def get_capabilities_summary(self) -> str:
        capabilities_summary: str = ""
        for agent in self.agents:
            capabilities_summary += f"\n- {agent.name}: {agent.description}"
            if agent.available_tools:
                capabilities_summary += "   Available Tools to that agent:"
                for tool in agent.available_tools:
                    capabilities_summary += f"  - {tool.name}: {tool.description}"
        return capabilities_summary


async def main():
    chat_completion_client = OllamaChatCompletionClient(model="qwen3.5:4b")
    writer = BasicAgent(
        model=chat_completion_client,
        description="Writer of articles",
        name="writer",
        cancellation_token=CancellationToken(),
        instructions="You are a professional writer of short articles",
        available_tools=[],
        context=AgentContext()
    )
    critic = BasicAgent(
        model=chat_completion_client,
        name="critic",
        description="critic of articles",
        cancellation_token=CancellationToken(),
        instructions=("You are a professional critic of short articles. "
        "If the written article from the writer is good enough, make sure to mention 'DONE', which will terminate the process "
        "Make sure to only use 'DONE' if the article is really good enough. The first time you review the article you should give constructive "
        "feedback instead of replying with 'DONE' immediately. Do NOT reply with 'DONE' on the first iteration. "
        "DO NOT REPLY WITH 'DONE' ANYWHERE ON YOUR FIRST MESSAGE"
        "IMPORTANT: \n To know when this agent loop is done, the orchestrator will check for the word 'DONE' in your response. so do NOT use 'DONE' if the article is not good enough. "
        "For example, 'your article is not DONE' is something that will trigger the mechanism that the article is done."

        ),
        available_tools=[],
        context=AgentContext()
    )
    researcher = BasicAgent(
        model=chat_completion_client,
        name="researcher",
        description="researcher for searching infos and arguments for the articles",
        available_tools=[],
        instructions=("You are a professional researcher for articles. You research the information that the article should actually contain "
        "Make sure that you structure yourself in bullet points so that the writer can easily distinguish the facts "
        "Also include (if it matches the user request), pros and cons of the topic in question "
        "IMPORTANT: do NOT write the article, only output the facts and arguments the writer will need to write it afterwards"
                      )
    )

    orchestrator = AIOrchestrator(
        agents=[researcher, writer, critic],
        termination=(TextMentionTermination("DONE") | MaxMessageTermination(6)),
        max_iterations=50,
        llm_client=OllamaChatCompletionClient(model="qwen3.5:4b")
    )
    async for event in orchestrator.run_stream(task="Write a short article about the benefits of local AI"):
        formatted_event = (
            event.model_copy(update={"content": event.content[:100]})
            if getattr(event, "content", None)
            else event
        )
        print(f"event: {formatted_event}")
        print()

if __name__ == "__main__":
    asyncio.run(main())