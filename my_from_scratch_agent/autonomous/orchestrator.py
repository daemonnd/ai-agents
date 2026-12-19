
import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from itertools import chain
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from my_from_scratch_agent import log_config  # noqa: F401
from my_from_scratch_agent.agent import Agent, BaseAgent
from my_from_scratch_agent.autonomous.base_orchestrator import BaseOrchestrator
from my_from_scratch_agent.autonomous.errors import (
    AgentExecutionError,
    AgentNotFoundError,
)
from my_from_scratch_agent.autonomous.termination import (
    BaseTermination,
    FunctionTermination,
    TextMentionTermination,
)
from my_from_scratch_agent.autonomous.types._agent import AgentResponse
from my_from_scratch_agent.autonomous.types._llm import ChatCompletionResponse
from my_from_scratch_agent.autonomous.types._orchestrator import OrchestratorResponse
from my_from_scratch_agent.cancellation import CancellationToken
from my_from_scratch_agent.chat_completion_client import (
    BaseChatCompletionClient,
    OllamaChatCompletionClient,
)
from my_from_scratch_agent.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    UserMessage,
)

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


def _format_message_batches_for_log(
    message_batches: dict[str, list[Message]],
    content_limit: int = 50,
) -> dict[str, list[dict[str, object]]]:
    """Return a compact, readable summary of message batches keyed by agent name."""
    return {
        agent_name: _format_messages_for_log(messages, content_limit=content_limit)
        for agent_name, messages in message_batches.items()
    }


class RoundRobinOrchestrator(BaseOrchestrator):
    def __init__(self, agents: list[BaseAgent], termination: BaseTermination, max_iterations: int = 50) -> None:
        super().__init__(agents, termination, max_iterations)
    async def select_next_agent(self, task: list[Message], previous_messages_summary: list[Message] | None, last_result: dict[str, list[Message]] | None, previous_agent: BaseAgent | None) -> BaseAgent:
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
    async def update_shared_state(self, new_messages: dict[str, list[Message]], last_agent_context: list[Message]) -> None:
        self.shared_context.extend(new_messages.values())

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
    With qwen3.5:9b/mimo-v2.9:9b, the selection was always pretty much correct.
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
    async def update_shared_state(self, new_messages: dict[str, list[Message]], last_agent_context: list[Message]) -> None:
        logger.debug("Updating shared state with %d new message batches", len(new_messages))
        self.shared_context.extend(new_messages.values())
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
    async def select_next_agent(
            self, 
            task: list[Message], 
            previous_messages_summary: list[Message] | None, 
            last_result: dict[str, list[Message]] | None, 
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
        logger.debug(
            "Context for agent selection (%d message(s)): %s",
            len(next_agent_selection_context),
            _format_messages_for_log(next_agent_selection_context),
        )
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

        logger.info("Selected next agent: %s (confidence=%.2f)", result.name, result.confidence)
        logger.debug("Selection reasoning for '%s': %s", result.name, result.reasoning)
        return self.get_agent_by_name(result.name)

class ExecutionStep(BaseModel):
    task: str = Field(description="The task the agent gets")
    agent: str = Field(description="The name of the agent that gets the task")
    reasoning: str = Field(description="Why that agent was chosen for that task")
    confidence_score: float = Field(ge=0, le=1, description="The confidence in that decision")

class ExecutionPlan(BaseModel):
    steps: list[ExecutionStep] = Field(description="Ordered list of the steps to be executed")

class StepProgressEvaluation(BaseModel):
    step_completed: bool = Field(description="Whether the step execution is successful")
    failure_reason: str = Field(description="If the step failed, why that is the case")
    confidence_score: float = Field(description="Confidence in the decision")
    suggested_improvements: list[str] = Field(description="List of suggested improvements for the next attempt")


class PlanBasedOrchestrator(BaseOrchestrator):
    class ExecutionState(BaseModel):
        """
        Parameters:
            last_to_current_agent_indices: list holds the already processed agent steps and the last one on the list is the step index that should be executed right now / is currently getting executed
            run_type:  `execution`, when the next agent should execute the task, `correction` when the next agent already executed the task, but it wasn't successful
            last_step_progress_evaluation: StepProgressEvaluation contains feedback, failure reasons and suggested improvements if the `run_type` is `correction`
            correction_conversation_histories:  all of the conversation histories of the agents that failed on the first tried and may need multiple iterations to complete
        """
        last_to_current_agent_indices: list[int] = Field(default_factory=list)
        run_type: Literal["execution", "correction"] | None = None
        step_progress_evaluations: dict[int, list[StepProgressEvaluation]] = Field(default_factory=dict)
        correction_conversation_histories: dict[int, list[Message]] = Field(default_factory=dict)

        @classmethod
        def from_plan(cls, plan: ExecutionPlan) -> ExecutionState:
            empty_value_dict: dict[int, list] = {}
            for index, _ in enumerate(plan.steps):
                empty_value_dict[index] = []
            return cls(
                step_progress_evaluations={
                    index: [] for index, _ in enumerate(plan.steps)
                },
                correction_conversation_histories={
                    index: [] for index, _ in enumerate(plan.steps)
                }
            )

    def __init__(self, agents: list[BaseAgent], termination: BaseTermination, llm_client: BaseChatCompletionClient, max_iterations: int = 50, max_retries: int = 3) -> None:
        super().__init__(agents, termination, max_iterations)



        self.max_retries = max_retries
        self.llm_client = llm_client
        self.first_run: bool = True
        self.execution_state: PlanBasedOrchestrator.ExecutionState
        self.execution_plan: ExecutionPlan 
        self.is_done: bool = False
        self.termination = (self.termination) | FunctionTermination(self._is_done)



    async def generate_execution_plan(self) -> AsyncGenerator[ChatCompletionResponse | ExecutionPlan]:
        user_task = self.extract_user_task(self.task)
        messages = []
        logger.info("Starting execution plan generation (max_retries=%d)", self.max_retries)
        if user_task:
            messages.append(UserMessage(
                content=f"""
Act as a professional planner.

This is the task from the user: {user_task}

Your task is to split that task into several subtasks, that the other agents can do.

The available Agents and their capabilities: 
{self.get_capabilities_summary()}

Make sure to provide a concise and clear task for each agent, and explain briefly why you made that decision.

If the task only takes 2 or 3 steps, that is fine.

You are allowed to assign one agent twice, for example once for doing a first draft, then pick a reviewer and then pick the agent that wrote the first draft again.
You have to be the one giving review/revision responsibilities 
and the plan will be executed exactly as you say it. 
Each agent receives the output of all the ones before them. 
The execution stops once the final step is completed.

You are only allowed to assign agents to steps that actually exist.
"""
            ))
        else:
            messages = Message.to_message_list(self.task)
            messages.append(UserMessage(
                content=f"""
Act as a professional planner.

The task from the user should be in the previous conversation history.

Your task is to split that task into several subtasks, that the other agents can do.

The available Agents and their capabilities: 
{self.get_capabilities_summary()}

Make sure to provide a concise and clear task for each agent, and explain briefly why you made that decision.

If the task only takes 2 or 3 steps, that is fine.
"""
            ))
        logger.debug(
            "Planning prompt/context prepared (%d message(s)): %s",
            len(messages),
            _format_messages_for_log(messages),
        )
        

        execution_plan = None # initialize it with None so we don't get a ValueError later in the case it fails
        for i in range(self.max_retries):
            logger.info("Planning attempt %d/%d: requesting execution plan from LLM", i + 1, self.max_retries)
            try:
                response = await self.llm_client.create(
                    messages=messages,
                    tools=[],
                    cancellation_token=CancellationToken(),
                    output_format=ExecutionPlan
                )
                yield response
                if response.structured_output:
                    execution_plan = response.structured_output
                else:
                    raise ValueError(
                        f"There is not structured output generated even though an ExecutionPlan has been provided: {response}"
                    )
            except (ValidationError, json.JSONDecodeError) as e:
                logger.warning("Planning attempt %d/%d failed plan validation/parsing: %s", i + 1, self.max_retries, e)
                logger.debug(
                    "Planning context after failed attempt %d (%d message(s)): %s",
                    i + 1,
                    len(messages),
                    _format_messages_for_log(messages),
                )
                messages.append(UserMessage(source="orchestrator", content=f"""
The Generated Model is not correct, please make it correctly this time
{e!s}
"""))
            else:
                logger.info("Planning attempt %d/%d succeeded: generated %d step(s)", i + 1, self.max_retries, len(execution_plan.steps))
                for idx, step in enumerate(execution_plan.steps):
                    logger.info("Planned step %d: agent='%s' task='%s'", idx, step.agent, step.task[:80] + ("..." if len(step.task) > 80 else ""))
                yield execution_plan
                break
        if not execution_plan:
            logger.error("Execution plan generation failed after %d attempt(s)", self.max_retries)
            raise AgentExecutionError(f"Failed to generate execution plan, max retries {self.max_retries} exhausted, messages: {messages}")


    async def validate_result(
            self, 
            agent_name: str, 
            agent_task: str, 
            agent_result: str | None, 
        ) -> StepProgressEvaluation:
        """
        Method to validate the result that an agent produced
        Parameters:
            agent_name: str the name of the agent that did the work that should be validated
            agent_task: str the task the agent got assigned during execution plan generation
        Returns:
            StepProgressEvaluation containing success, feedback, improvements

        """
        current_agent = self.execution_state.last_to_current_agent_indices[-1]
        logger.info("Starting validation for step %d (agent='%s')", current_agent, agent_name)
        logger.debug("Validation target task for '%s': %s", agent_name, agent_task)
        if agent_result:
            logger.debug(
                "Validation input result preview for '%s': %s",
                agent_name,
                agent_result[:100] + ("..." if len(agent_result) > 100 else ""),
            )
        try:
            messages = self.execution_state.correction_conversation_histories[current_agent]
        except KeyError:
            messages = []
        user_task = self.extract_user_task(self.task)
        if user_task:
            review_prompt = UserMessage(
                    source="orchestrator",
                    content=f"""
You are a professional reviewer of the following task.

What the user wants should be at the top of the conversation history.

That is the task the agent '{agent_name}' got: 
{agent_task}

That is the result that that agent produced:
{agent_result}

Check the agent's task against its result strictly, only choose that the task is completed if that is truly the case.

If the the task did not complete successfully, make sure to be clear and concise about why it is not completed yet 
and what could be improved to mark it as completed.
"""
                )
            
        else:
            review_prompt = UserMessage(
                source="orchestrator",
                content=f"""
You are a professional reviewer of the following task.

That is the task the agent '{agent_name}' got: 
{agent_task}

That is the result that that agent produced:
{agent_result}

Check the agent's task against its result strictly, only choose that the task is completed if that is truly the case.

Make sure to only validate whether the agent completed its task, NOT whether it completed the user task, that should not be the case

If the the task did not complete successfully, make sure to be clear and concise about why it is not completed yet 
and what could be improved to mark it as completed.
"""     )

        messages.append(review_prompt)
        logger.debug(
            "Validation prompt/messages for step %d (%d message(s)): %s",
            current_agent,
            len(messages),
            _format_messages_for_log(messages),
        )
        response = await self.llm_client.create(
            messages=messages,
            tools=[],
            cancellation_token=CancellationToken(),
            output_format=StepProgressEvaluation
        )
        if response.structured_output:
            validation_result: StepProgressEvaluation = response.structured_output
            if validation_result.step_completed:
                logger.info(
                    "Validation succeeded for step %d (agent='%s', confidence=%.2f)",
                    current_agent,
                    agent_name,
                    validation_result.confidence_score,
                )
            else:
                logger.warning(
                    "Validation failed for step %d (agent='%s', confidence=%.2f): %s",
                    current_agent,
                    agent_name,
                    validation_result.confidence_score,
                    validation_result.failure_reason,
                )
                if validation_result.suggested_improvements:
                    logger.info(
                        "Validation suggested improvements for step %d (agent='%s'): %s",
                        current_agent,
                        agent_name,
                        validation_result.suggested_improvements,
                    )
            return validation_result
        else:
            raise ValueError(f"Expected a value for structured output, but did not get it in chat completion response: {response}")


    
    async def run_stream(self, task: str | Message | list[Message]) -> AsyncGenerator[Message | ChatCompletionResponse | AgentResponse | OrchestratorResponse]:
        logger.info("Starting PlanBasedOrchestrator run")
        self.task = task
        # generate the plan from the task before the loop starts
        async for response in self.generate_execution_plan(): # it will not return None, because there is no return path for None
            if isinstance(response, ExecutionPlan):
                self.execution_plan = response
            else:
                yield response
        self.execution_state = self.ExecutionState.from_plan(self.execution_plan)
        yield AssistantMessage(
            source="orchestrator_agent",
            content=self.execution_plan.model_dump_json()
        )
        logger.info("Generated execution plan with %d step(s)", len(self.execution_plan.steps))
        logger.debug("Execution plan: %s", self.execution_plan.model_dump_json())

        # set the current agent to the first one in the ExecutionPlan
        if self.execution_plan:
            self.execution_state.last_to_current_agent_indices.clear()
            self.execution_state.last_to_current_agent_indices.append(0)
            self.execution_state.run_type = "execution"
        else:
            raise ValueError(f"The execution plan {self.execution_plan} seems to be empty.")
        logger.debug("Starting main orchestration loop")
        # start the loop once the execution plan is done
        async for event in super().run_stream(task):
            yield event

    def _is_done(self, _: dict[str, list[Message]]):
        return self.is_done
    async def update_shared_state(self, new_messages: dict[str, list[Message]], last_agent_context: list[Message]) -> None:
        """
        Method that gets the new messages from the last agent and that agent's context and validates the result. And if the result is valid, it will move on, it will set the current agent to the next logical agent from the execution step, like from the execution plan. If it isn't the case, it will keep it how it is.
        1. Validate the previous agent work using validate_result()
        2. Based on that, 

        """
        if self.execution_state.last_to_current_agent_indices:
            current_agent = self.execution_state.last_to_current_agent_indices[-1]
        else:
            raise ValueError(f"Execution state is missing last to current agent indices: {self.execution_state}")

        logger.debug(
            "Updating shared state for step %d with %d message batch(es): %s",
            current_agent,
            len(new_messages),
            _format_message_batches_for_log(new_messages),
        )
        logger.debug(
            "Last agent context for step %d (%d message(s)): %s",
            current_agent,
            len(last_agent_context),
            _format_messages_for_log(last_agent_context),
        )

        last_agent_name: str | None = None
        last_agent_message: AssistantMessage | None = None

        for agent_name, messages in reversed(new_messages.items()):
            for message in reversed(messages):
                if isinstance(message, AssistantMessage):
                    last_agent_name = agent_name
                    last_agent_message = message
                    break
            if last_agent_message is not None:
                break

        if last_agent_message is None or last_agent_name is None:
            raise ValueError(
                f"No last agent message found, these are the messages: {new_messages}, "
                "none of them seems to be an AssistantMessage to validate"
            )

        agent_task: str | None = None
        for step in self.execution_plan.steps:
            if step.agent == last_agent_name:
                agent_task = step.task
                break

        if not agent_task:
            raise ValueError(f"The agent task {agent_task} seems to not exist in the execution plan: {self.execution_plan}")
        logger.info("Evaluating step %d result from agent '%s'", current_agent, last_agent_name)
        validation_result = await self.validate_result(
            agent_name=last_agent_name,
            agent_result=last_agent_message.content, # it can't be None, there is a check for that above
            agent_task=agent_task,
        )
        if validation_result.step_completed:
            logger.info("Step %d completed successfully by agent '%s'", current_agent, last_agent_name)
            # append the successful results to the shared task conversation history
            for message in chain.from_iterable(new_messages.values()):
                if isinstance(message, UserMessage):
                    continue
                else:
                    self.shared_context.append(message)
            # check whether we are already on the last step before assigning the next one
            if self.execution_state.last_to_current_agent_indices:
                if len(self.execution_plan.steps) > current_agent + 1:
                    next_index = current_agent + 1
                    self.execution_state.last_to_current_agent_indices.append(next_index)
                    logger.info("Decision: advancing to step %d (agent='%s')", next_index, self.execution_plan.steps[next_index].agent)
                else:
                    logger.info("Plan execution finished (all %d step(s) completed)", len(self.execution_plan.steps))
                    logger.debug("Final execution state: %s", self.execution_state.model_dump())
                    self.is_done = True
            else:
                self.execution_state.last_to_current_agent_indices.append(current_agent + 1)
                logger.info("Decision: initialized execution at step %d", current_agent + 1)
        else:
            self.execution_state.step_progress_evaluations[current_agent].append(validation_result)
            self.execution_state.run_type = "correction"
            self.execution_state.correction_conversation_histories[
                current_agent
            ].extend(chain.from_iterable(new_messages.values()))
            logger.warning(
                "Step %d failed validation for agent '%s': %s",
                current_agent,
                last_agent_name,
                validation_result.failure_reason,
            )
            logger.info("Decision: staying on step %d in correction mode (retry context size=%d messages)", current_agent, len(self.execution_state.correction_conversation_histories[current_agent]))
            if validation_result.suggested_improvements:
                logger.info(
                    "Suggested improvements for step %d: %s",
                    current_agent,
                    validation_result.suggested_improvements,
                )

    async def prepare_context_for_agent(self, shared_context: list[Message]) -> list[Message]:
        current_agent = self.execution_state.last_to_current_agent_indices[-1]
        context_for_next_agent: list[Message] = []
        if self.execution_state.run_type == "execution":
            logger.debug(
                "Preparing execution context for step %d (agent='%s') using shared context (%d message(s))",
                current_agent,
                self.execution_plan.steps[current_agent].agent,
                len(shared_context),
            )
            context_for_next_agent.extend(shared_context)
            context_for_next_agent.append(
                UserMessage(
                    source="orchestrator",
                    content=self.execution_plan.steps[current_agent].task
                )
            )
            logger.debug(
                "Prepared execution context for step %d (%d message(s)): %s",
                current_agent,
                len(context_for_next_agent),
                _format_messages_for_log(context_for_next_agent),
            )
            return context_for_next_agent
        else:
            current_agent = self.execution_state.last_to_current_agent_indices[-1]
            correction_history = self.execution_state.correction_conversation_histories[current_agent]
            logger.info(
                "Preparing correction context for step %d (agent='%s') with %d message(s)",
                current_agent,
                self.execution_plan.steps[current_agent].agent,
                len(correction_history),
            )
            context_for_next_agent.extend(correction_history)
            logger.debug(
                "Prepared correction context for step %d (%d message(s)): %s",
                current_agent,
                len(context_for_next_agent),
                _format_messages_for_log(context_for_next_agent),
            )
            return context_for_next_agent

    async def select_next_agent(
            self, 
            task: list[Message], 
            previous_messages_summary: list[Message] | None, 
            last_result: dict[str, list[Message]] | None, 
            previous_agent: BaseAgent | None
        ) -> BaseAgent:
        current_agent = self.execution_state.last_to_current_agent_indices[-1]
        if current_agent is not None:
            selected_agent_name = self.execution_plan.steps[current_agent].agent
            logger.debug("Selecting planned agent '%s' for step %d", selected_agent_name, current_agent)
            return self.get_agent_by_name(selected_agent_name)
        else:
            raise ValueError(f"The current agent {current_agent} seems to be empty/None")

    def reset(self):
        self.execution_plan = None
        return super().reset()

async def main():
    chat_completion_client = OllamaChatCompletionClient(model="mimo-v2.6:9b")
    writer = Agent(
        model=chat_completion_client,
        description="Writer of articles",
        name="writer",
        cancellation_token=CancellationToken(),
        instructions="You are a professional writer of short articles",
        available_tools=[],
    )
    critic = Agent(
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
    )
    researcher = Agent(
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

    orchestrator = PlanBasedOrchestrator(
        agents=[researcher, writer, critic],
        termination=TextMentionTermination("DONE"),
        max_iterations=50,
        llm_client=chat_completion_client
    )
    async for event in orchestrator.run_stream(task="Write a 100 word article about the benefits of local AI"):
        formatted_event = (
            event.model_copy(update={"content": event.content[:100]})
            if getattr(event, "content", None)
            else event
        )
        logger.info("Event: %s", formatted_event)

if __name__ == "__main__":
    asyncio.run(main())