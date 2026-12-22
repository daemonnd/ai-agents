
import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from itertools import chain
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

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
                #"role": getattr(message, "role", None),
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
    model_config = ConfigDict(str_strip_whitespace=True)

    task: str = Field(
        min_length=1,
        description="A clear, specific, non-empty task assigned to the agent."
    )

    agent: str = Field(
        min_length=1,
        description="The exact name of an available agent."
    )

    reasoning: str = Field(
        min_length=1,
        description="A clear explanation of why this agent was selected."
    )

    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the agent assignment and task."
    )


class ExecutionPlan(BaseModel):
    steps: list[ExecutionStep] = Field(
        min_length=1,
        description="A non-empty, ordered list of execution steps."
    )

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
        run_type: Literal["execution", "correction"] | None = Field(default=None)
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

    def __init__(self, agents: list[BaseAgent], termination: BaseTermination | None, llm_client: BaseChatCompletionClient, max_iterations: int = 50, max_planning_retries: int = 3) -> None:
        super().__init__(agents, termination or FunctionTermination(self._is_done), max_iterations)

        self.max_planning_retries: int = max_planning_retries
        self.llm_client = llm_client
        self.first_run: bool = True
        self.execution_state: PlanBasedOrchestrator.ExecutionState
        self.execution_plan: ExecutionPlan 
        self.is_done: bool = False
        self.termination = (self.termination) | FunctionTermination(self._is_done) if self.termination else FunctionTermination(self._is_done)



    async def generate_execution_plan(self) -> AsyncGenerator[ChatCompletionResponse | ExecutionPlan]:
        user_task = self.extract_user_task(self.task)
        messages = []
        logger.info("Starting execution plan generation (max_retries=%d)", self.max_planning_retries)

        if user_task:
            messages.append(UserMessage(
                content=f"""
Act as a professional multi-agent execution planner.

Your responsibility is to create a complete, logically ordered execution plan that allows the available agents to fulfill the user's task.

## User task

{user_task}

## Available agents and their capabilities

{self.get_capabilities_summary()}

## How execution works

Understand the following execution model before creating the plan:

- Each planned step is assigned to exactly one available agent.
- Each agent receives the original user task and the outputs of all agents that executed before it.
- An agent also receives its own assigned task, which describes what it is expected to accomplish in that step.
- Agents do not automatically know what later agents are expected to do unless this is communicated through their assigned task.
- Agents execute their assigned tasks sequentially, following the order defined in your plan.
- After an agent finishes, its result is evaluated by the orchestrator. If the result is insufficient, the orchestrator may request a correction from that agent.
- The execution stops when the final planned step has been completed.

## Your responsibilities

1. Analyze the user's actual objective and identify everything necessary to fulfill it.
2. Break the objective into meaningful subtasks with clear responsibilities.
3. Assign each subtask to the most suitable available agent based on its capabilities.
4. Determine the correct execution order and dependencies between subtasks.
5. Ensure that the plan produces a complete final result, rather than stopping after an intermediate result.
6. Include review and revision steps whenever they are necessary to achieve the requested quality.

## Important planning considerations

- Do not assume that one agent completing its task means the user's overall task is complete.
- Consider whether research, drafting, implementation, evaluation, verification, or revision is necessary.
- When an agent produces an intermediate result that needs to be reviewed, assign a suitable reviewer.
- If the reviewer identifies improvements that must be applied, assign the appropriate agent another step to implement those improvements.
- For example, when producing an article, a suitable sequence might be:
  1. Researcher gathers relevant information.
  2. Writer produces an initial draft.
  3. Critic evaluates the draft against the user's requirements.
  4. Writer incorporates the critic's feedback and produces the final article.
- The reviewer should evaluate the work, not silently take over the responsibilities of the original agent.
- You may assign the same agent multiple times when its responsibilities differ between steps.
- Do not add unnecessary steps. A simple task may only require one agent and one step.
- Do not omit necessary steps merely to keep the plan short.
- Each step must have a concrete, independently understandable task.
- Make sure the final step produces or verifies the actual deliverable requested by the user.

## Output requirements

Return a structured execution plan.

For every step, provide:
- The agent responsible.
- A concise but sufficiently detailed description of its task, make sure to directly address the target agent. Say 'your task' instead of 'the writer's task ...'.
- A brief explanation of why this agent is suitable for the task.
- A confidence score reflecting how suitable the assignment is.

Only assign agents that actually exist in the available agents list.

The plan will be executed exactly in the order you specify. Therefore, think through the entire process before returning it.

Do not execute the task yourself. Your job is to plan its execution.
    """
            ))
        else:
            messages = Message.to_message_list(self.task)
            messages.append(UserMessage(
                content=f"""
Act as a professional multi-agent execution planner.

Your responsibility is to create a complete, logically ordered execution plan that allows the available agents to fulfill the user's actual objective.

## Conversation context

The user's task and relevant requirements are contained in the conversation history provided before this message.

Read the conversation history carefully and identify:

- What the user ultimately wants to accomplish.
- Any explicit requirements, constraints, or preferences.
- What has already been completed or discussed.
- What remains to be done.
- What constitutes a satisfactory final result.

Do not mistake intermediate discussion, questions, or suggestions for the user's actual objective.

## Available agents and their capabilities

{self.get_capabilities_summary()}

## How execution works

Understand the following execution model before creating the plan:

- Each planned step is assigned to exactly one available agent.
- Each agent receives the original conversation history and the outputs of all agents that executed before it.
- An agent also receives its own assigned task, which describes what it is expected to accomplish in that step.
- Agents do not automatically know what later agents are expected to do unless this is communicated through their assigned task.
- Agents execute their assigned tasks sequentially, following the order defined in your plan.
- After an agent finishes, its result is evaluated by the orchestrator. If the result is insufficient, the orchestrator may request a correction from that agent.
- The execution stops when the final planned step has been completed.

## Your responsibilities

1. Identify the user's actual objective from the conversation history.
2. Determine what work is still necessary to achieve that objective.
3. Break the remaining work into meaningful subtasks.
4. Assign each subtask to the most suitable available agent based on its capabilities.
5. Determine the correct execution order and dependencies.
6. Ensure that the plan produces a complete final result rather than stopping after an intermediate result.
7. Include review and revision steps whenever they are necessary to achieve the requested quality.

## Important planning considerations

- Do not assume that the most recent message alone contains the entire task.
- Preserve relevant requirements and constraints from earlier conversation messages.
- Do not unnecessarily repeat work that has already been completed.
- Do not assume that one agent completing its task means the user's overall task is complete.
- Consider whether research, drafting, implementation, evaluation, verification, or revision is necessary.
- When an agent produces an intermediate result that needs to be reviewed, assign a suitable reviewer.
- If the reviewer identifies improvements that must be applied, assign the appropriate agent another step to implement those improvements.
- For example, when producing an article, a suitable sequence might be:
  1. Researcher gathers relevant information.
  2. Writer produces an initial draft.
  3. Critic evaluates the draft against the user's requirements.
  4. Writer incorporates the critic's feedback and produces the final article.
- The reviewer should evaluate the work, not silently take over the responsibilities of the original agent.
- You may assign the same agent multiple times when its responsibilities differ between steps.
- Do not add unnecessary steps. A simple task may only require one agent and one step.
- Do not omit necessary steps merely to keep the plan short.
- Each step must have a concrete, independently understandable task.
- Make sure the final step produces or verifies the actual deliverable requested by the user.

## Output requirements

Return a structured execution plan.

For every step, provide:
- The agent responsible.
- A concise but sufficiently detailed description of its task, make sure to directly address the target agent. Say 'your task' instead of 'the writer's task ...'.
- A brief explanation of why this agent is suitable for the task.
- A confidence score reflecting how suitable the assignment is.

Only assign agents that actually exist in the available agents list.

The plan will be executed exactly in the order you specify. Therefore, think through the entire process before returning it.

Do not execute the task yourself. Your job is to plan its execution.
"""
            ))

        logger.debug(
            "Planning prompt/context prepared (%d message(s)): %s",
            len(messages),
            _format_messages_for_log(messages),
        )

        execution_plan = None

        for i in range(self.max_planning_retries):
            response = None

            logger.info(
                "Planning attempt %d/%d: requesting execution plan from LLM",
                i + 1,
                self.max_planning_retries,
            )

            try:
                response = await self.llm_client.create(
                    messages=messages,
                    tools=[],
                    cancellation_token=CancellationToken(),
                    output_format=ExecutionPlan
                )

                if response.response_message is not None:
                    messages.append(AssistantMessage(
                        source="orchestrator",
                        content=response.response_message
                    ))

                yield response
                if response.structured_output is not None:
                    execution_plan = response.structured_output
                else:
                    execution_plan = ExecutionPlan.model_validate_json(response.response_message)

                available_agents = {
                    agent.name for agent in self.agents
                }

                for step in execution_plan.steps:
                    if step.agent not in available_agents:
                        raise ValueError(
                            f"Unknown agent: {step.agent}"
                        )
            except (ValidationError, json.JSONDecodeError, ValueError) as e:
                logger.warning(
                    "Planning attempt %d/%d failed plan validation/parsing: %s",
                    i + 1,
                    self.max_planning_retries,
                    e,
                )

                messages.append(UserMessage(
                    source="orchestrator",
                    content=f"""
The Generated Model is not correct, please correct it and reply with the correct version of this.
{str(e.errors(include_url=False)) if isinstance(e, ValidationError) else e!s}
    """
                ))

                logger.debug(
                    "Planning context after failed attempt %d (%d message(s)): %s",
                    i + 1,
                    len(messages),
                    _format_messages_for_log(messages),
                )

            else:
                logger.info(
                    "Planning attempt %d/%d succeeded: generated %d step(s)",
                    i + 1,
                    self.max_planning_retries,
                    len(execution_plan.steps),
                )

                for idx, step in enumerate(execution_plan.steps):
                    logger.info(
                        "Planned step %d: agent='%s' task='%s'",
                        idx,
                        step.agent,
                        step.task[:80] + ("..." if len(step.task) > 80 else ""),
                    )

                yield execution_plan
                break

        if execution_plan is None:
            logger.error(
                "Execution plan generation failed after %d attempt(s)",
                self.max_planning_retries,
            )
            raise AgentExecutionError(
                f"Failed to generate execution plan, max retries {self.max_planning_retries} exhausted, messages: {messages}"
            )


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
""")
            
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
    chat_completion_client = OllamaChatCompletionClient(model="mimo-v2.6:9b")   #"qwen3.5:4b")

    analyst = Agent(
        model=chat_completion_client,
        name="analyst",
        description="Analyses requirements and identifies relevant information",
        cancellation_token=CancellationToken(),
        instructions="Analyse the given task and identify important requirements and constraints.",
        available_tools=[],
    )

    planner = Agent(
        model=chat_completion_client,
        name="planner",
        description="Develops practical plans and schedules",
        cancellation_token=CancellationToken(),
        instructions="Develop practical, realistic and well-structured plans.",
        available_tools=[],
    )

    evaluator = Agent(
        model=chat_completion_client,
        name="evaluator",
        description="Evaluates plans and identifies weaknesses",
        cancellation_token=CancellationToken(),
        instructions="Critically evaluate plans and identify concrete improvements.",
        available_tools=[],
    )

    orchestrator = PlanBasedOrchestrator(
        agents=[analyst, planner, evaluator],
        termination=None,
        max_iterations=50,
        llm_client=chat_completion_client
    )

    async for event in orchestrator.run_stream(
        task=(
            "Create a realistic one-week study schedule for a student who has "
            "three upcoming exams: Mathematics, Biology and English.\n\n"

            "The student has the following constraints:\n"
            "- 2 hours available for studying on weekdays.\n"
            "- 4 hours available on Saturday and Sunday.\n"
            "- Mathematics is the most difficult subject.\n"
            "- The student wants to keep Sunday evening free.\n"
            "- Include short breaks between study sessions.\n\n"

            "The final schedule should distribute study time sensibly across "
            "all three subjects, give priority to Mathematics, and be realistic "
            "enough for the student to follow.\n\n"

            "Present the result as a clear weekly schedule and briefly explain "
            "why the study time was distributed this way."
        )
    ):
        formatted_event = (
            event.model_copy(update={"content": event.content[:100]})
            if getattr(event, "content", None)
            else event
        )
        logger.info("Event: %s", formatted_event)


if __name__ == "__main__":
    asyncio.run(main())