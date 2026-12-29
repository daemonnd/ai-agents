import inspect
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel

from my_from_scratch_agent.agent import BaseAgent
from my_from_scratch_agent.messages import AssistantMessage
from my_from_scratch_agent.workflow.context import WorkflowContext
from my_from_scratch_agent.workflow.exceptions import StepExecutionError

logger = logging.getLogger(__name__)

# The first step declares one model type; all other steps declare which value
# type they expect from each upstream step ID.
InputType = type[BaseModel] | dict[str, type[BaseModel]]


def validate_step_input(
    step_id: str,
    input_data: Any,
    input_type: InputType,
    expected_keys: set[str] | None = None,
) -> None:
    """Validate the data a step is about to receive.

    A first step gets a single ``BaseModel``. Every other step gets a raw dict
    keyed by upstream step IDs, with ``input_type`` mapping each of those IDs to
    the type its value must have. ``expected_keys`` narrows the required keys to
    the predecessors that actually completed; skipped or failed predecessors
    are omitted entirely (never passed as ``None``).
    """
    if isinstance(input_type, dict):
        if not isinstance(input_data, dict):
            raise TypeError(
                f"Step '{step_id}' expects a dict input keyed by step ID, "
                f"got {type(input_data).__name__}"
            )

        required_keys = set(input_type) if expected_keys is None else set(expected_keys)

        unexpected_keys = set(input_data) - required_keys
        if unexpected_keys:
            raise TypeError(
                f"Step '{step_id}' received unexpected input key(s) "
                f"{sorted(unexpected_keys)}"
            )
        missing_keys = required_keys - set(input_data)
        if missing_keys:
            raise TypeError(
                f"Step '{step_id}' is missing input from step(s) {sorted(missing_keys)}"
            )

        for key, value in input_data.items():
            declared_type = input_type.get(key)
            if declared_type is None:
                raise TypeError(
                    f"Step '{step_id}' has no declared input type for step '{key}'"
                )
            if not isinstance(value, declared_type):
                raise TypeError(
                    f"Input from step '{key}' has type {type(value).__name__}, "
                    f"expected {_type_name(declared_type)} for step '{step_id}'"
                )
        return

    if not isinstance(input_data, input_type):
        raise TypeError(
            f"Input data of type {type(input_data).__name__} is not compatible "
            f"with expected input type {_type_name(input_type)}"
        )


def _type_name(declared_type: Any) -> str:
    return getattr(declared_type, "__name__", repr(declared_type))


class StepMetadata(BaseModel):
    name: str
    max_retries: int = 1
    timeout_seconds: int | None = None


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    AWAITING_DEPENDENCY = (
        "awaiting_dependency"  # a dependency of that step has to execute first
    )
    CONDITION_NOT_MET = "condition_not_met"  # no incoming route selected this step
    DEPENDENCY_FAILED = "dependency_failed"  # a required predecessor failed
    DEPENDENCY_SKIPPED = "dependency_skipped"  # a required predecessor was skipped
    NO_INPUT_RECEIVED = (
        "no_input_received"  # got skipped cause step did not got any input
    )

    @classmethod
    def get_resolved_outcomes(cls) -> list[StepStatus]:
        return [
            StepStatus.COMPLETED,
            StepStatus.DEPENDENCY_FAILED,
            StepStatus.DEPENDENCY_SKIPPED,
            StepStatus.FAILED,
            StepStatus.CONDITION_NOT_MET,
            StepStatus.NO_INPUT_RECEIVED,
        ]

    @classmethod
    def get_propagation_mapping(cls) -> dict[StepStatus, StepStatus]:
        return {
            StepStatus.FAILED: StepStatus.DEPENDENCY_FAILED,
            StepStatus.CONDITION_NOT_MET: StepStatus.DEPENDENCY_SKIPPED,
            StepStatus.DEPENDENCY_FAILED: StepStatus.DEPENDENCY_FAILED,
            StepStatus.DEPENDENCY_SKIPPED: StepStatus.DEPENDENCY_SKIPPED,
            StepStatus.NO_INPUT_RECEIVED: StepStatus.NO_INPUT_RECEIVED,
        }

    @classmethod
    def get_non_processing_descendant_outcomes(cls) -> list[StepStatus]:
        return [
            StepStatus.FAILED,
            StepStatus.CONDITION_NOT_MET,
            StepStatus.DEPENDENCY_FAILED,
            StepStatus.DEPENDENCY_SKIPPED,
            StepStatus.NO_INPUT_RECEIVED,
        ]


class StepExecution(BaseModel):
    step_id: str
    input_data: Any
    input_type: InputType
    output_data: Any
    output_type: type
    started_at: datetime | None
    completed_at: datetime
    status: StepStatus = StepStatus.PENDING
    error: str | None = None
    result: Any | None = None


class BaseStep(ABC):
    def __init__(
        self,
        step_id: str,
        input_type: InputType,
        output_type: type[BaseModel],
        metadata: StepMetadata,
    ) -> None:
        self.step_id = step_id
        self.input_type = input_type
        self.output_type = output_type
        self.metadata = metadata

        self._status = StepStatus.PENDING
        self._start_time: datetime
        self._error: str | None = None

    def __str__(self) -> str:
        return (
            f"{type(self).__name__} '{self.step_id}' with status '{self._status.value}'"
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__} '{self.step_id}' with status '{self._status.value}'"
        )

    def set_status(self, status: StepStatus, error_message: str | None = None) -> None:
        """
        Method that sets the status
        If the target status is FAILED, then error_message becomes relevant and will be set to _error
        """
        self._status = status
        if error_message:
            self._error = error_message

    def get_status(self) -> StepStatus:
        return self._status

    def get_error(self) -> str | None:
        return self._error

    @abstractmethod
    async def execute(self, input_data: Any, context: WorkflowContext) -> Any:
        pass

    async def _validate_input(
        self, input_data: Any, expected_keys: set[str] | None = None
    ) -> None:
        """Validate input against this step's declared ``input_type``."""
        validate_step_input(
            step_id=self.step_id,
            input_data=input_data,
            input_type=self.input_type,
            expected_keys=expected_keys,
        )

    async def run(
        self,
        input_data: Any,
        context: WorkflowContext,
        expected_keys: set[str] | None = None,
    ) -> BaseModel:
        self._status = StepStatus.RUNNING
        self._start_time = datetime.now()

        retry_count = 0

        await self._validate_input(input_data=input_data, expected_keys=expected_keys)

        while retry_count <= self.metadata.max_retries:
            try:
                # validated_input = self.input_type(**input_data)
                step_result = await self.execute(input_data=input_data, context=context)
            except Exception as e:
                self._error = str(e)
            else:
                self._status = StepStatus.COMPLETED
                return step_result
            finally:
                retry_count += 1
        self._status = StepStatus.FAILED
        logger.info(
            f"Step {self.step_id} failed after {retry_count} retries. Error: {self._error}"
        )
        raise StepExecutionError(
            f"Step {self.step_id} failed after {retry_count} retries. Error: {self._error}"
        )


class FunctionStep(BaseStep):
    def __init__(
        self,
        step_id: str,
        input_type: InputType,
        output_type: Any,
        metadata: StepMetadata,
        func: Callable,
    ) -> None:
        super().__init__(step_id, input_type, output_type, metadata)
        self.func = func

    async def execute(
        self, input_data: Any, context: WorkflowContext
    ) -> BaseModel | Any:
        try:
            if inspect.iscoroutinefunction(self.func):
                result = await self.func(input_data, context)
            else:
                result = self.func(input_data, context)
        except Exception as e:
            self._error = str(e)
            logger.error(
                f"Error executing function step with id {self.step_id}: {type(e).__name__}: {e}"
            )
            raise  # let BaseStep.run mark the step FAILED instead of recording None as a result
        else:
            if isinstance(result, dict):
                return self.output_type(**result)
            elif hasattr(result, "dict"):
                return result
            else:
                return result


class AgentStep(BaseStep):
    def __init__(
        self,
        step_id: str,
        input_type: InputType,
        output_type: type[BaseModel],
        metadata: StepMetadata,
        agent: BaseAgent,
        task: str,
        additional_context_fields: list[str],
    ) -> None:
        """
        Parameters:
            - additional_context_fields: the fields of the workflow's shared context that the agent receives
            - output_type: ether `AssistantMessage` (when the agent replies with a text response) or a BaseModel. If it is a BaseModel it will take the message content and try converting it into the BaseModel
        """
        super().__init__(step_id, input_type, output_type, metadata)
        self.agent: BaseAgent = agent
        self.task: str = task
        self.additional_context_fields: list[str] = additional_context_fields

    def _get_additional_context(self, context: WorkflowContext) -> str:
        additional_context: dict[str, Any] = {}
        for field in self.additional_context_fields:
            result = context.get(field)
            if result is None:
                logger.warning(
                    f"WorklfowContext field '{field}' for agent step {self.step_id} is not in the actual WorkflowContext"
                )
            additional_context[field] = result

        return str(additional_context)

    def _get_task_string(self, input_data: Any, context: WorkflowContext) -> str:
        task_string = f"""
        Task: 
        {self.task}

Input Data:
{input_data!s}

Additional Shared Workflow Context:
{self._get_additional_context(context)}
"""
        if self.output_type != AssistantMessage:
            task_string += f"""
Required Output Format:
{json.dumps(self.output_type.model_json_schema(), indent=2)}

Important:
- no surrounding markdown fences
- no surrounding commentary
- literally only follow that schema while putting in the values
"""
        return task_string

    async def execute(self, input_data: Any, context: WorkflowContext) -> Any:
        try:
            result = await self.agent.run(
                task=self._get_task_string(input_data=input_data, context=context)
            )

        except Exception as e:
            self._error = str(e)
            logger.error(
                f"Error executing agent step with id {self.step_id}: {type(e).__name__}: {e}"
            )
            raise  # let BaseStep.run mark the step FAILED instead of recording None as a result
        else:
            if not result:
                raise StepExecutionError(
                    f"Result of agent step {self.step_id} is empty: {result}"
                )
            if not result.messages:
                raise StepExecutionError(
                    f"Result Messages of agent step {self.step_id} is empty: {result.messages}"
                )
            last_message = result.messages[-1]
            logger.debug(f"Agent step {self.step_id} agent messages: {result.messages}")
            if self.output_type == AssistantMessage:
                if isinstance(last_message, AssistantMessage):
                    return result.messages[-1]
                else:
                    logger.warning(
                        f"Declared output type for step {self.step_id} is {self.output_type}, \
                                   but the last message from the agent conversation history is not an AssistantMessage."
                    )

            if isinstance(last_message, AssistantMessage):
                if last_message:
                    return self.output_type.model_validate(
                        json.loads(last_message.content)
                    )
                else:
                    raise StepExecutionError(
                        f"The last Agent Message of step {self.step_id} seems to be empty and not of a BaseModel: {last_message}, output type: {self.output_type}"
                    )
            raise StepExecutionError(
                f"The expected return type '{self.output_type.__name__}' but got a result of type '{type(last_message).__name__}'"
            )
