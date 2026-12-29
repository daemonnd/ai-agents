import asyncio
import logging
import signal
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from datetime import datetime
from typing import Any

from pydantic import BaseModel
from rich import print

from my_from_scratch_agent.autonomous.types._agent import AgentResponse, AgentUsage
from my_from_scratch_agent.autonomous.types._llm import ChatCompletionResponse
from my_from_scratch_agent.cancellation import CancellationToken, OperationCancelled
from my_from_scratch_agent.chat_completion_client import (
    BaseChatCompletionClient,
    OllamaChatCompletionClient,
)
from my_from_scratch_agent.context import AgentContext
from my_from_scratch_agent.memory import BaseMemory, ListMemory
from my_from_scratch_agent.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolMessage,
)
from my_from_scratch_agent.tools import (
    Tool,
    ToolCall,
    ToolExecutionError,
    get_current_datetime,
    get_weather,
    math_tool,
)

logger = logging.getLogger(__name__)

_SENSITIVE_ARGUMENT_KEY_MARKERS = (
    "password",
    "passwd",
    "pwd",
    "secret",
    "credential",
    "authorization",
    "authentication",
    "apikey",
    "accesskey",
    "privatekey",
    "signingkey",
    "cookie",
    "sessionid",
)
_NON_SECRET_TOKEN_ARGUMENTS = {
    "maxtokens",
    "mintokens",
    "tokencount",
    "tokenbudget",
    "tokenlimit",
    "inputtokens",
    "outputtokens",
}


def _is_sensitive_argument_name(name: object) -> bool:
    normalized_name = "".join(
        character for character in str(name).casefold() if character.isalnum()
    )
    if normalized_name in _NON_SECRET_TOKEN_ARGUMENTS:
        return False
    return "token" in normalized_name or any(
        marker in normalized_name for marker in _SENSITIVE_ARGUMENT_KEY_MARKERS
    )


def _redact_sensitive_arguments(value: Any) -> Any:
    if isinstance(value, dict):
        redacted = {}
        for key, argument in value.items():
            if _is_sensitive_argument_name(key):
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = _redact_sensitive_arguments(argument)
        return redacted
    if isinstance(value, list):
        return [_redact_sensitive_arguments(argument) for argument in value]
    return value


class BaseAgent(ABC):
    def __init__(
        self,
        name: str,
        model: BaseChatCompletionClient,
        available_tools: list[Tool],
        instructions: str,
        description: str,
        cancellation_token: CancellationToken | None = None,
        memory: BaseMemory | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.description = description
        self.instructions = instructions
        self.memory: BaseMemory = memory or ListMemory()
        self.model = model
        self.available_tools = available_tools
        self.cancellation_token = cancellation_token or CancellationToken()

    @abstractmethod
    async def run(
        self, task: str | Message | list[Message], user_task: str
    ) -> AgentResponse:
        pass

    @abstractmethod
    async def run_stream(
        self, task: str | Message | list[Message], user_task: str | None
    ) -> AsyncGenerator[Message, AgentResponse]:
        pass

    async def _execute_tool_call(self, called_tool: ToolCall) -> ToolMessage:
        safe_arguments = _redact_sensitive_arguments(called_tool.arguments)
        for tool in self.available_tools:
            if tool.get_name() == called_tool.name:
                logger.info(
                    "Agent '%s' executing tool '%s' with arguments: %s",
                    self.name,
                    tool.get_name(),
                    safe_arguments,
                )
                try:
                    result = await tool.execute_tool(**called_tool.arguments)
                    logger.info(
                        "Agent '%s' executed tool '%s' successfully. Result: %s",
                        self.name,
                        tool.get_name(),
                        result,
                    )
                    return ToolMessage(
                        tool_name=tool.get_name(),
                        source=self.name,
                        result=str(result),
                        tool_call=called_tool,
                        success=True,
                    )
                except ToolExecutionError as e:
                    logger.error(
                        "Agent '%s' tool '%s' failed with ToolExecutionError: %s",
                        self.name,
                        tool.get_name(),
                        e,
                        exc_info=True,
                    )
                    return ToolMessage(
                        tool_name=tool.get_name(),
                        source=self.name,
                        result=f"ToolExecutionError: {e!s}",
                        success=False,
                        tool_call=called_tool,
                    )
        logger.warning(
            "Agent '%s' attempted to execute unknown tool '%s' with arguments: %s",
            self.name,
            called_tool.name,
            safe_arguments,
        )
        return ToolMessage(
            tool_name=called_tool.name,
            source=self.name,
            result=f"ERROR: No tool named {called_tool.name}",
            success=False,
            tool_call=called_tool,
        )


SYSTEM_PROMPT = "You are a helpful assistant. Use tools when appropriate."


class Agent(BaseAgent):
    def __init__(
        self,
        name: str,
        model: BaseChatCompletionClient,
        available_tools: list[Tool],
        instructions: str,
        description: str,
        cancellation_token: CancellationToken | None = None,
        memory: BaseMemory | None = None,
        max_allowed_empty_responses: int = 5,
    ) -> None:
        super().__init__(
            name,
            model,
            available_tools,
            instructions,
            description,
            cancellation_token,
            memory,
        )
        self.max_allowed_empty_responses = max_allowed_empty_responses
        self.memory_operations: int = 0
        logger.debug(
            "Initialized Agent '%s' (model=%s, tools=%s, max_allowed_empty_responses=%s)",
            self.name,
            getattr(self.model, "model", type(self.model).__name__),
            [tool.get_name() for tool in self.available_tools],
            self.max_allowed_empty_responses,
        )

    async def _prepare_llm_messages(
        self, task_messages: list[Message], user_task: str | None
    ) -> AgentContext:
        """
        Prepare context with long-term memory and the task messages
        Parameters:
            task_messages: `list[Message]` the task messages. They come from the user directly so it it not AgentContext yet
        """
        logger.debug(
            "Agent '%s' preparing LLM context (task_messages=%d, user_task_provided=%s)",
            self.name,
            len(task_messages),
            bool(user_task),
        )
        system_content = self.instructions
        context_for_next_execution: AgentContext = AgentContext(messages=[])
        context_for_next_execution.append_multiple_messages(messages=task_messages)
        if user_task:
            logger.debug(
                "Agent '%s' querying long-term memory for user task.", self.name
            )
            context: list[str] = await self.memory.query(query=user_task)
            if context:
                system_content += f"\n\nRelevant context:\n{'\n'.join(context)}"
                self.memory_operations += 1
                logger.info(
                    "Agent '%s' retrieved %d memory item(s) for task context.",
                    self.name,
                    len(context),
                )
            else:
                logger.debug(
                    "Agent '%s' found no relevant memory items for task context.",
                    self.name,
                )
        prepared_context = AgentContext(
            messages=[
                SystemMessage(content=system_content),
                *context_for_next_execution.messages,
            ]
        )
        logger.debug(
            "Agent '%s' prepared LLM context with %d message(s).",
            self.name,
            len(prepared_context.messages),
        )
        return prepared_context

    async def run(
        self, task: str | Message | list[Message], user_task: str
    ) -> AgentResponse:
        """
        Method that calls `run_stream`, consumes the stream and returns the final AgentResponse
        """
        logger.info("Agent '%s' starting run()", self.name)
        last_agent_response = None
        async for event in self.run_stream(task=task, user_task=user_task):
            last_agent_response = event  # the last one will be the final AgentResponse
        logger.info("Agent '%s' finished run()", self.name)
        return last_agent_response

    async def obtain_response(
        self, context: list[Message], output_format: type[BaseModel] | None
    ) -> ChatCompletionResponse:
        logger.debug(
            "Agent '%s' requesting LLM response (messages=%d, tools=%d, structured_output=%s)",
            self.name,
            len(context),
            len(self.available_tools),
            output_format is not None,
        )
        llm_call = asyncio.create_task(
            self.model.create(
                messages=context,
                tools=self.available_tools,
                cancellation_token=self.cancellation_token,
                output_format=output_format,
            ),
            name="llm-call",
        )
        cancellation_task = asyncio.create_task(
            self.cancellation_token.wait_for_cancellation(),
            name="cancellation-waiter",
        )

        done, _ = await asyncio.wait(
            [llm_call, cancellation_task],
            return_when=asyncio.FIRST_COMPLETED,
        )

        if cancellation_task in done:
            logger.info(
                "Agent '%s' cancellation detected while waiting for LLM response; cancelling LLM call.",
                self.name,
            )
            llm_call.cancel()
            await asyncio.gather(llm_call, return_exceptions=True)
            cancellation_task.result()  # Propagates OperationCancelled
        else:
            cancellation_task.cancel()

        response = llm_call.result()
        logger.debug(
            "Agent '%s' received LLM response (stop_reason=%s, tool_calls=%d, has_content=%s, structured_output=%s)",
            self.name,
            response.stop_reason,
            len(response.tool_calls or []),
            bool(response.response_message),
            response.structured_output is not None,
        )
        return response

    async def run_stream(
        self,
        task: str | Message | list[Message],
        user_task: str | None,
        output_format: type[BaseModel] | None = None,
    ) -> AsyncGenerator[Message | AgentResponse]:
        """
        Runs the agent with with task as context (the `instructions` will be at the very beginning of what the agent receives.)
        the `user_task` refers to the task from the user to the agent, which is used for RAG / long-term memory retrieval
        """
        logger.info(
            "Agent '%s' starting run_stream (user_task_provided=%s, structured_output=%s)",
            self.name,
            bool(user_task),
            output_format is not None,
        )
        self.memory_operations: int = 0
        current_context = await self._prepare_llm_messages(
            Message.to_message_list(task), user_task=user_task
        )
        chat_completions_responses: list[ChatCompletionResponse] = []
        start_time: datetime = datetime.now()
        empty_response_amount = 0
        finish_reason: str = "Unknown"
        tokens_input: int = 0
        tokens_output: int = 0
        llm_calls: int = 0
        tool_calls: int = 0
        try:
            while True:
                # check cancellation at the begin of the loop
                self.cancellation_token.check_cancellation()
                logger.debug(
                    "Agent '%s' starting LLM iteration %d (context_messages=%d)",
                    self.name,
                    llm_calls + 1,
                    len(current_context.messages),
                )
                response: ChatCompletionResponse = await self.obtain_response(  # TODO: Rewrite this to use async for, obtain_response should yield the output tokens
                    context=current_context.messages, output_format=output_format
                )
                llm_calls += 1
                finish_reason = response.stop_reason
                tokens_input += response.usage.tokens_input or 0
                tokens_output += response.usage.tokens_output or 0
                logger.info(
                    "Agent '%s' LLM iteration %d completed (stop_reason=%s, tool_calls=%d, tokens_in=%s, tokens_out=%s)",
                    self.name,
                    llm_calls,
                    finish_reason,
                    len(response.tool_calls or []),
                    response.usage.tokens_input,
                    response.usage.tokens_output,
                )
                self.cancellation_token.check_cancellation()  # check cancellation token after model replied
                if (
                    not response.response_message
                    and not response.tool_calls
                    and not response.structured_output
                ):
                    empty_response_amount += 1
                    logger.warning(
                        "Agent '%s' received empty model response (%d/%d)",
                        self.name,
                        empty_response_amount,
                        self.max_allowed_empty_responses,
                    )
                    logger.debug(
                        "Empty response message: '%s', empty response tool calls: '%s', empty response structured output: '%s'",
                        response.response_message,
                        response.tool_calls,
                        response.structured_output,
                    )
                    if empty_response_amount >= self.max_allowed_empty_responses:
                        logger.error(
                            "Agent '%s' exceeded max allowed empty responses (%d); cancelling run.",
                            self.name,
                            self.max_allowed_empty_responses,
                        )
                        raise OperationCancelled()
                else:
                    empty_response_amount = 0
                model_response = AssistantMessage(
                    content=response.response_message or "[empty response]",
                    tool_calls=response.tool_calls,
                    source=self.name,
                )
                current_context.append_message(model_response)
                chat_completions_responses.append(response)
                yield model_response
                if (
                    (response.structured_output or response.response_message)
                    and not response.tool_calls
                ):  # the model has the final answer, it already got yielded
                    logger.info(
                        "Agent '%s' produced final response (llm_calls=%d, tool_calls=%d).",
                        self.name,
                        llm_calls,
                        tool_calls,
                    )
                    break
                if response.tool_calls:
                    logger.info(
                        "Agent '%s' scheduling %d tool call(s).",
                        self.name,
                        len(response.tool_calls),
                    )
                    tools_to_execute: list[asyncio.Task[ToolMessage]] = [
                        asyncio.create_task(self._execute_tool_call(called_tool))
                        for called_tool in response.tool_calls
                    ]

                    pending_tools = set(tools_to_execute)

                    cancellation_task = asyncio.create_task(
                        self.cancellation_token.wait_for_cancellation(),
                        name="cancellation-waiter",
                    )

                    try:
                        while pending_tools:
                            done, _ = await asyncio.wait(
                                [*pending_tools, cancellation_task],
                                return_when=asyncio.FIRST_COMPLETED,
                            )

                            if cancellation_task in done:
                                logger.info(
                                    "Agent '%s' cancellation detected while waiting for tool results.",
                                    self.name,
                                )
                                cancellation_task.result()  # Raises OperationCancelled

                            # Process whichever tool tasks have finished.
                            completed_tools = done & pending_tools

                            for tool_task in completed_tools:
                                pending_tools.remove(tool_task)

                                tool_call_result = tool_task.result()
                                tool_calls += 1

                                if tool_call_result is None:
                                    logger.warning(
                                        "Agent '%s' tool call task returned None: %s",
                                        self.name,
                                        tool_task,
                                    )
                                else:
                                    logger.info(
                                        "Agent '%s' tool call completed (tool=%s, success=%s).",
                                        self.name,
                                        tool_call_result.tool_name,
                                        tool_call_result.success,
                                    )
                                current_context.append_message(tool_call_result)
                                # no need to append response
                                yield tool_call_result

                    finally:
                        # Cancel any tools still running if cancellation or an error occurs.
                        for tool_task in tools_to_execute:
                            if not tool_task.done():
                                logger.debug(
                                    "Agent '%s' cancelling pending tool task: %s",
                                    self.name,
                                    tool_task.get_name(),
                                )
                                tool_task.cancel()

                        await asyncio.gather(
                            *tools_to_execute,
                            return_exceptions=True,
                        )

                        if not cancellation_task.done():
                            cancellation_task.cancel()

                        await asyncio.gather(
                            cancellation_task,
                            return_exceptions=True,
                        )

        except OperationCancelled:
            logger.info(
                "Agent '%s' run cancelled; resetting cancellation token.", self.name
            )
            self.cancellation_token.reset_cancellation()
            raise

        else:
            agent_response = AgentResponse(
                name=self.name,
                messages=current_context.messages,
                chat_completion_responses=chat_completions_responses,
                usage=AgentUsage(
                    llm_calls=llm_calls,
                    tokens_input=tokens_input,
                    tokens_output=tokens_output,
                    tool_calls=tool_calls,
                    memory_operations=self.memory_operations,
                ),
                start_time=start_time,
                finish_reason=finish_reason,
            )
            logger.info(
                "Agent '%s' run completed (finish_reason=%s, llm_calls=%d, tool_calls=%d, tokens_in=%d, tokens_out=%d, memory_ops=%d)",
                self.name,
                finish_reason,
                agent_response.usage.llm_calls,
                agent_response.usage.tool_calls,
                agent_response.usage.tokens_input,
                agent_response.usage.tokens_output,
                agent_response.usage.memory_operations,
            )
            yield agent_response


async def main():
    model = OllamaChatCompletionClient()
    cancellation_token = CancellationToken()
    loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, cancellation_token.set_cancellation)
    agent = Agent(
        name="agent",
        model=model,
        description="test agent",
        instructions=SYSTEM_PROMPT,
        available_tools=[
            Tool(description="Calculate simple math", to_exec=math_tool),
            Tool(
                description="Get current local date and time",
                to_exec=get_current_datetime,
            ),
            Tool(
                description="Get real-time weather info about any location",
                to_exec=get_weather,
            ),
        ],
        cancellation_token=cancellation_token,
    )
    print(f"Starting agent with model {model.model}")
    while True:
        task: str = input("\nUser: ")
        if task in ["quit", "exit"]:
            print("exiting...")
            break
        if task.startswith("/remember"):
            await agent.memory.add(content=task.removeprefix("/remember"))
            print(f"Writing {task.removeprefix('/remember')} to memory.")
            continue
        async for event in agent.run_stream(task, task):
            print(event)


if __name__ == "__main__":
    asyncio.run(main())
