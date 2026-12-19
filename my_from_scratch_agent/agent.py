import asyncio
import signal
from abc import ABC, abstractmethod
from asyncio import AbstractEventLoop
from collections.abc import AsyncGenerator

from pydantic import BaseModel
from rich import print

from my_from_scratch_agent.cancellation import CancellationToken, OperationCancelled
from my_from_scratch_agent.chat_completion_client import (
    BaseChatCompletionClient,
    ChatCompletionResponse,
    ChatCompletionResponseChunk,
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


class BaseAgent(ABC):
    def __init__(
        self,
        name: str,
        model: BaseChatCompletionClient,
        available_tools: list[Tool],
        instructions: str,
        description: str,
        context: AgentContext | None = None,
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
        self.context: AgentContext = context or AgentContext()
        self.cancellation_token = cancellation_token or CancellationToken()

    @abstractmethod
    async def run(self, task: str | Message | list[Message], user_task: str) -> AgentContext:
        pass

    @abstractmethod
    async def run_stream(self, task: str | Message | list[Message], user_task: str | None) -> AsyncGenerator[Message]:
        pass

    async def _execute_tool_call(self, called_tool: ToolCall) -> ToolMessage:
        for tool in self.available_tools:
            if tool.get_name() == called_tool.name:
                print(f"Trying to execute tool {tool.get_name()}...")
                try:
                    result = await tool.execute_tool(**called_tool.arguments)
                    print(
                        f"[yellow]\nExecuted tool '{tool.get_name()}' successfully. "
                        f"Result: {result}. "
                        f"arguments: {called_tool.arguments}[/yellow]"
                    )
                    return ToolMessage(
                        tool_name=tool.get_name(),
                        source=self.name,
                        result=str(result),
                        tool_call=called_tool,
                        success=True,
                        tool_call_id=called_tool.id,
                    )
                except ToolExecutionError as e:
                    print(f"[red][bold]\nToolExecutionError: {e!s}[/red][/bold]")
                    return ToolMessage(
                        tool_name=tool.get_name(),
                        source=self.name,
                        result=f"ToolExecutionError: {e!s}",
                        tool_call_id=called_tool.id,
                        success=False,
                    )
        raise ValueError(f"Unknown tool: {called_tool.name}")


SYSTEM_PROMPT = "You are a helpful assistant. Use tools when appropriate."


class BasicAgent(BaseAgent):
    def __init__(
        self, 
        name: str, 
        model: BaseChatCompletionClient, 
        available_tools: list[Tool], 
        instructions: str, 
        description: str, 
        context: AgentContext | None = None, 
        cancellation_token: CancellationToken | None = None, 
        memory: BaseMemory | None = None
    ) -> None:
        super().__init__(
            name, 
            model, 
            available_tools, 
            instructions, 
            description, 
            context, 
            cancellation_token, 
            memory
        )


    async def _prepare_llm_messages(self, task_messages: list[Message], user_task: str | None) -> AgentContext:
        """
        Prepare context with long-term memory and the task messages
        Parameters:
            task_messages: `list[Message]` the task messages. They come from the user directly so it it not AgentContext yet
        """
        system_content = self.instructions
        context_for_next_execution: AgentContext = AgentContext(messages=[])
        context_for_next_execution.append_multiple_messages(messages=task_messages)
        if user_task:
            context: list[str] = await self.memory.query(
                query=user_task
            )
            #print("tried executing long term memory retrieval")
            if context:
                system_content += f"\n\nRelevant context:\n{'\n'.join(context)}"
        return AgentContext(
            messages=[
                SystemMessage(content=system_content),
                *context_for_next_execution.messages
            ]
        )

    async def run(self, task: str | Message | list[Message], user_task: str) -> AgentContext:
        current_context = await self._prepare_llm_messages(Message.to_message_list(task), user_task=user_task)

        print(f"[red]Task: {task}[/red]")

        try:
            while True:
                self.cancellation_token.check_cancellation()

                response: ChatCompletionResponse = await self.model.create(
                    current_context.messages,
                    tools=self.available_tools,
                    cancellation_token=self.cancellation_token,
                    output_format=None
                )

                self.cancellation_token.check_cancellation()

                if not response.response_message and not response.tool_calls:
                    continue

                assistant_message = AssistantMessage(
                    content=response.response_message,
                    tool_calls=response.tool_calls,
                    source=self.name
                )
                current_context.append_message(assistant_message)

                print("\n[green]Model response:[/green]")
                print(response)

                if response.tool_calls:
                    tools_to_execute = [
                        asyncio.create_task(
                            self._execute_tool_call(called_tool)
                        )
                        for called_tool in response.tool_calls
                    ]

                    tools_future = asyncio.gather(*tools_to_execute)
                    cancellation_task = asyncio.create_task(
                        self.cancellation_token.wait_for_cancellation(),
                        name="cancellation-waiter",
                    )

                    try:
                        done, pending = await asyncio.wait(
                            [tools_future, cancellation_task],
                            return_when=asyncio.FIRST_COMPLETED,
                        )

                        if cancellation_task in done:
                            for tool_task in tools_to_execute:
                                if not tool_task.done():
                                    tool_task.cancel()

                            await asyncio.gather(
                                *tools_to_execute,
                                return_exceptions=True,
                            )

                            cancellation_task.result()

                        tool_call_results = tools_future.result()
                        current_context.append_multiple_messages(
                            tool_call_results
                        )

                    finally:
                        if not cancellation_task.done():
                            cancellation_task.cancel()

                        await asyncio.gather(
                            cancellation_task,
                            return_exceptions=True,
                        )

                else:
                    self.context.append_multiple_messages(
                        current_context.messages[len(self.context.messages):]
                    )
                    return self.context

        except OperationCancelled:
            raise


    async def consume_stream(self, context: list[Message]) -> ChatCompletionResponse:
        response_chunks: list[ChatCompletionResponseChunk] = []
        response_stream: AsyncGenerator[ChatCompletionResponseChunk] = (
            self.model.create_stream(
                messages=context,
                tools=self.available_tools,
                cancellation_token=self.cancellation_token,
            )
        )
        async for chunk in response_stream:
            response_chunks.append(chunk)
            if chunk.response_chunk is not None:
                #print(chunk.response_chunk, end="")
                pass
            if chunk.tool_call is not None:
                print(
                    f"\n TOOL CALL: {chunk.tool_call.name} with arguemnts: {chunk.tool_call.arguments} \n"
                )

        response: ChatCompletionResponse = await self.model.build_response_message(
            response_chunks=response_chunks,
        )
        return response

    async def obtain_response(self, context: list[Message]) -> ChatCompletionResponse:
        streaming_task = asyncio.create_task(
            self.consume_stream(context=context), name="stream-consumer"
        )
        cancellation_task = asyncio.create_task(
            self.cancellation_token.wait_for_cancellation(),
            name="cancellation-waiter",
        )

        done, pending = await asyncio.wait(
            [streaming_task, cancellation_task],
            return_when=asyncio.FIRST_COMPLETED,
        )

        if cancellation_task in done:
            streaming_task.cancel()
            await asyncio.gather(streaming_task, return_exceptions=True)
            cancellation_task.result()  # Propagates OperationCancelled

        return streaming_task.result()

    async def run_stream(self, task: str | Message | list[Message], user_task: Message) -> AsyncGenerator[Message]:
        """
        Runs the agent with with task as context (the `instructions` will be at the very beginning of what the agent receives.)
        the `user_task` refers to the task from the user to the agent, which is used for RAG / long-term memory retrieval
        """
        current_context = await self._prepare_llm_messages(Message.to_message_list(task), user_task=user_task)
        formatted_messages = [
            m.model_copy(update={"content": m.content[:100]})
            if getattr(m, "content", None)
            else m
            for m in current_context.messages
        ]
        #print(f"Current context: {formatted_messages}")

        formatted_messages = [
            m.model_copy(update={"content": m.content[:100]})
            if getattr(m, "content", None)
            else m
            for m in self.context.messages
        ]
        empty_response_amount = 0
        try:
            while True:
                self.cancellation_token.check_cancellation()
                response: ChatCompletionResponse = await self.obtain_response(
                    context=current_context.messages
                )
                self.cancellation_token.check_cancellation()  # check cancellation token after model replied
                if not response.response_message and not response.tool_calls:
                    empty_response_amount += 1
                    if empty_response_amount > 5:
                        print(
                            "The model returned an empty response during 5 iterations, cancelling"
                        )
                        raise OperationCancelled()
                model_response = AssistantMessage(
                    content=response.response_message, tool_calls=response.tool_calls, source=self.name
                )
                current_context.append_message(model_response)
                self.context.append_message(
                    model_response
                )  # update message_history when the message is there cause we don't know which message will be the last
                yield model_response
                if (
                    response.response_message and not response.tool_calls
                ):  # the model has the final answer, it already got yielded
                    break
                if response.tool_calls:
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
                                cancellation_task.result()  # Raises OperationCancelled

                            # Process whichever tool tasks have finished.
                            completed_tools = done & pending_tools

                            for tool_task in completed_tools:
                                pending_tools.remove(tool_task)

                                tool_call_result = tool_task.result()

                                current_context.append_message(tool_call_result)
                                if tool_call_result is not None:
                                    self.context.append_message(
                                        tool_call_result
                                    )  # append the tool call result immediately to this agents context cause we don't know when it will be the last turn

                                yield tool_call_result

                    finally:
                        # Cancel any tools still running if cancellation or an error occurs.
                        for tool_task in tools_to_execute:
                            if not tool_task.done():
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
            self.cancellation_token.reset_cancellation()


async def main():
    model = OllamaChatCompletionClient()
    context = AgentContext()
    cancellation_token = CancellationToken()
    loop: AbstractEventLoop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, cancellation_token.set_cancellation)
    agent = BasicAgent(
        name="agent",
        model=model,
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
        context=context,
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
        print(await agent.run(task))


if __name__ == "__main__":
    asyncio.run(main())
