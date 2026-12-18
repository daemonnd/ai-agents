from abc import ABC, abstractmethod
from collections.abc import Callable
from itertools import chain
from typing import Literal

from pydantic import BaseModel, Field

from my_from_scratch_agent.messages import AssistantMessage, Message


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

class BaseTermination(ABC):
    def __init__(self) -> None:
        self._met: bool = False
        self._reason: str = ""

    def __or__(self: BaseTermination, other: BaseTermination) -> CompositeTermination:
        return CompositeTermination([self, other], mode="any")

    def __and__(self: BaseTermination, other: BaseTermination) -> CompositeTermination:
        return CompositeTermination([self, other], mode="all")
    
    @abstractmethod
    def check(self, last_messages: dict[str, list[Message]]) -> None | StopMessage:
        pass
    def is_met(self) -> bool:
        return self._met
    def reset(self) -> None:
        self._met = False
        self._reason = ""

class CompositeTermination(BaseTermination):
    """
    CompositeTermination for combining multiple Terminations with ether & or |
    Calling check() using the and mode will only return a StopMessage if both Conditions are met at the same time.
    """
    def __init__(self, terminations: list[BaseTermination], mode: Literal["any", "all"]) -> None:
        super().__init__()
        self.terminations = terminations
        self.mode = mode
        if not self.terminations:
            raise ValueError(f"Parameter 'terminations' is {self.terminations}, but it should be a non-empty list of BaseTermination objects")
        if self.mode not in ["any", "all"]:
            raise ValueError(f"Parameter 'mode' is {self.mode}, but it should ether be 'any' or 'all'")
    def check(self, last_messages: list[Message]) -> StopMessage | None:
        stop_messages: list[StopMessage] = []
        for termination in self.terminations:
            check_result = termination.check(last_messages) 
            if check_result:
                stop_messages.append(check_result)
        if self.mode == "any":
            if stop_messages:
                final_stop_message = stop_messages[0]
                for message in stop_messages[1:]:
                    final_stop_message += message
                self._met = True
                self._reason = final_stop_message.reason
                return final_stop_message
            return
        elif self.mode == "all" and len(stop_messages) == len(self.terminations):
            final_stop_message = stop_messages[0]
            for message in stop_messages[1:]:
                final_stop_message += message
            self._met = True
            self._reason = final_stop_message.reason
            return final_stop_message
    def reset(self) -> None:
        super().reset()
        for termination in self.terminations:
            termination.reset()
            
class FunctionTermination(BaseTermination):
    def __init__(
        self, 
        func: Callable[[dict[str, list[Message]]], bool]
    ) -> None:
        """
        Parameters:
            func: Callable has to be a normal function that takes a `dict[str, list[Message]]` as input, it represents the latest messages in the list from the agents and the str key if for the name of the agents (even though it is usually one)
        """
        super().__init__()
        self.func = func

    def check(self, last_messages: dict[str, list[Message]]) -> None | StopMessage:
        """
        Runs the provided function that has to be a normal function.
        """
        if self.func(last_messages):
            return StopMessage(
                reason=f"Function '{self.func.__name__}' returned True",
                source="FunctionTermination"
            )


    
class MaxMessageTermination(BaseTermination):
    def __init__(self, max_messages: int) -> None:
        super().__init__()
        self.count: int = 0
        self.max_messages: int = max_messages

    def check(self, last_messages: dict[str, list[Message]]) -> StopMessage | None:
        self.count += sum(len(msgs) for msgs in last_messages.values())
        if self.count >= self.max_messages:
            self._met = True
            self._reason = f"Reached the maximum of {self.max_messages} messages"
            return StopMessage(
                reason=self._reason,
                source=self.__class__.__name__,
            )
    def reset(self) -> None:
        super().reset()
        self.count = 0
        
    
class TextMentionTermination(BaseTermination):
    def __init__(self, termination_text: str) -> None:
        super().__init__()
        self.termination_text = termination_text

    def check(self, last_messages: dict[str, list[Message]]):
        for message in chain.from_iterable(last_messages.values()):
            if isinstance(message, AssistantMessage): 
                if message.content and self.termination_text in message.content:
                    self._reason = (f"One of the last messages '{message}' contains '{self.termination_text}' "
                                    f"at position {message.content.find(self.termination_text) + 1}")
                    self._met = True
                    return StopMessage(
                        reason=self._reason,
                        source=self.__class__.__name__,
                    )

#class TimeoutTermination(BaseTermination):
    #def __init__(self, timeout_seconds: float) -> None:
        #super().__init__()
        #self.timeout_seconds = timeout_seconds
        #self.start_time: float = time.perf_counter()
    #def check(self, last_messages: list[Message]) -> None | StopMessage:
        #elapsed_time = time.perf_counter() - self.start_time
        #if elapsed_time >= self.timeout_seconds:
            #return StopMessage(
                #reason=f"Timeout of {self.timeout_seconds} has been reached after {elapsed_time}",
                #source=self.__class__.__name__,
            #)
    #def reset(self) -> None:
        #super().reset()
        #self.start_time = time.perf_counter()
        