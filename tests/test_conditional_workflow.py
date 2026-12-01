"""Regression tests for conditional workflow routing.

Run with:
    pytest -q tests/test_conditional_workflow.py

These tests cover output-based conditions, state-based conditions,
unconditional edges, mutually exclusive branches, convergence, and the
no-route case. They intentionally do not test concurrent fan-out execution.
"""

import asyncio
import json

import pytest
from pydantic import BaseModel

from my_from_scratch_agent.context import AgentContext
from my_from_scratch_agent.messages import AssistantMessage, UserMessage
from my_from_scratch_agent.workflow.context import WorkflowContext
from my_from_scratch_agent.workflow.edge import Edge, EdgeCondition
from my_from_scratch_agent.workflow.exceptions import StepExecutionError
from my_from_scratch_agent.workflow.steps import (
    AgentStep,
from my_from_scratch_agent.workflow.context import WorkflowContext
from my_from_scratch_agent.workflow.edge import Edge, EdgeCondition
from my_from_scratch_agent.workflow.steps import (
    FunctionStep,
    StepMetadata,
    StepStatus,
)
from my_from_scratch_agent.workflow.workflow import Workflow, WorkflowMetadata
from my_from_scratch_agent.workflow.workflow_runner import WorkflowRunner


class Number(BaseModel):
    value: int

class FakeAgent:
    async def run(self, task: str) -> AgentContext:
        raise NotImplementedError


def make_agent_step(agent, output_type=Number) -> AgentStep:
    return AgentStep(
        step_id="agent_step",
        input_type=Number,
        output_type=output_type,
        metadata=StepMetadata(name="agent_step"),
        agent=agent,
        task="Process the input.",
        additional_context_fields=[],
    )


def make_context() -> WorkflowContext:
    return WorkflowContext()
async def add_ten(x: Number, _) -> Number:
    return Number(value=x.value + 10)


async def subtract_five(x: dict[str, Number], _) -> Number:
    return Number(value=x["add_ten"].value - 5)


async def double(x: dict[str, Number], _) -> Number:
    return Number(value=x["add_ten"].value * 2)


async def square(x: dict[str, Number], _) -> Number:
    return Number(value=x["subtract_five"].value**2)


async def quadruple(x: dict[str, Number], _) -> Number:
    # This function raises the value to the fourth power.
    current_value: int = 0
    for key in x:
        current_value += x[key].value 
    return Number(value=current_value*4)


def make_step(step_id: str, input_type, func) -> FunctionStep:
    return FunctionStep(
        step_id=step_id,
        input_type=input_type,
        output_type=Number,
        metadata=StepMetadata(name=step_id),
        func=func,
    )


def make_conditional_workflow(calls=None, *, high_operator=">="):
    calls = calls if calls is not None else []

    async def tracked_add_ten(x: Number, context) -> Number:
        calls.append(("add_ten", x.value))
        return await add_ten(x, context)

    async def tracked_subtract_five(x: dict[str, Number], context) -> Number:
        calls.append(("subtract_five", x["add_ten"].value))
        return await subtract_five(x, context)

    async def tracked_double(x: dict[str, Number], context) -> Number:
        calls.append(("double", x["add_ten"].value))
        return await double(x, context)

    async def tracked_square(x: dict[str, Number], context) -> Number:
        calls.append(("square", x["subtract_five"].value))
        return await square(x, context)

    async def tracked_quadruple(x: dict[str, Number], context) -> Number:
        value = x["square"].value if "square" in x else x["double"].value
        calls.append(("quadruple", value))
        return await quadruple(x, context)

    add = make_step("add_ten", Number, tracked_add_ten)
    subtract = make_step("subtract_five", {"add_ten": Number}, tracked_subtract_five)
    double_step = make_step("double", {"add_ten": Number}, tracked_double)
    square_step = make_step("square", {"subtract_five": Number}, tracked_square)
    quadruple_step = make_step(
        "quadruple", {"double": Number, "square": Number}, tracked_quadruple
    )

    workflow = Workflow(metadata=WorkflowMetadata(name="conditional regression"))
    workflow.add_first_step(add)
    workflow.add_step(subtract)
    workflow.add_step(double_step)
    workflow.add_step(square_step)
    workflow.add_step(quadruple_step)

    workflow.add_edge(
        Edge(
            from_step="add_ten",
            to_step="double",
            condition=EdgeCondition(
                type="output_based",
                field="value",
                operator=high_operator,
                value=20,
            ),
        )
    )
    workflow.add_edge(
        Edge(
            from_step="add_ten",
            to_step="subtract_five",
            condition=EdgeCondition(
                type="output_based",
                field="value",
                operator="<",
                value=20,
            ),
        )
    )

    # These are deliberately unconditional edges.
    workflow.add_edge(Edge(from_step="double", to_step="quadruple"))
    workflow.add_edge(Edge(from_step="subtract_five", to_step="square"))
    workflow.add_edge(Edge(from_step="square", to_step="quadruple"))

    return workflow, {
        "add_ten": add,
        "subtract_five": subtract,
        "double": double_step,
        "square": square_step,
        "quadruple": quadruple_step,
    }

def test_agent_step_returns_validated_pydantic_model(monkeypatch):
    agent = FakeAgent()

    async def fake_run(*, task):
        return AgentContext(
            messages=[
                UserMessage(content=task),
                AssistantMessage(content='{"value": 100}', tool_calls=[]),
            ]
        )

    monkeypatch.setattr(agent, "run", fake_run)

    step = make_agent_step(agent)

    result = asyncio.run(
        step.execute(
            input_data=Number(value=10),
            context=make_context(),
        )
    )

    assert isinstance(result, Number)
    assert result.value == 100

def test_agent_step_returns_assistant_message(monkeypatch):
    agent = FakeAgent()

    expected_message = AssistantMessage(
        content="The result is 100.",
        tool_calls=[],
    )

    async def fake_run(*, task):
        return AgentContext(
            messages=[
                UserMessage(content=task),
                expected_message,
            ]
        )

    monkeypatch.setattr(agent, "run", fake_run)

    step = make_agent_step(agent, output_type=AssistantMessage)

    result = asyncio.run(
        step.execute(
            input_data=Number(value=10),
            context=make_context(),
        )
    )

    assert isinstance(result, AssistantMessage)
    assert result.content == expected_message.content


def test_agent_step_fails_on_invalid_json(monkeypatch):
    agent = FakeAgent()

    async def fake_run(*, task):
        return AgentContext(
            messages=[
                UserMessage(content=task),
                AssistantMessage(content="This is not JSON", tool_calls=[]),
            ]
        )

    monkeypatch.setattr(agent, "run", fake_run)

    step = make_agent_step(agent)

    with pytest.raises(json.JSONDecodeError):
        asyncio.run(
            step.execute(
                input_data=Number(value=10),
                context=make_context(),
            )
        )

def test_agent_step_fails_on_empty_agent_context(monkeypatch):
    agent = FakeAgent()

    async def fake_run(*, task):
        return AgentContext(messages=[])

    monkeypatch.setattr(agent, "run", fake_run)

    step = make_agent_step(agent)

    with pytest.raises(StepExecutionError):
        asyncio.run(
            step.execute(
                input_data=Number(value=10),
                context=make_context(),
            )
        )


def test_agent_step_propagates_agent_exception(monkeypatch):
    agent = FakeAgent()

    async def fake_run(*, task):
        raise RuntimeError("Model execution failed")

    monkeypatch.setattr(agent, "run", fake_run)

    step = make_agent_step(agent)

    with pytest.raises(RuntimeError, match="Model execution failed"):
        asyncio.run(
            step.execute(
                input_data=Number(value=10),
                context=make_context(),
            )
        )

    assert step._error == "Model execution failed"

def test_agent_step_fails_when_final_message_is_not_assistant(monkeypatch):
    agent = FakeAgent()

    async def fake_run(*, task):
        return AgentContext(
            messages=[
                UserMessage(content=task),
            ]
        )

    monkeypatch.setattr(agent, "run", fake_run)

    step = make_agent_step(agent)

    with pytest.raises(StepExecutionError):
        asyncio.run(
            step.execute(
                input_data=Number(value=10),
                context=make_context(),
            )
        )
def test_inactive_branch_propagates_status_to_all_descendants():
    calls = []

    workflow, steps = make_conditional_workflow(
        calls,
        high_operator=">",
    )

    # Add a second descendant after quadruple.
    async def not_reachable(x: dict[str, Number], context) -> Number:
        calls.append(("not_reachable", 0))
        return Number(value=0)

    after_quadruple = make_step(
        "after_quadruple",
        {"quadruple": Number},
        not_reachable,
    )
    opt1 = make_step(
        "opt1",
        {"after_quadruple": Number},
        not_reachable,
    )
    opt2 = make_step(
        "opt2",
        {"after_quadruple": Number},
        not_reachable,
    )

    workflow.add_step(after_quadruple)
    workflow.add_step(opt1)
    workflow.add_step(opt2)

    workflow.add_edge(
        Edge(
            from_step="quadruple",
            to_step="after_quadruple",
            condition=EdgeCondition(
                type="state_based",
                field="none",
                operator="==",
                value=True,
            ),
        )
    )
    workflow.add_edge(
        Edge(from_step="after_quadruple", to_step="opt1")
    )
    workflow.add_edge(
        Edge(from_step="after_quadruple", to_step="opt2")
    )

    runner = WorkflowRunner(workflow)

    result = asyncio.run(
        runner.run(first_input_data=Number(value=10))
    )

    assert result == {}

    assert steps["double"].get_status() == StepStatus.CONDITION_NOT_MET
    assert steps["subtract_five"].get_status() == StepStatus.CONDITION_NOT_MET
    assert steps["square"].get_status() == StepStatus.DEPENDENCY_SKIPPED
    assert steps["quadruple"].get_status() == StepStatus.DEPENDENCY_SKIPPED

    assert after_quadruple.get_status() == StepStatus.DEPENDENCY_SKIPPED
    assert opt1.get_status() == StepStatus.DEPENDENCY_SKIPPED
    assert opt2.get_status() == StepStatus.DEPENDENCY_SKIPPED

    assert not any(
        step.get_status() == StepStatus.PENDING
        for step in workflow.steps.values()
    )

    assert not any(
        call[0] == "not_reachable"
        for call in calls
    )
def test_parallel_branches_execute_concurrently():
    async def scenario():
        barrier = asyncio.Barrier(2)

        async def synchronized_double(x: dict[str, Number], context) -> Number:
            result = await double(x, context)
            await barrier.wait()
            return result

        async def synchronized_triple(x: dict[str, Number], context) -> Number:
            result = Number(value=x["add_ten"].value * 3)
            await barrier.wait()
            return result

        add = make_step("add_ten", Number, add_ten)
        double_step = make_step(
            "double", {"add_ten": Number}, synchronized_double
        )
        triple_step = make_step(
            "triple", {"add_ten": Number}, synchronized_triple
        )
        quadruple_step = make_step(
            "quadruple",
            {"double": Number, "triple": Number},
            quadruple,
        )

        workflow = Workflow(
            metadata=WorkflowMetadata(name="parallel execution test")
        )
        workflow.add_first_step(add)
        workflow.add_step(double_step)
        workflow.add_step(triple_step)
        workflow.add_step(quadruple_step)

        workflow.add_edge(Edge(from_step="add_ten", to_step="double"))
        workflow.add_edge(Edge(from_step="add_ten", to_step="triple"))
        workflow.add_edge(Edge(from_step="double", to_step="quadruple"))
        workflow.add_edge(Edge(from_step="triple", to_step="quadruple"))

        runner = WorkflowRunner(workflow)

        result = await asyncio.wait_for(
            runner.run(first_input_data=Number(value=10)),
            timeout=5,
        )

        assert result == {"quadruple": Number(value=400)}

        assert double_step.get_status() == StepStatus.COMPLETED
        assert triple_step.get_status() == StepStatus.COMPLETED
        assert quadruple_step.get_status() == StepStatus.COMPLETED

    asyncio.run(scenario())


def test_fan_in_waits_for_running_dependency_despite_skipped_branch():
    async def scenario():
        triple_checked = asyncio.Event()
        release_triple = asyncio.Event()

        steps = {}

        async def slow_triple(x: dict[str, Number], context) -> Number:
            # Wait until double has actually completed.
            while steps["double"].get_status() != StepStatus.COMPLETED:
                await asyncio.sleep(0)

            # At this point triple is running, but quadruple must
            # still be pending because triple is unresolved.
            assert steps["triple"].get_status() == StepStatus.RUNNING
            assert steps["square"].get_status() == StepStatus.DEPENDENCY_SKIPPED
            assert steps["quadruple"].get_status() == StepStatus.PENDING

            triple_checked.set()

            await release_triple.wait()

            return Number(value=x["add_ten"].value * 3)

        add = make_step("add_ten", Number, add_ten)
        subtract = make_step(
            "subtract_five", {"add_ten": Number}, subtract_five
        )
        double_step = make_step(
            "double", {"add_ten": Number}, double
        )
        square_step = make_step(
            "square", {"subtract_five": Number}, square
        )
        triple_step = make_step(
            "triple", {"add_ten": Number}, slow_triple
        )
        quadruple_step = make_step(
            "quadruple",
            {
                "double": Number,
                "square": Number,
                "triple": Number,
            },
            quadruple,
        )

        steps.update({
            "add_ten": add,
            "subtract_five": subtract,
            "double": double_step,
            "square": square_step,
            "triple": triple_step,
            "quadruple": quadruple_step,
        })

        workflow = Workflow(
            metadata=WorkflowMetadata(name="fan-in pending test")
        )
        workflow.add_first_step(add)
        workflow.add_step(subtract)
        workflow.add_step(double_step)
        workflow.add_step(square_step)
        workflow.add_step(triple_step)
        workflow.add_step(quadruple_step)

        workflow.add_edge(
            Edge(
                from_step="add_ten",
                to_step="subtract_five",
                condition=EdgeCondition(
                    type="output_based",
                    field="value",
                    operator=">",
                    value=20,
                ),
            )
        )
        workflow.add_edge(Edge(from_step="add_ten", to_step="double"))
        workflow.add_edge(Edge(from_step="add_ten", to_step="triple"))
        workflow.add_edge(Edge(from_step="subtract_five", to_step="square"))
        workflow.add_edge(Edge(from_step="double", to_step="quadruple"))
        workflow.add_edge(Edge(from_step="square", to_step="quadruple"))
        workflow.add_edge(Edge(from_step="triple", to_step="quadruple"))

        runner = WorkflowRunner(workflow)

        run_task = asyncio.create_task(
            runner.run(first_input_data=Number(value=10))
        )

        try:
            await asyncio.wait_for(triple_checked.wait(), timeout=5)

            # Verify the intermediate state from the test itself.
            assert double_step.get_status() == StepStatus.COMPLETED
            assert triple_step.get_status() == StepStatus.RUNNING
            assert square_step.get_status() == StepStatus.DEPENDENCY_SKIPPED
            assert quadruple_step.get_status() == StepStatus.PENDING

        finally:
            # Always release triple, even if an assertion fails.
            release_triple.set()

        result = await asyncio.wait_for(run_task, timeout=5)

        assert result == {"quadruple": Number(value=400)}

        assert subtract.get_status() == StepStatus.CONDITION_NOT_MET
        assert square_step.get_status() == StepStatus.DEPENDENCY_SKIPPED
        assert double_step.get_status() == StepStatus.COMPLETED
        assert triple_step.get_status() == StepStatus.COMPLETED
        assert quadruple_step.get_status() == StepStatus.COMPLETED

    asyncio.run(scenario())



def test_parallel_workflow_executes_all_branches_and_converges():
    # this one assumes quadruple is correct
    calls = []
    workflow, steps = make_conditional_workflow(calls)

    # Replace the conditional edges with unconditional edges.
    workflow.edges.clear()

    workflow.add_edge(Edge(from_step="add_ten", to_step="subtract_five"))
    workflow.add_edge(Edge(from_step="add_ten", to_step="double"))

    workflow.add_edge(Edge(from_step="subtract_five", to_step="square"))

    workflow.add_edge(Edge(from_step="square", to_step="quadruple"))
    workflow.add_edge(Edge(from_step="double", to_step="quadruple"))

    runner = WorkflowRunner(workflow)
    result = asyncio.run(
        runner.run(first_input_data=Number(value=20))
    )

    assert result == {"quadruple": Number(value=2740)}

    assert sorted(step for step, _ in calls) == sorted([
        "add_ten",
        "subtract_five",
        "double",
        "square",
        "quadruple",
    ])

    assert len(calls) == 5

def test_low_value_takes_lower_branch_and_converges():
    calls = []
    workflow, steps = make_conditional_workflow(calls)

    runner = WorkflowRunner(workflow)
    result = asyncio.run(runner.run(first_input_data=Number(value=5)))

    # 5 -> 15 -> 10 -> 100 -> 100*4
    assert result == {"quadruple": Number(value=400)}
    assert calls == [
        ("add_ten", 5),
        ("subtract_five", 15),
        ("square", 10),
        ("quadruple", 100),
    ]

    assert steps["double"].get_status() == StepStatus.CONDITION_NOT_MET
    assert steps["subtract_five"].get_status() == StepStatus.COMPLETED
    assert steps["square"].get_status() == StepStatus.COMPLETED
    assert steps["quadruple"].get_status() == StepStatus.COMPLETED


def test_high_value_takes_upper_branch_and_marks_inactive_descendants():
    calls = []
    workflow, steps = make_conditional_workflow(calls)

    runner = WorkflowRunner(workflow)
    result = asyncio.run(runner.run(first_input_data=Number(value=20)))

    # 20 -> 30 -> 60 -> 60*4
    assert result == {"quadruple": Number(value=240)}
    assert calls == [
        ("add_ten", 20),
        ("double", 30),
        ("quadruple", 60),
    ]

    assert steps["double"].get_status() == StepStatus.COMPLETED
    assert steps["subtract_five"].get_status() == StepStatus.CONDITION_NOT_MET
    assert steps["square"].get_status() == StepStatus.DEPENDENCY_SKIPPED
    assert steps["quadruple"].get_status() == StepStatus.COMPLETED


def test_boundary_value_uses_greater_than_or_equal_branch():
    calls = []
    workflow, steps = make_conditional_workflow(calls)

    runner = WorkflowRunner(workflow)
    # add_ten turns 10 into exactly 20; the >= edge must be selected.
    result = asyncio.run(runner.run(first_input_data=Number(value=10)))

    assert result == {"quadruple": Number(value=160)}
    assert ("double", 20) in calls
    assert not any(step_id in {"subtract_five", "square"} for step_id, _ in calls)
    assert steps["double"].get_status() == StepStatus.COMPLETED
    assert steps["subtract_five"].get_status() == StepStatus.CONDITION_NOT_MET


def test_no_matching_condition_executes_neither_branch():
    calls = []
    workflow, steps = make_conditional_workflow(calls, high_operator=">")

    runner = WorkflowRunner(workflow)
    # add_ten turns 10 into exactly 20; neither >20 nor <20 is true.
    result = asyncio.run(runner.run(first_input_data=Number(value=10)))

    assert result == {}
    assert calls == [("add_ten", 10)]

    assert steps["double"].get_status() == StepStatus.CONDITION_NOT_MET
    assert steps["subtract_five"].get_status() == StepStatus.CONDITION_NOT_MET
    assert steps["square"].get_status() == StepStatus.DEPENDENCY_SKIPPED
    assert steps["quadruple"].get_status() == StepStatus.DEPENDENCY_SKIPPED


def test_state_based_condition_routes_using_workflow_context():
    calls = []

    async def tracked_add_ten(x: Number, context) -> Number:
        calls.append(("add_ten", x.value))
        return await add_ten(x, context)

    async def tracked_double(x: dict[str, Number], context) -> Number:
        calls.append(("double", x["add_ten"].value))
        return await double(x, context)

    async def tracked_subtract_five(x: dict[str, Number], context) -> Number:
        calls.append(("subtract_five", x["add_ten"].value))
        return await subtract_five(x, context)

    add = make_step("add_ten", Number, tracked_add_ten)
    double_step = make_step("double", {"add_ten": Number}, tracked_double)
    subtract = make_step("subtract_five", {"add_ten": Number}, tracked_subtract_five)

    workflow = Workflow(metadata=WorkflowMetadata(name="state-based condition"))
    workflow.add_first_step(add)
    workflow.add_step(double_step)
    workflow.add_step(subtract)

    workflow.add_edge(
        Edge(
            from_step="add_ten",
            to_step="double",
            condition=EdgeCondition(
                type="state_based",
                field="route",
                operator="==",
                value="upper",
            ),
        )
    )
    workflow.add_edge(
        Edge(
            from_step="add_ten",
            to_step="subtract_five",
            condition=EdgeCondition(
                type="state_based",
                field="route",
                operator="==",
                value="lower",
            ),
        )
    )

    context = WorkflowContext(state_ref={"route": "upper"})
    runner = WorkflowRunner(workflow, start_context=context)
    result = asyncio.run(runner.run(first_input_data=Number(value=5)))

    assert result == {"double": Number(value=30)}
    assert calls == [("add_ten", 5), ("double", 15)]
    assert double_step.get_status() == StepStatus.COMPLETED
    assert subtract.get_status() == StepStatus.CONDITION_NOT_MET


def test_workflow_returns_a_result_for_each_final_step():
    async def triple(x: dict[str, Number], _) -> Number:
        return Number(value=x["add_ten"].value * 3)

    async def final_step_a(x: dict[str, Number], _) -> Number:
        return Number(value=x["quadruple"].value + 10)

    async def final_step_b(x: dict[str, Number], _) -> Number:
        return Number(value=x["quadruple"].value + 20)

    workflow = Workflow(metadata=WorkflowMetadata(name="multiple results"))

    workflow.add_first_step(make_step("add_ten", Number, add_ten))
    workflow.add_step(make_step("subtract_five", {"add_ten": Number}, subtract_five))
    workflow.add_step(make_step("double", {"add_ten": Number}, double))
    workflow.add_step(make_step("triple", {"add_ten": Number}, triple))
    workflow.add_step(make_step("square", {"subtract_five": Number}, square))
    workflow.add_step(
        make_step(
            "quadruple",
            {"double": Number, "square": Number, "triple": Number},
            quadruple,
        )
    )
    workflow.add_step(make_step("final_step_a", {"quadruple": Number}, final_step_a))
    workflow.add_step(make_step("final_step_b", {"quadruple": Number}, final_step_b))

    workflow.add_edge(Edge(from_step="add_ten", to_step="subtract_five"))
    workflow.add_edge(Edge(from_step="add_ten", to_step="double"))
    workflow.add_edge(Edge(from_step="add_ten", to_step="triple"))
    workflow.add_edge(Edge(from_step="subtract_five", to_step="square"))
    workflow.add_edge(Edge(from_step="square", to_step="quadruple"))
    workflow.add_edge(Edge(from_step="double", to_step="quadruple"))
    workflow.add_edge(Edge(from_step="triple", to_step="quadruple"))
    workflow.add_edge(Edge(from_step="quadruple", to_step="final_step_a"))
    workflow.add_edge(Edge(from_step="quadruple", to_step="final_step_b"))

    result = asyncio.run(
        WorkflowRunner(workflow).run(first_input_data=Number(value=10))
    )

    # add_ten -> 20, subtract_five -> 15, square -> 225,
    # double -> 40, triple -> 60, quadruple -> (225 + 40 + 60) * 4 = 1300
    assert result == {
        "final_step_a": Number(value=1310),
        "final_step_b": Number(value=1320),
    }
