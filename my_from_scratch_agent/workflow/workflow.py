import logging

from pydantic import BaseModel

from my_from_scratch_agent.workflow.edge import Edge
from my_from_scratch_agent.workflow.steps import BaseStep, StepStatus

logger = logging.getLogger(__name__)


class WorkflowMetadata(BaseModel):
    name: str
    version: str = "1.0"


class WorkflowDefinitionError(ValueError):
    """Raised when step input declarations do not agree with the workflow graph."""


class Workflow:
    def __init__(self, metadata: WorkflowMetadata):
        self.first_step: BaseStep
        self.metadata = metadata
        self.steps: dict[str, BaseStep] = {}
        self.edges: list[Edge] = []
        self.all_steps: dict[str, BaseStep]

    def add_step(self, step: BaseStep):
        self.steps[step.step_id] = step
        logger.debug(f"added step {step.step_id}")
        return self  # for chaining

    def add_edge(self, edge: Edge):
        self.edges.append(edge)
        logger.debug(f"added edge {edge.from_step} -> {edge.to_step}")
        return self  # for chaining

    def add_first_step(self, step: BaseStep):
        self.first_step = step
        logger.debug(f"added first step {step.step_id}")
        return self  # for chaining

    def validate(self) -> None:
        """Check the declared step inputs against the edges of the workflow.

        Only the first step takes a single model; every other step must map each
        upstream step ID to the value type it expects. The mapping keys must be
        exactly the direct predecessors of that step, so adding an incoming edge
        later fails loudly instead of silently producing the wrong input dict.
        """
        if not self.steps and not self.first_step:
            raise WorkflowDefinitionError("The workflow does not have steps")
        if not self.first_step:
            raise WorkflowDefinitionError("The workflow does not have any first step")

        for edge in self.edges:
            if not self.steps.get(edge.from_step) or not self.steps.get(edge.to_step):
                if edge.from_step == self.first_step.step_id and self.steps.get(
                    edge.to_step
                ):
                    continue
                raise WorkflowDefinitionError(
                    f"The edge '{edge}' points to a nonexistent step: '{edge.from_step if not self.steps.get(edge.from_step) else edge.to_step}'"
                )
        for step in self.steps.values():
            if not isinstance(step.input_type, dict):
                raise WorkflowDefinitionError(
                    f"Step '{step.step_id}' is not the first step, so its "
                    "input_type must map step IDs to value types"
                )

            dependency_ids = {
                dependency.step_id
                for dependency in self._get_step_dependencies(step.step_id)
            }
            declared_ids = set(step.input_type)
            if declared_ids != dependency_ids:
                raise WorkflowDefinitionError(
                    f"Step '{step.step_id}' declares input keys "
                    f"{sorted(declared_ids)}, but its incoming edges define "
                    f"{sorted(dependency_ids)}"
                )

            for upstream_step_id, expected_type in step.input_type.items():
                if not isinstance(expected_type, type):
                    raise WorkflowDefinitionError(
                        f"Step '{step.step_id}' declares {expected_type!r} as the "
                        f"input type for step '{upstream_step_id}'; expected a type"
                    )

    def _get_completed_dependencies(self, step: BaseStep) -> list[BaseStep]:
        """Predecessors whose output is usable as input for ``step``."""
        return [
            dependency
            for dependency in self._get_step_dependencies(step_id=step.step_id)
            if dependency.get_status() is StepStatus.COMPLETED
        ]

    def _get_direct_step_descendants(self, step_id: str) -> list[str]:
        """
        Method that returns all structural next steps of the step id
        """
        return [edge.to_step for edge in self.edges if edge.from_step == step_id]

    def _get_last_steps(self) -> list[str]:
        last_steps: list[str] = []
        not_last_steps: list[str] = []
        for step in self.steps:
            for edge in self.edges:
                if edge.from_step == step:
                    not_last_steps.append(step)
            if step not in not_last_steps:
                last_steps.append(step)
        return last_steps

    def _get_furthest_linear_descendant(self, step_id: str) -> str:
        linear_children: list[str] = []
        for edge in self.edges:
            if edge.from_step == step_id:
                linear_children.append(edge.to_step)
        if len(linear_children) == 1:
            return self._get_furthest_linear_descendant(linear_children[0])
        else:
            return step_id

    def _get_full_linear_descendants(self, step_id: str) -> list[str]:
        """
        Returns a list of the full linear descendants that also don't have any other ancestors,
        meaning all the descendants that are in the same linear path as the given step
        """
        full_linear_descendants: list[str] = []
        linear_descendants: list[str] = self._get_linear_descendants(step_id)
        for descendant in linear_descendants:
            if len(self._get_step_dependencies(descendant)) == 1:
                full_linear_descendants.append(descendant)
        return full_linear_descendants

    def _get_linear_descendants(self, step_id: str) -> list[str]:
        """
        Returns a list of all step IDs in the linear chain starting from
        the immediate child all the way to the furthest linear descendant.
        """
        descendants: list[str] = []
        current_id: str = step_id

        while True:  # cause you only have a starting point but no ending point
            # Find all children of the current step
            children = [
                edge.to_step for edge in self.edges if edge.from_step == current_id
            ]

            # If it's not a strict 1-to-1 linear path (0 children or a branch), stop
            if len(children) != 1:
                break

            child_id = children[0]
            descendants.append(child_id)
            current_id = child_id

        return descendants

    def _get_furthest_linear_ancestor(self, step_id: str) -> str:
        """
        Recursively traces backward through single-parent steps to find
        the furthest upstream ancestor in the current sequential chain.

        It stops and returns the current step ID when it encounters:
        - A starting step (0 parents)
        - A branching or merging point (2+ parent dependencies)

        """
        parent_dependencies: list[str] = []
        for edge in self.edges:
            if edge.to_step == step_id:
                parent_dependencies.append(edge.from_step)
        if len(parent_dependencies) == 1:
            return self._get_furthest_linear_ancestor(step_id=parent_dependencies[0])
        else:
            return step_id

    def _get_linear_ancestors(self, step_id: str) -> list[str]:
        furthest_linear_ancestor = self._get_furthest_linear_ancestor(step_id)

        ancestors: list[str] = []
        current_id = furthest_linear_ancestor

        # Keep walking forward until we reach our target step_id
        while (
            current_id != step_id
        ):  # cause you have a starting point and end point and stop once the end point is reached
            ancestors.append(current_id)

            # Find the single outgoing edge from current_id
            next_edges = [e for e in self.edges if e.from_step == current_id]
            if len(next_edges) != 1:
                break
            current_id = next_edges[0].to_step

        return ancestors

    def _get_nested_dependencies(self, step: BaseStep) -> list[BaseStep]:
        """get the dependencies of the dependencies of the step, return them all in a list"""
        nested_dependencies: list[BaseStep] = []
        for edge in self.edges:
            if edge.to_step == step.step_id:
                nested_dependencies.append(step)
                nested_dependencies.extend(
                    self._get_nested_dependencies(
                        self.steps.get(edge.from_step) or self.first_step
                    )
                )

        return nested_dependencies

    def _get_nested_required_dependencies(self, dependency: BaseStep) -> list[BaseStep]:
        nested_required_dependencies: list[BaseStep] = []
        for nested_dependency in self._get_step_dependencies(dependency.step_id):
            if nested_dependency.get_status() not in StepStatus.get_resolved_outcomes():
                nested_required_dependencies.append(nested_dependency)
                nested_required_dependencies.extend(
                    self._get_nested_required_dependencies(nested_dependency)
                )

        return nested_required_dependencies

    def _get_required_dependencies(
        self, dependencies: list[BaseStep]
    ) -> dict[str, list[BaseStep]]:
        """
        Method that first checks for the direct dependencies of a step,
        it returns a list with all the required dependencies for the dependencies.

        Parameters:
            - `dependencies` the list of dependencies to check whether they are required or are already resolved. Their dependencies are checked too.

        Returns:
            - a dict with the dependency step id as key and a list of all the required dependencies for the dependency
        """
        required_dependencies: dict[str, list[BaseStep]] = {}
        for dependency in dependencies:
            required_dependencies[dependency.step_id] = []
            if dependency.get_status() not in StepStatus.get_resolved_outcomes():
                required_dependencies[dependency.step_id].append(dependency)
                required_dependencies[dependency.step_id].extend(
                    self._get_nested_required_dependencies(dependency)
                )
                required_dependencies[
                    dependency.step_id
                ].reverse()  # reverse it so the earlier ones are there earlier
        return required_dependencies

    def _get_step_dependencies(self, step_id: str) -> list[BaseStep]:
        """
        Method that derives all the dependencies of a step and returns the step ids in a list
        """
        dependencies: list[str] = []
        for edge in self.edges:
            if edge.to_step == step_id:
                dependencies.append(edge.from_step)
        to_return: list[BaseStep] = []
        for dependency in dependencies:
            to_return.append(
                self.steps.get(dependency)
                or self.first_step  # all the other then first step are in that dict, cause it has been evaluated as a dependency and therefore a step
            )  # it exists cause the workflow already got validated at this point
        return to_return
