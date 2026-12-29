class NoInputError(Exception):
    def __init__(self, *args: object) -> None:
        super().__init__(*args)


class WorkflowDeadlock(Exception):
    def __init__(self, *args: object) -> None:
        super().__init__(*args)


class WorkflowStructureError(Exception):
    def __init__(self, *args: object) -> None:
        super().__init__(*args)


class WorkflowExecutionError(Exception):
    def __init__(self, *args: object) -> None:
        super().__init__(*args)


class StepExecutionError(Exception):
    def __init__(self, *args: object) -> None:
        super().__init__(*args)
