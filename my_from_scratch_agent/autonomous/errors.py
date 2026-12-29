class AgentExecutionError(Exception):
    def __init__(self, *args: object) -> None:
        super().__init__(*args)


class NoNextAgentError(Exception):
    def __init__(self, *args):
        super().__init__(*args)


class AgentNotFoundError(Exception):
    def __init__(self, *args):
        super().__init__(*args)
