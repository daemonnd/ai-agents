import logging

from rich.logging import RichHandler


class ConsoleDependencyFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return (
            record.name.startswith("my_from_scratch_agent") or record.name == "__main__"
        )


rich_handler = RichHandler()
rich_handler.addFilter(ConsoleDependencyFilter())

logging.basicConfig(
    level=logging.DEBUG,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[rich_handler],  # Pass the filtered instance here
    force=True,  # Ensures existing root handlers are replaced
)
