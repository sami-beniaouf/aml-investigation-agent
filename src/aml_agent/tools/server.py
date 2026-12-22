"""MCP server exposing the investigation tools.

Usage: uv run python -m aml_agent.tools.server

The server communicates over standard input and output, and is started by its MCP client.
"""

import functools
import inspect
from collections.abc import Callable

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from aml_agent.config import DataPaths
from aml_agent.tools.investigation import TOOLS
from aml_agent.tools.source import DataSource, ToolInputError

INSTRUCTIONS = (
    "Read-only tools to investigate one anti-money-laundering alert on synthetic data. Every tool "
    "takes the alert identifier and returns nothing booked after the alert window."
)


def _bind(tool: Callable, source: DataSource) -> Callable:
    """Provide the data source, and remove it from the signature shown to clients.

    Input errors are converted to ``ToolError``, the only exception whose message reaches clients.
    """
    signature = inspect.signature(tool)
    parameters = list(signature.parameters.values())[1:]

    @functools.wraps(tool)
    def bound(**arguments: object) -> object:
        try:
            return tool(source, **arguments)
        except ToolInputError as error:
            raise ToolError(str(error)) from error

    del bound.__wrapped__
    bound.__signature__ = signature.replace(parameters=parameters)
    bound.__annotations__ = {p.name: p.annotation for p in parameters} | {
        "return": signature.return_annotation
    }
    return bound


def create_server(source: DataSource) -> MCPServer:
    """Return a server with every investigation tool bound to one data source."""
    server = MCPServer("aml-investigation", instructions=INSTRUCTIONS, log_level="WARNING")
    for tool in TOOLS:
        server.tool(
            annotations=ToolAnnotations(
                read_only_hint=True,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            )
        )(_bind(tool, source))
    return server


def main() -> None:
    with DataSource(DataPaths.from_environment()) as source:
        create_server(source).run("stdio")


if __name__ == "__main__":
    main()
