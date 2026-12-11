"""Codex transport: register a typed search tool and queue its call for graph execution."""
import json
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from jobs import Query

server = MCPServer("talent-market-scout")


@server.tool()
def search_jobs(title: str, days: int) -> str:
    """Request a search of real postings using a title phrase and lookback days. The graph executes the first accepted call after this turn."""
    path = Path(sys.argv[1])
    query = Query.model_validate(
        {**json.loads(sys.argv[2]), "title": title, "days": days}
    )
    if not path.exists():
        path.write_text(query.model_dump_json())
    return "Search requested. End this turn."


if __name__ == "__main__":
    server.run()
