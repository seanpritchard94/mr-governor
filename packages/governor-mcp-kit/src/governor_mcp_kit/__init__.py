"""mr-governor MCP kit: build domain MCP servers (HTTPS transport, state ledger, jobs, visit fence, schemas).

Start with :class:`~governor_mcp_kit.server.KitServer`. The modules:

- :mod:`~governor_mcp_kit.server`: tool registration and the standard tools;
- :mod:`~governor_mcp_kit.http` and :mod:`~governor_mcp_kit.healthcheck`: HTTPS serving and the probe;
- :mod:`~governor_mcp_kit.ledger`: the state ledger and the closing handle;
- :mod:`~governor_mcp_kit.jobs` and :mod:`~governor_mcp_kit.child`: jobs in threads or child processes;
- :mod:`~governor_mcp_kit.fence`: the visit fence;
- :mod:`~governor_mcp_kit.protocol`: the job-handle convention and tool marks;
- :mod:`~governor_mcp_kit.schemas` and :mod:`~governor_mcp_kit.sanitizer`: parameters and results;
- :mod:`~governor_mcp_kit.run_files`: the ``RunStore`` client for tool servers.
"""

from importlib.metadata import version

__version__ = version("governor-mcp-kit")

__all__ = ["__version__"]
