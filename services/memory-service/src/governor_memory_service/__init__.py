"""memory-service: the MCP facade over a ``MemoryStore``, with redaction on every write (plan 4.1)."""

from importlib.metadata import version

__version__ = version("governor-memory-service")

__all__ = ["__version__"]
