"""mr-governor agent-worker: the phase-run API over HTTPS, hosting an AgentRuntime."""

from importlib.metadata import version

__version__ = version("governor-agent-worker")

__all__ = ["__version__"]
