"""The ``governor.call_log`` entry point: ``agentgateway = "governor_gateway_agentgateway.call_log_loader:load"``."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from governor_core.ports.call_log import CallLog
from governor_core.registry import AdapterOptions, parse_options
from governor_gateway_agentgateway.call_log import AccessLogCallLog

__all__ = ["AccessLogCallLogOptions", "load"]


class AccessLogCallLogOptions(BaseModel):
    """``path``: the file the records are kept in; without it they are kept in memory only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str | None = Field(default=None, min_length=1)


def load(options: AdapterOptions) -> CallLog:
    """Build an :class:`AccessLogCallLog`.

    The call log fails closed (the refresh check and the audit rely on it),
    so a file whose directory is missing stops the service at start.
    """
    parsed = parse_options(AccessLogCallLogOptions, options)
    if parsed.path is None:
        return AccessLogCallLog()
    path = Path(parsed.path)
    if not path.parent.is_dir():
        raise NotADirectoryError(f"the call log's directory {path.parent} is not a directory")
    return AccessLogCallLog(path)
