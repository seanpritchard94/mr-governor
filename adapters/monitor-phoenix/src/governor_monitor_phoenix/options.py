"""The adapter's options (``GOVERNOR_MONITOR__OPTIONS``), validated with ``parse_options``."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveFloat, PositiveInt

from governor_monitor_phoenix.content import CaptureContent, ContentPolicy

__all__ = ["PhoenixOptions"]


class PhoenixOptions(BaseModel):
    """Where to export spans and how much content to keep.

    ``endpoint`` is Phoenix's OTLP/HTTP traces URL. In the compose stack it is
    HTTPS (``https://phoenix:6006/v1/traces``) and ``ca_file`` is the local
    development CA that signed Phoenix's certificate (CLAUDE.md: every hop
    between containers is HTTPS). Only OTLP over HTTP is supported: GOVERNOR's
    gRPC option is not ported (review queue, 1.6).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    endpoint: HttpUrl = HttpUrl("http://localhost:6006/v1/traces")
    ca_file: Path | None = None
    project_name: str = Field(default="governor", min_length=1)
    capture_content: CaptureContent = CaptureContent.TRUNCATED
    max_content_chars: PositiveInt = 2000
    export_timeout_seconds: PositiveFloat = 10.0
    trace_http: bool = True
    """Instrument the process's ``httpx2`` clients so every request carries ``traceparent`` (plan 3.4)."""

    def content_policy(self) -> ContentPolicy:
        return ContentPolicy(self.capture_content, self.max_content_chars)
