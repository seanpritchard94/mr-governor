"""Identifier types shared by the ports."""

from typing import Annotated

from pydantic import StringConstraints

__all__ = ["RUN_ID_PATTERN", "RunId"]

RUN_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
"""Run ids name directories and gateway endpoints, so they stay path- and URL-safe."""

type RunId = Annotated[str, StringConstraints(pattern=RUN_ID_PATTERN)]
