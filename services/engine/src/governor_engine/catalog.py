"""The pinned tool catalog as a file on the engine's container (plan 6.6).

``mrg catalog approve`` writes the file; the engine only reads it, at start
(so a missing or damaged file stops the engine before any run) and again at
the start of every run (so a re-approval takes effect at the next run).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import ValidationError

from governor_core.errors import ConfigurationError
from governor_core.policy.pinned import PinnedCatalog

__all__ = ["FilePinnedCatalog"]


class FilePinnedCatalog:
    """A ``PinnedCatalogSource`` reading one JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> PinnedCatalog:
        try:
            return PinnedCatalog.model_validate_json(self.path.read_bytes())
        except (OSError, ValidationError) as exc:
            raise ConfigurationError(
                f"cannot read the pinned tool catalog {str(self.path)!r}: {exc}"
            ) from exc

    async def load(self) -> PinnedCatalog:
        return await asyncio.to_thread(self.read)
