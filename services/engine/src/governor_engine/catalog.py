"""The pinned tool catalog as a file on the engine's container (plan 6.6).

``mrg catalog approve`` writes the file; the engine only reads it, at start
(so a missing or damaged file stops the engine before any run) and again at
the start of every run (so a re-approval takes effect at the next run). The
reader is the core's, which guard-service shares (plan 6.4).
"""

from __future__ import annotations

from governor_core.policy.pinned import FilePinnedCatalog

__all__ = ["FilePinnedCatalog"]
