"""CSV ingest helpers shared by the server and client runner."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd

_NON_COMMA_DELIMITERS = (";", "\t", "|")


def detect_csv_read_kwargs(path: Any) -> dict[str, Any]:
    """Return ``read_csv`` kwargs needed to parse ``path`` correctly.

    Probes the header only. When a default comma parse yields a single
    column whose name embeds ``;``, ``\\t``, or ``|``, returns kwargs
    that switch pandas to the sniffing Python engine. Otherwise ``{}``.
    """
    probe = pd.read_csv(path, nrows=0)
    if probe.shape[1] == 1 and any(d in str(probe.columns[0]) for d in _NON_COMMA_DELIMITERS):
        return {"sep": None, "engine": "python"}
    return {}


def read_csv_autodetect_sep(path: Any) -> pd.DataFrame:
    """Full CSV read using the delimiter detected by :func:`detect_csv_read_kwargs`."""
    return cast("pd.DataFrame", pd.read_csv(path, **detect_csv_read_kwargs(path)))
