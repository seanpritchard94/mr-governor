"""generate_submission writes a plain file name into the run's results directory (1.2)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from governor_ds_tools.schemas import GenerateSubmissionParams
from governor_ds_tools.tools.evaluation import generate_submission
from governor_mcp_kit.ledger import StateLedger


@pytest.mark.parametrize(
    "path", ["../submission.csv", "/etc/cron.d/x.csv", "sub/dir.csv", ".hidden.csv", "out.sh"]
)
def test_a_path_outside_the_results_directory_is_refused(path: str) -> None:
    with pytest.raises(ValidationError):
        GenerateSubmissionParams(id_col="id", prediction_col="y", output_path=path)


def test_the_submission_lands_in_the_results_directory(tmp_path: Path) -> None:
    ledger = StateLedger()

    async def body() -> str:
        await ledger.put_many(
            {
                "_config_results_dir": str(tmp_path),
                "logit_stack_pred": np.array([0.1, 0.9]),
                "test": pd.DataFrame({"id": [7, 8]}),
            }
        )
        params = GenerateSubmissionParams(id_col="id", prediction_col="y", output_path="final.csv")
        return (await generate_submission(ledger, params)).message

    message = asyncio.run(body())
    assert str(tmp_path / "final.csv") in message
    written = pd.read_csv(tmp_path / "final.csv")
    assert list(written["id"]) == [7, 8]
