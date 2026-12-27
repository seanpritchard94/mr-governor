"""A cut-down copy of GOVERNOR's RealMLP subprocess worker (spike S5, throwaway).

GOVERNOR: src/governor_server/tools/realmlp_worker.py at f11d8e3. Same protocol: the parent
pickles a payload to --input, the worker writes its result to --output, and progress and
errors go to stdout as JSON lines. Same thread pinning before torch is imported, unless
--keep-threads is passed (to test whether Linux needs it).
"""

from __future__ import annotations

import os
import sys

if "--keep-threads" not in sys.argv:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402


def _emit(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _estimator(name: str) -> Any:
    if name == "tabm":
        from pytabkit import TabM_D_Classifier

        return TabM_D_Classifier
    from pytabkit import RealMLP_TD_Classifier

    return RealMLP_TD_Classifier


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("fit", "predict"), default="fit")
    parser.add_argument("--keep-threads", action="store_true")
    args = parser.parse_args(argv)
    try:
        import torch

        _emit({"progress": f"torch threads={torch.get_num_threads()}"})
        with args.input.open("rb") as f:
            payload = pickle.load(f)  # noqa: S301 - our own parent's payload
        if args.mode == "fit":
            model = _estimator(payload.get("estimator", "realmlp"))(**payload["params"])
            model.fit(payload["x"], payload["y"])
            result: Any = model
        else:
            result = np.asarray(payload["model"].predict_proba(payload["x"]))
        with args.output.open("wb") as f:
            pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
        _emit({"done": True})
        return 0
    except Exception as exc:
        _emit({"error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
