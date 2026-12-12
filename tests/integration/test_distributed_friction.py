"""Optional serial-versus-MPI regression checks for friction modes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "tests" / "integration" / "run_friction_case.py"
MPIEXEC = shutil.which("mpiexec")
MPI4PY_AVAILABLE = True
try:
    import mpi4py  # noqa: F401
except ImportError:
    MPI4PY_AVAILABLE = False


@pytest.mark.parametrize("friction_model", ["steady", "quasi-steady", "unsteady"])
@pytest.mark.skipif(
    MPIEXEC is None or not MPI4PY_AVAILABLE,
    reason="serial-versus-MPI check requires mpi4py and mpiexec",
)
def test_serial_and_two_rank_friction_histories_match(
    friction_model: str, tmp_path: Path
) -> None:
    serial_output = tmp_path / "serial.json"
    parallel_output = tmp_path / "parallel.json"
    environment = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        environment["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
        environment["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"

    subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--friction-model",
            friction_model,
            "--output",
            str(serial_output),
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    subprocess.run(
        [
            MPIEXEC,
            "-n",
            "2",
            sys.executable,
            str(RUNNER),
            "--friction-model",
            friction_model,
            "--output",
            str(parallel_output),
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )

    serial = json.loads(serial_output.read_text())
    parallel = json.loads(parallel_output.read_text())
    assert serial["friction_model"] == parallel["friction_model"] == friction_model
    assert serial["ranks"] == 1
    assert parallel["ranks"] == 2
    assert serial["time_s"] == parallel["time_s"]
    for variable in ("head", "flowrate"):
        np.testing.assert_allclose(
            serial["history"][variable],
            parallel["history"][variable],
            rtol=1e-8,
            atol=1e-8,
        )
