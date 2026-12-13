"""Measure a small, reproducible PTSNet valve-closure simulation.

Run from the repository root with:

    python benchmarks/benchmark_friction.py --repeats 3

The first run warms up Numba compilation; reported measurements exclude it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_case(
    workspace_name: str,
    friction_model: str | None,
    input_file: Path,
) -> float:
    """Run the TNET3 valve-closure case and return total elapsed seconds."""
    from ptsnet.simulation.sim import PTSNETSimulation

    settings = {
        "time_step": 0.01,
        "duration": 0.25,
        "default_wave_speed": 1000,
        "warnings_on": False,
        "show_progress": False,
        "save_results": False,
        "parallel": False,
    }
    if friction_model is not None:
        settings["friction_model"] = friction_model

    start = time.perf_counter()
    simulation = PTSNETSimulation(
        workspace_name=workspace_name,
        inpfile=str(input_file),
        settings=settings,
    )
    simulation.define_valve_operation(
        "VALVE-179",
        initial_setting=1.0,
        final_setting=0.0,
        start_time=0.10,
        end_time=0.20,
    )
    simulation.run()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--friction-model",
        choices=("steady", "quasi-steady", "unsteady"),
        default=None,
        help="omit for the pre-selector steady-friction baseline",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")

    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache_root / "ptsnet" / "numba"))
    sys.path.insert(0, str(ROOT))

    import numba
    import numpy
    import scipy
    import wntr

    with tempfile.TemporaryDirectory(prefix="ptsnet-friction-benchmark-") as temp_dir:
        os.chdir(temp_dir)
        input_file = Path(temp_dir) / "TNET3.inp"
        shutil.copyfile(ROOT / "ptsnet" / "examples" / "TNET3.inp", input_file)
        warmup = run_case("friction-warmup", args.friction_model, input_file)
        measurements = [
            run_case(f"friction-repeat-{i}", args.friction_model, input_file)
            for i in range(args.repeats)
        ]

    config = {
        "network": "ptsnet/examples/TNET3.inp",
        "time_step_s": 0.01,
        "duration_s": 0.25,
        "steps": 25,
        "default_wave_speed_m_s": 1000,
        "friction_model": args.friction_model or "existing steady default",
        "valve": "VALVE-179",
        "valve_initial_setting": 1.0,
        "valve_final_setting": 0.0,
        "valve_start_s": 0.10,
        "valve_end_s": 0.20,
        "save_results": False,
        "parallel": False,
        "ranks": 1,
    }
    print(
        json.dumps(
            {
                "python": sys.version.split()[0],
                "numpy": numpy.__version__,
                "scipy": scipy.__version__,
                "wntr": wntr.__version__,
                "numba": numba.__version__,
                "config": config,
                "warmup_run_s": warmup,
                "measured_runs_s": measurements,
                "median_measured_run_s": statistics.median(measurements),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
