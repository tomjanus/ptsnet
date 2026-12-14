"""Measure a small, reproducible PTSNet valve-closure simulation.

Run from the repository root with:

    python benchmarks/benchmark_friction.py --repeats 3

The first run warms up Numba compilation; reported measurements exclude it.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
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
) -> dict[str, object]:
    """Run TNET3 and return runtime plus settings captured after initialization."""
    from ptsnet.simulation.sim import PTSNETSimulation
    from publication.friction_model_study import (
        configure_valve_closure,
        snap_time_to_grid,
    )

    settings = {
        "time_step": 0.01,
        "duration": 0.25,
        "default_wave_speed": 1000,
        "wave_speed_method": "optimal",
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
    requested_valve_start_s = 0.10
    requested_valve_end_s = 0.20
    aligned_valve_start_s = snap_time_to_grid(
        requested_valve_start_s, float(simulation.time_step)
    )
    aligned_valve_end_s = snap_time_to_grid(
        requested_valve_end_s, float(simulation.time_step)
    )
    valve_schedule = configure_valve_closure(
        simulation,
        valve_name="VALVE-179",
        valve_type="butterfly",
        time_step_s=float(simulation.time_step),
        start_s=aligned_valve_start_s,
        end_s=aligned_valve_end_s,
        initial_setting=1.0,
        final_setting=0.0,
        curve_settings=(1.0, 0.8, 0.6, 0.4, 0.2, 0.0),
        curve_loss_coefficients=(0.067, 0.044, 0.024, 0.011, 0.004, 0.0),
    )
    simulation.run()
    elapsed_s = time.perf_counter() - start

    pipe_state = simulation.ss["pipe"]
    pipes = []
    for index, label in enumerate(pipe_state.labels):
        segments = int(round(float(pipe_state.segments[index])))
        spacing_m = float(pipe_state.dx[index])
        adjusted_speed = float(pipe_state.wave_speed[index])
        pipes.append(
            {
                "pipe": str(label),
                "segments": segments,
                "spacing_m": spacing_m,
                "desired_wave_speed_m_s": float(
                    pipe_state.desired_wave_speed[index]
                ),
                "adjusted_wave_speed_m_s": adjusted_speed,
                "wave_speed_adjustment_percent": float(
                    pipe_state.wave_speed_adjustment[index]
                ),
                "courant": adjusted_speed * float(simulation.time_step) / spacing_m,
            }
        )
    effective = {
        "friction_model": simulation.settings.friction_model,
        "wave_speed_method": "optimal",
        "time_step_s": float(simulation.time_step),
        "time_steps": int(simulation.settings.time_steps),
        "integration_intervals": max(1, len(simulation.time_stamps) - 1),
        "valve_schedule": valve_schedule,
        "configured_duration_s": float(simulation.settings.duration),
        "nominal_step_count_duration_s": float(
            simulation.settings.time_steps * simulation.time_step
        ),
        "time_vector_first_s": float(simulation.time_stamps[0]),
        "time_vector_last_s": float(simulation.time_stamps[-1]),
        "simulated_interval_s": float(
            simulation.time_stamps[-1] - simulation.time_stamps[0]
        ),
        "num_pipes": len(pipes),
        "num_segments": int(sum(pipe["segments"] for pipe in pipes)),
        "pipes": pipes,
    }
    return {"elapsed_s": elapsed_s, "effective": effective}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--friction-model",
        choices=("steady", "quasi-steady", "unsteady"),
        default=None,
        help="omit for the existing steady-friction default",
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

    effective = warmup["effective"]
    runtimes = [float(result["elapsed_s"]) for result in measurements]
    if any(result["effective"] != effective for result in measurements):
        raise RuntimeError("benchmark repetitions did not use a matched effective grid")
    median_runtime = statistics.median(runtimes)
    intervals = int(effective["integration_intervals"])
    spread_iqr = float(numpy.percentile(runtimes, 75) - numpy.percentile(runtimes, 25))
    report = {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "wntr": wntr.__version__,
        "numba": numba.__version__,
        "hardware": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "logical_cpu_count": os.cpu_count(),
        },
        "requested": {
            "network": "ptsnet/examples/TNET3.inp",
            "time_step_s": 0.01,
            "duration_s": 0.25,
            "default_wave_speed_m_s": 1000,
            "wave_speed_method": "optimal",
            "valve": "VALVE-179",
            "valve_initial_setting": 1.0,
            "valve_final_setting": 0.0,
            "valve_start_s": 0.10,
            "valve_end_s": 0.20,
            "save_results": False,
            "parallel": False,
            "process_count": 1,
        },
        "effective": effective,
        "warmup_run_s": float(warmup["elapsed_s"]),
        "measured_runs_s": runtimes,
        "median_measured_run_s": median_runtime,
        "minimum_measured_run_s": min(runtimes),
        "maximum_measured_run_s": max(runtimes),
        "iqr_measured_run_s": spread_iqr,
        "intervals": intervals,
        "median_measured_run_per_interval_s": median_runtime / intervals,
        "measured_run_per_interval_s": [
            runtime / intervals for runtime in runtimes
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
