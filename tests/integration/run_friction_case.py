"""Run the small TNET3 valve-closure case and write one point's histories.

The script is intended to run directly for serial execution or under an MPI
launcher for distributed execution, for example:

    python tests/integration/run_friction_case.py --friction-model unsteady
    mpiexec -n 2 python tests/integration/run_friction_case.py \
        --friction-model unsteady --output /tmp/friction-mpi.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--friction-model",
        choices=("steady", "quasi-steady", "unsteady"),
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write JSON here on rank zero (defaults to standard output)",
    )
    args = parser.parse_args()
    output_path = args.output.resolve() if args.output is not None else None

    from mpi4py import MPI

    from ptsnet.simulation.sim import PTSNETSimulation

    communicator = MPI.COMM_WORLD
    rank = communicator.Get_rank()
    ranks = communicator.Get_size()

    with tempfile.TemporaryDirectory(prefix="ptsnet-friction-case-") as directory:
        workdir = Path(directory)
        input_file = workdir / "TNET3.inp"
        shutil.copyfile(ROOT / "ptsnet" / "examples" / "TNET3.inp", input_file)
        previous_directory = Path.cwd()
        os.chdir(workdir)
        try:
            simulation = PTSNETSimulation(
                workspace_name="friction-distributed-check",
                inpfile=str(input_file),
                settings={
                    "time_step": 0.01,
                    "duration": 0.25,
                    "default_wave_speed": 1000,
                    "warnings_on": False,
                    "show_progress": False,
                    "save_results": False,
                    "parallel": ranks > 1,
                    "friction_model": args.friction_model,
                },
            )
            simulation.add_pipe_output(
                "midpoint",
                "LINK-1",
                0.5,
                position_type="fraction",
                variables=("head", "flowrate"),
            )
            simulation.define_valve_operation(
                "VALVE-179",
                initial_setting=1.0,
                final_setting=0.0,
                start_time=0.10,
                end_time=0.20,
            )
            simulation.run()
            if rank == 0:
                history = {
                    variable: values.tolist()
                    for variable, values in simulation.interior_results[
                        "midpoint"
                    ].items()
                }
                time_s = simulation.time_stamps.tolist()
        finally:
            os.chdir(previous_directory)

    if rank == 0:
        result = {
            "friction_model": args.friction_model,
            "ranks": ranks,
            "time_step_s": 0.01,
            "duration_s": 0.25,
            "time_s": time_s,
            "history": history,
        }
        serialized = json.dumps(result, indent=2)
        if output_path is None:
            print(serialized)
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(serialized + "\n")


if __name__ == "__main__":
    main()
