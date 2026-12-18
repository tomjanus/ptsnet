"""One-at-a-time friction sensitivity study on the Tnet0 example network.

Runs the same valve-closure transient under a baseline unsteady-friction
configuration and under single-parameter variations (kinematic viscosity,
turbulent friction-factor method, uniform relative roughness, constant IAB
coefficient). Prints the peak head at the mid-point of pipe 1 and the largest
absolute head difference from baseline for each case.

Labels: viscosity and roughness values are *sensitivity parameters* chosen
for this demonstration, not calibrated or literature values for this network.
Run from the repository root:

    python examples/friction_sensitivity_tnet0.py [--smoke]
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from ptsnet.simulation.sim import PTSNETSimulation

NETWORK = Path(__file__).resolve().parent / "tsnetplus_tnet0.inp"


def run_case(name, settings_extra, duration_s):
    settings = {
        "time_step": 0.01,
        "duration": duration_s,
        "default_wave_speed": 1200.0,
        "wave_speed_method": "user",
        "warnings_on": False,
        "show_progress": False,
        "save_results": False,
        "friction_model": "unsteady",
    }
    settings.update(settings_extra)
    sim = PTSNETSimulation(workspace_name=name, inpfile=str(NETWORK), settings=settings)
    sim.add_pipe_output("mid", "1", 0.5, variables=("head",))
    valve_times = np.nextafter(np.arange(10, 21) * 0.01, np.inf)
    sim.add_curve(
        "case_valve_curve", "valve",
        [1.0, 0.8, 0.6, 0.4, 0.2, 0.0],
        [0.067, 0.044, 0.024, 0.011, 0.004, 0.0],
    )
    sim.assign_curve_to("case_valve_curve", "3")
    sim.define_valve_settings("3", valve_times, np.linspace(1.0, 0.0, valve_times.size))
    sim.run()
    return np.asarray(sim.interior_results["mid"]["head"], dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="short duration for a quick check")
    args = parser.parse_args()
    duration_s = 0.5 if args.smoke else 5.0

    cases = [
        ("baseline", {}),
        ("viscosity_x2", {"kinematic_viscosity": 2.008e-6}),
        ("colebrook", {"friction_factor_method": "colebrook"}),
        ("eps_D_0.005", {"relative_roughness": 0.005}),
        ("constant_k_0.015", {"iab_coefficient_method": "constant", "iab_k": 0.015}),
        ("zero_k", {"iab_k": 0.0}),
    ]
    with tempfile.TemporaryDirectory(prefix="ptsnet-friction-sensitivity-") as tmp:
        # EPANET writes report/binary files beside relative paths; keep them out of the repo.
        import os
        os.chdir(tmp)
        results = {name: run_case(f"sens-{name}", extra, duration_s) for name, extra in cases}

    baseline = results["baseline"]
    print(f"{'case':<20} {'peak head [m]':>14} {'max |diff| vs baseline [m]':>28}")
    for name, head in results.items():
        print(f"{name:<20} {head.max():>14.4f} {np.max(np.abs(head - baseline)):>28.4e}")


if __name__ == "__main__":
    main()
