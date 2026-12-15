from pathlib import Path

import numpy as np
import pytest

from ptsnet.simulation.sim import PTSNETSimulation


NETWORK_PATH = Path(__file__).resolve().parents[1] / "examples" / "tsnetplus_tnet0.inp"
OBSERVATIONS = (
    ("pipe1_mid", "1", 0.5),
    ("pipe2_mid", "2", 0.5),
    ("pipe2_near_valve", "2", 0.9),
)


@pytest.mark.parametrize("friction_model", ("steady", "quasi-steady", "unsteady"))
def test_tsnetplus_tnet0_case_runs_three_friction_models(
    friction_model, tmp_path, monkeypatch
):
    """The adapted Tnet0 case is finite, aligned, and non-cavitating in this run."""
    assert NETWORK_PATH.is_file()
    monkeypatch.chdir(tmp_path)

    time_step_s = 0.01
    simulation = PTSNETSimulation(
        workspace_name=f"tnet0-{friction_model}",
        inpfile=str(NETWORK_PATH),
        settings={
            "time_step": time_step_s,
            "duration": 0.5,
            "default_wave_speed": 1200.0,
            "wave_speed_method": "user",
            "warnings_on": False,
            "show_progress": False,
            "save_results": False,
            "friction_model": friction_model,
        },
    )

    for name, pipe_name, position in OBSERVATIONS:
        simulation.add_pipe_output(
            name, pipe_name, position, variables=("head", "flowrate")
        )

    valve_step_indices = np.arange(10, 21)
    valve_times_s = np.nextafter(valve_step_indices * time_step_s, np.inf)
    simulation.add_curve(
        "case_valve_curve",
        "valve",
        [1.0, 0.8, 0.6, 0.4, 0.2, 0.0],
        [0.067, 0.044, 0.024, 0.011, 0.004, 0.0],
    )
    simulation.assign_curve_to("case_valve_curve", "3")
    simulation.define_valve_settings(
        "3",
        valve_times_s,
        np.linspace(1.0, 0.0, valve_times_s.size),
    )

    simulation.run()

    assert simulation.time_step == pytest.approx(time_step_s)
    assert simulation.time_stamps.shape == (simulation.settings.time_steps,)
    np.testing.assert_allclose(
        simulation.ss["pipe"].wave_speed
        * time_step_s
        / simulation.ss["pipe"].dx,
        1.0,
        rtol=1e-12,
        atol=1e-12,
    )

    atmospheric_head_m = 101325.0 / (998.2 * 9.807)
    vapor_pressure_head_m = 2339.0 / (998.2 * 9.807)
    for name, _, _ in OBSERVATIONS:
        result = simulation.interior_results[name]
        head_m = np.asarray(result["head"], dtype=float)
        flowrate_m3_s = np.asarray(result["flowrate"], dtype=float)
        assert head_m.shape == simulation.time_stamps.shape
        assert flowrate_m3_s.shape == simulation.time_stamps.shape
        assert np.all(np.isfinite(head_m))
        assert np.all(np.isfinite(flowrate_m3_s))

        # The network's pipes and junctions are at datum elevation zero.
        absolute_pressure_head_m = head_m + atmospheric_head_m
        assert np.min(absolute_pressure_head_m) > vapor_pressure_head_m


def test_positive_iab_changes_tnet0_transient_relative_to_zero_k(
    tmp_path, monkeypatch
):
    """A positive IAB source changes the controlled Tnet0 pressure histories."""
    assert NETWORK_PATH.is_file()
    monkeypatch.chdir(tmp_path)

    time_step_s = 0.01
    duration_s = 10.0

    def run_unsteady(workspace_name, iab_k):
        simulation = PTSNETSimulation(
            workspace_name=workspace_name,
            inpfile=str(NETWORK_PATH),
            settings={
                "time_step": time_step_s,
                "duration": duration_s,
                "default_wave_speed": 1200.0,
                "wave_speed_method": "user",
                "warnings_on": False,
                "show_progress": False,
                "save_results": False,
                "friction_model": "unsteady",
                "iab_k": iab_k,
            },
        )
        for name, pipe_name, position in OBSERVATIONS:
            simulation.add_pipe_output(
                name, pipe_name, position, variables=("head",)
            )
        valve_step_indices = np.arange(10, 21)
        valve_times_s = np.nextafter(
            valve_step_indices * time_step_s, np.inf
        )
        simulation.add_curve(
            "case_valve_curve",
            "valve",
            [1.0, 0.8, 0.6, 0.4, 0.2, 0.0],
            [0.067, 0.044, 0.024, 0.011, 0.004, 0.0],
        )
        simulation.assign_curve_to("case_valve_curve", "3")
        simulation.define_valve_settings(
            "3",
            valve_times_s,
            np.linspace(1.0, 0.0, valve_times_s.size),
        )
        simulation.run()
        return {
            name: np.asarray(
                simulation.interior_results[name]["head"], dtype=float
            ).copy()
            for name, _, _ in OBSERVATIONS
        }

    default_iab = run_unsteady("tnet0-iab-default", iab_k=None)
    zero_iab = run_unsteady("tnet0-iab-zero", iab_k=0.0)

    maximum_difference_m = max(
        float(np.max(np.abs(default_iab[name] - zero_iab[name])))
        for name, _, _ in OBSERVATIONS
    )
    assert maximum_difference_m > 1e-8
