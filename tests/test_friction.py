import numpy as np
import pytest


ZERO_FLOW_DARCY_NETWORK = """\
[TITLE]
Zero-flow Darcy roughness test
[JUNCTIONS]
 J1 0 0
[RESERVOIRS]
 R1 100
[PIPES]
 P1 R1 J1 100 4 0.1 0 OPEN
[TIMES]
 Duration 0
 Hydraulic Timestep 1:00
 Quality Timestep 0:05
 Pattern Timestep 1:00
 Pattern Start 0:00
 Report Timestep 1:00
 Report Start 0:00
[OPTIONS]
 Units GPM
 Headloss D-W
 Viscosity 1.004
[END]
"""


def test_darcy_factor_matches_epanet_reference_across_regimes():
    from ptsnet.simulation.friction import (
        _darcy_friction_factor_scalar,
        darcy_friction_factor,
    )

    reynolds = np.array([1000.0, 2000.0, 2500.0, 3000.0, 3999.0, 4000.0, 100000.0])
    expected = np.array(
        [
            0.064,
            0.032,
            0.02930320428307273,
            0.033616497713860855,
            0.04169849228833686,
            0.04169543550800142,
            0.02234241216395183,
        ]
    )

    np.testing.assert_allclose(
        darcy_friction_factor(reynolds, relative_roughness=0.001),
        expected,
        rtol=2e-13,
        atol=0.0,
    )
    compiled_factors = np.array(
        [_darcy_friction_factor_scalar(re, 0.001) for re in reynolds]
    )
    np.testing.assert_allclose(compiled_factors, expected, rtol=2e-13, atol=0.0)


def test_darcy_factor_uses_input_relative_roughness_in_turbulent_regime():
    from ptsnet.simulation.friction import darcy_friction_factor

    assert darcy_friction_factor(100000.0, 0.0002) == pytest.approx(
        0.018994752724681867,
        rel=2e-13,
    )


def test_zero_reynolds_has_zero_drag_and_reversed_flows_have_equal_resistance():
    from ptsnet.simulation.friction import darcy_friction_factor, quasi_steady_resistance

    assert darcy_friction_factor(0.0, 0.001) == 0.0
    resistance = quasi_steady_resistance(
        flowrate=np.array([0.01, -0.01, 0.0]),
        diameter=np.full(3, 0.1),
        area=np.full(3, np.pi * 0.1**2 / 4.0),
        dx=np.full(3, 10.0),
        relative_roughness=np.full(3, 0.001),
    )
    assert resistance[0] == pytest.approx(resistance[1])
    assert resistance[2] == 0.0


def test_initial_relative_roughness_calibrates_to_existing_factor():
    from ptsnet.simulation.friction import calibrate_relative_roughness

    relative_roughness = calibrate_relative_roughness(
        initial_friction_factor=0.018994752724681867,
        reynolds=100000.0,
        diameter=0.5,
        input_roughness=0.0001,
    )

    assert relative_roughness == pytest.approx(0.0002, rel=1e-10)


def test_transitional_calibration_and_unidentifiable_fallbacks():
    from ptsnet.simulation.friction import (
        calibrate_relative_roughness,
        darcy_friction_factor,
    )

    transitional_factor = darcy_friction_factor(3000.0, 0.0005)
    assert calibrate_relative_roughness(
        initial_friction_factor=transitional_factor,
        reynolds=3000.0,
        diameter=0.5,
        input_roughness=None,
    ) == pytest.approx(0.0005, rel=1e-10)

    input_roughness = 0.0001
    assert calibrate_relative_roughness(
        initial_friction_factor=0.01,
        reynolds=100000.0,
        diameter=0.5,
        input_roughness=input_roughness,
    ) == pytest.approx(input_roughness / 0.5)


def test_laminar_and_zero_flow_use_input_roughness_or_smooth_pipe_assumption():
    from ptsnet.simulation.friction import calibrate_relative_roughness

    assert calibrate_relative_roughness(
        initial_friction_factor=0.032,
        reynolds=2000.0,
        diameter=0.5,
        input_roughness=0.0001,
    ) == pytest.approx(0.0002)
    assert calibrate_relative_roughness(
        initial_friction_factor=0.035,
        reynolds=0.0,
        diameter=0.5,
        input_roughness=None,
    ) == 0.0


def test_zero_flow_pipe_keeps_fixed_factor_and_uses_input_darcy_roughness(tmp_path):
    from ptsnet.simulation.constants import DEFAULT_FFACTOR
    from ptsnet.simulation.init import get_initial_conditions

    input_file = tmp_path / "zero-flow-darcy.inp"
    input_file.write_text(ZERO_FLOW_DARCY_NETWORK, encoding="utf-8")
    with pytest.warns(UserWarning, match="Changing the headloss formula"):
        initial_conditions = get_initial_conditions(
            str(input_file),
            friction_model="quasi-steady",
        )

    pipe = initial_conditions["pipe"]
    assert pipe.ffactor[0] == DEFAULT_FFACTOR == 0.035
    assert pipe.roughness[0] == pytest.approx(0.00003048)
    assert pipe.relative_roughness[0] == pytest.approx(
        pipe.roughness[0] / pipe.diameter[0]
    )


def test_zero_flow_without_darcy_roughness_uses_smooth_fallback(tmp_path):
    from ptsnet.simulation.constants import DEFAULT_FFACTOR
    from ptsnet.simulation.init import get_initial_conditions

    input_file = tmp_path / "zero-flow-smooth.inp"
    input_file.write_text(
        ZERO_FLOW_DARCY_NETWORK.replace("100 4 0.1 0 OPEN", "100 4 140 0 OPEN")
        .replace("Headloss D-W", "Headloss H-W"),
        encoding="utf-8",
    )
    initial_conditions = get_initial_conditions(
        str(input_file),
        friction_model="quasi-steady",
    )

    pipe = initial_conditions["pipe"]
    assert pipe.ffactor[0] == DEFAULT_FFACTOR == 0.035
    assert pipe.roughness[0] == 0.0
    assert pipe.relative_roughness[0] == 0.0


def test_steady_friction_remains_default_and_invalid_model_is_rejected():
    from ptsnet.simulation.sim import PTSNETSettings

    assert PTSNETSettings().friction_model == "steady"
    assert PTSNETSettings(friction_model="quasi-steady").friction_model == "quasi-steady"
    with pytest.raises(ValueError, match="friction_model"):
        PTSNETSettings(friction_model="unsupported")
    settings = PTSNETSettings()
    with pytest.raises(ValueError, match="friction_model"):
        settings.friction_model = "unsupported"


def test_compiled_and_python_quasi_steady_kernels_agree_with_dynamic_resistance():
    from ptsnet.parallel.worker import run_interior_step_quasi_steady as compiled_step
    from ptsnet.simulation._sfuncs import run_interior_step_quasi_steady as python_step
    from ptsnet.simulation.friction import quasi_steady_resistance

    flow = np.array([0.0, 0.01, -0.005, 0.0])
    diameter = np.full(4, 0.1)
    area = np.full(4, np.pi * 0.1**2 / 4.0)
    resistance = quasi_steady_resistance(
        flow,
        diameter,
        area,
        np.full(4, 10.0),
        np.full(4, 0.001),
    )
    initial_head = np.array([100.0, 99.0, 98.0, 97.0])
    initial_flow = flow.copy()
    wave_resistance = np.full(4, 100.0)
    has_characteristic = np.ones(4, dtype=np.int64)

    def run(kernel):
        next_flow = np.zeros(4)
        next_head = np.zeros(4)
        cp = np.zeros(4)
        bp = np.zeros(4)
        cm = np.zeros(4)
        bm = np.zeros(4)
        kernel(
            initial_flow.copy(),
            initial_head.copy(),
            next_flow,
            next_head,
            wave_resistance.copy(),
            resistance.copy(),
            cp,
            bp,
            cm,
            bm,
            has_characteristic,
            has_characteristic,
        )
        return next_flow, next_head, cp, bp, cm, bm

    compiled_results = run(compiled_step)
    python_results = run(python_step)
    for compiled, python in zip(compiled_results, python_results):
        np.testing.assert_allclose(compiled, python, rtol=1e-13, atol=1e-13)


def test_quasi_steady_simulation_preserves_initial_then_updates_resistance(
    tmp_path,
    monkeypatch,
):
    from pathlib import Path

    from ptsnet.simulation.sim import PTSNETSimulation

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    simulation = PTSNETSimulation(
        workspace_name="quasi-steady-step-test",
        inpfile=str(root / "ptsnet" / "examples" / "TNET3.inp"),
        settings={
            "time_step": 0.01,
            "duration": 0.06,
            "default_wave_speed": 1000,
            "warnings_on": False,
            "show_progress": False,
            "save_results": False,
            "friction_model": "quasi-steady",
        },
    )
    simulation.define_valve_operation(
        "VALVE-179",
        initial_setting=1.0,
        final_setting=0.0,
        start_time=0.01,
        end_time=0.04,
    )
    simulation.initialize()
    initial_resistance = simulation.worker.point_properties.R.copy()

    simulation.run_step()
    np.testing.assert_array_equal(
        simulation.worker.point_properties.R,
        initial_resistance,
    )
    simulation.run_step()
    assert np.any(simulation.worker.point_properties.R != initial_resistance)
    simulation.run()
    assert np.all(np.isfinite(simulation.worker.mem_pool_points.flowrate))
