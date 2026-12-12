"""Optional code-to-code comparison with the TSNet Plus source checkout.

This regression comparison checks two software implementations on one
deterministic case. It does not establish experimental or physical validation.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from ptsnet.simulation.friction import KINEMATIC_VISCOSITY as PTSNET_VISCOSITY
from ptsnet.simulation.sim import PTSNETSimulation


FRICTION_MODELS = ("steady", "quasi-steady", "unsteady")
TIME_STEP_S = 0.01
DURATION_S = 0.16
WAVE_SPEED_M_S = 1000.0
ROUGHNESS_M = 0.0001
VALVE_SETTINGS = np.linspace(1.0, 0.0, 6)
VALVE_SETTING_TIMES_S = np.arange(5, 11) * TIME_STEP_S

# These are value tolerances after a one-step temporal alignment. PTSNet
# refreshes valve coefficients before applying the next scheduled setting;
# TSNet Plus applies its operation rule at the current update index.
HEAD_RTOL = 0.01
HEAD_ATOL_M = 0.55
FLOW_RTOL = 0.01
FLOW_ATOL_M3_S = 2.5e-5


def _write_comparison_network(path: Path) -> Path:
    """Write the shared reservoir–pipe–valve case in EPANET INP format."""
    path.write_text(
        """[TITLE]
Optional PTSNet / TSNet Plus friction comparison

[JUNCTIONS]
MID 0 0
JV1 0 0
JV2 0 0
OUT 0 1

[RESERVOIRS]
RES 100

[PIPES]
P1 RES MID 50 100 0.1 0 OPEN
P2 MID JV1 50 100 0.1 0 OPEN
P3 JV2 OUT 50 100 0.1 0 OPEN

[VALVES]
V1 JV1 JV2 100 TCV 1 0

[OPTIONS]
UNITS LPS
HEADLOSS D-W
SPECIFIC GRAVITY 1
VISCOSITY 1

[END]
""",
        encoding="utf-8",
    )
    return path


def _run_ptsnet_case(inp_file: Path, workspace: str, friction_model: str):
    simulation = PTSNETSimulation(
        workspace_name=workspace,
        inpfile=str(inp_file),
        settings={
            "time_step": TIME_STEP_S,
            "duration": DURATION_S,
            "default_wave_speed": WAVE_SPEED_M_S,
            "warnings_on": False,
            "show_progress": False,
            "save_results": False,
            "friction_model": friction_model,
        },
    )
    # Give both solvers the same six-point linear closure schedule. Explicit
    # samples avoid PTSNet's convenience helper rounding this short interval
    # to fewer than one setting per time step.
    simulation.define_valve_settings(
        "V1", VALVE_SETTING_TIMES_S, VALVE_SETTINGS
    )
    # MID is an interior pipeline station represented by the end of P1 in both
    # solvers. PTSNet's pipe-point output API records this station directly.
    simulation.add_pipe_output(
        "interior",
        "P1",
        1.0,
        variables=("head", "flowrate"),
    )
    simulation.run()
    return simulation


def _run_tsnetplus_case(tsnetplus, inp_file: Path, friction_model: str):
    model = tsnetplus.network.TransientModel(str(inp_file))
    input_roughness = tuple(pipe.roughness for _, pipe in model.pipes())
    model.set_wavespeed(WAVE_SPEED_M_S)
    model.set_time(DURATION_S, TIME_STEP_S)
    model.valve_closure(
        "V1",
        [0.05, 0.05, 0.0, 1.0],
        curve=[
            (100.0, 0.067),
            (80.0, 0.044),
            (60.0, 0.024),
            (40.0, 0.011),
            (20.0, 0.004),
            (0.0, 0.0),
        ],
    )
    model = tsnetplus.simulation.initialize(model, 0.0, "DD")
    result = tsnetplus.simulation.MOCSimulator(
        model, results_obj="no", friction=friction_model
    )
    return result, input_roughness


@pytest.fixture(scope="module")
def tsnetplus_api():
    """Load optional TSNet Plus here so missing support skips collected cases."""
    tsnetplus = pytest.importorskip(
        "tsnetplus",
        reason=(
            "TSNet Plus is an optional test-only dependency; add its source "
            "checkout to PYTHONPATH to run cross-solver comparisons"
        ),
    )
    constants = import_module("tsnetplus.kernels.constants")
    return tsnetplus, constants.KINEMATIC_VISCOSITY


def _assert_histories_agree(ptsnet_history, tsnetplus_history, *, rtol, atol):
    """Check finite, matched-length histories with a one-step phase tolerance."""
    ptsnet_history = np.asarray(ptsnet_history, dtype=float)
    tsnetplus_history = np.asarray(tsnetplus_history, dtype=float)
    assert ptsnet_history.shape == tsnetplus_history.shape
    assert np.isfinite(ptsnet_history).all()
    assert np.isfinite(tsnetplus_history).all()

    # The initial steady state is compared at the same sample. Subsequent
    # samples allow the one-step valve-update ordering difference noted above.
    np.testing.assert_allclose(
        ptsnet_history[0],
        tsnetplus_history[0],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        ptsnet_history[:-1],
        tsnetplus_history[1:],
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize("friction_model", FRICTION_MODELS)
def test_friction_histories_agree_with_tsnetplus(
    friction_model, tmp_path, monkeypatch, tsnetplus_api
):
    """Compare matched histories; solver agreement is not physical validation."""
    tsnetplus, tsnetplus_viscosity = tsnetplus_api
    assert PTSNET_VISCOSITY == pytest.approx(1.004e-6)
    assert tsnetplus_viscosity == pytest.approx(PTSNET_VISCOSITY)

    inp_file = _write_comparison_network(tmp_path / "reservoir-pipe-valve.inp")
    monkeypatch.chdir(tmp_path)
    ptsnet = _run_ptsnet_case(
        inp_file, f"ptsnet-{friction_model}", friction_model
    )
    tsnet, tsnet_roughness = _run_tsnetplus_case(
        tsnetplus, inp_file, friction_model
    )

    assert ptsnet.settings.time_step == pytest.approx(TIME_STEP_S)
    assert tsnet.time_step == pytest.approx(TIME_STEP_S)
    np.testing.assert_allclose(
        [pipe.wavev for _, pipe in tsnet.pipes()],
        WAVE_SPEED_M_S,
        rtol=0.0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        ptsnet.wn.get_link("P1").roughness,
        ROUGHNESS_M,
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        tsnet_roughness,
        ROUGHNESS_M,
        rtol=0.0,
        atol=1e-12,
    )

    pts_interior = ptsnet.interior_results["interior"]
    ts_interior = tsnet.get_node("MID")
    _assert_histories_agree(
        pts_interior["head"],
        ts_interior._head,
        rtol=HEAD_RTOL,
        atol=HEAD_ATOL_M,
    )
    _assert_histories_agree(
        pts_interior["flowrate"],
        tsnet.get_link("P1").end_node_flowrate,
        rtol=FLOW_RTOL,
        atol=FLOW_ATOL_M3_S,
    )

    # Include the upstream reservoir, valve-side junctions, and outlet
    # boundary in the head comparison.
    for node_name in ("RES", "JV1", "JV2", "OUT"):
        _assert_histories_agree(
            ptsnet.results["node"].head[node_name],
            tsnet.get_node(node_name)._head,
            rtol=HEAD_RTOL,
            atol=HEAD_ATOL_M,
        )

    # Flow at the valve-side and outlet boundaries complements the interior
    # pipe-station flow history above.
    for pipe_name in ("P2", "P3"):
        _assert_histories_agree(
            ptsnet.results["pipe.end"].flowrate[pipe_name],
            tsnet.get_link(pipe_name).end_node_flowrate,
            rtol=FLOW_RTOL,
            atol=FLOW_ATOL_M3_S,
        )
