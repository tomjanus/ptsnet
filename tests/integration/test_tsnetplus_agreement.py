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
VALVE_CLOSURE_START_S = 0.05
VALVE_CLOSURE_END_S = 0.10
VALVE_SETTINGS = np.linspace(1.0, 0.0, 6)
VALVE_SETTING_TIMES_S = np.arange(5, 11) * TIME_STEP_S
VALVE_CLOSURE_RULE = (
    VALVE_CLOSURE_END_S - VALVE_CLOSURE_START_S,
    VALVE_CLOSURE_START_S,
    0.0,
    1.0,
)

# These are value tolerances after a one-step temporal alignment. PTSNet
# refreshes valve coefficients before applying the next scheduled setting;
# TSNet Plus applies its operation rule at the current update index.
HEAD_RTOL = 0.01
HEAD_ATOL_M = 0.55
FLOW_RTOL = 0.01
FLOW_ATOL_M3_S = 2.5e-5
# Parameter comparisons stop at the 0.14 s final sample so the documented
# one-step phase alignment compares the early valve response, not the terminal
# spike; both packages still use this same duration.
PARAMETER_CASE_DURATION_S = 0.15


def _write_comparison_network(
    path: Path, *, outlet_demand_lps: float = 1.0
) -> Path:
    """Write the shared reservoir–pipe–valve case in EPANET INP format."""
    path.write_text(
        f"""[TITLE]
Optional PTSNet / TSNet Plus friction comparison

[JUNCTIONS]
MID 0 0
JV1 0 0
JV2 0 0
OUT 0 {outlet_demand_lps:g}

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


def _run_ptsnet_case(
    inp_file: Path,
    workspace: str,
    friction_model: str,
    *,
    iab_options: dict[str, float | str] | None = None,
    duration_s: float = DURATION_S,
):
    settings = {
        "time_step": TIME_STEP_S,
        "duration": duration_s,
        "default_wave_speed": WAVE_SPEED_M_S,
        "warnings_on": False,
        "show_progress": False,
        "save_results": False,
        "friction_model": friction_model,
        **(iab_options or {}),
    }
    simulation = PTSNETSimulation(
        workspace_name=workspace,
        inpfile=str(inp_file),
        settings=settings,
    )
    # Give both solvers the same six-point linear closure schedule. Explicit
    # samples avoid PTSNet's convenience helper rounding this short interval
    # to fewer than one setting per time step.
    simulation.define_valve_settings("V1", VALVE_SETTING_TIMES_S, VALVE_SETTINGS)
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


def _run_tsnetplus_case(
    tsnetplus,
    inp_file: Path,
    friction_model: str,
    *,
    iab_options: dict[str, float | str] | None = None,
    duration_s: float = DURATION_S,
):
    model = tsnetplus.network.TransientModel(str(inp_file))
    input_roughness = tuple(pipe.roughness for _, pipe in model.pipes())
    model.set_wavespeed(WAVE_SPEED_M_S)
    model.set_time(duration_s, TIME_STEP_S)
    model.valve_closure(
        "V1",
        list(VALVE_CLOSURE_RULE),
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
        model, results_obj="no", friction=friction_model, **(iab_options or {})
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


def _assert_unsteady_parameter_case_setup(
    ptsnet, tsnet, tsnet_roughness, tsnetplus_viscosity, iab_options, duration_s
):
    """Assert the public solver inputs and selected outputs are matched."""
    assert PTSNET_VISCOSITY == pytest.approx(1.004e-6)
    assert tsnetplus_viscosity == pytest.approx(PTSNET_VISCOSITY)
    assert ptsnet.settings.time_step == pytest.approx(TIME_STEP_S)
    assert tsnet.time_step == pytest.approx(TIME_STEP_S)
    expected_steps = int(round(duration_s / TIME_STEP_S))
    assert ptsnet.settings.duration == pytest.approx(duration_s)
    assert tsnet.simulation_period == pytest.approx(duration_s)
    assert ptsnet.settings.time_steps == expected_steps
    assert ptsnet.time_stamps.shape == (expected_steps,)

    ptsnet_wave_speeds = np.asarray(ptsnet.ss["pipe"].wave_speed, dtype=float)
    tsnet_wave_speeds = np.asarray(
        [pipe.wavev for _, pipe in tsnet.pipes()], dtype=float
    )
    np.testing.assert_allclose(ptsnet_wave_speeds, WAVE_SPEED_M_S, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(tsnet_wave_speeds, WAVE_SPEED_M_S, rtol=0.0, atol=1e-10)

    ptsnet_pipe_names = tuple(ptsnet.wn.pipe_name_list)
    ptsnet_roughness = tuple(
        ptsnet.wn.get_link(name).roughness for name in ptsnet_pipe_names
    )
    np.testing.assert_allclose(ptsnet_roughness, ROUGHNESS_M, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(tsnet_roughness, ROUGHNESS_M, rtol=0.0, atol=1e-12)

    assert ptsnet.settings.iab_normalization == iab_options.get(
        "iab_normalization", "friction-factor"
    )
    expected_k = iab_options.get("iab_k")
    if expected_k is None:
        assert ptsnet.settings.iab_k is None
    else:
        assert ptsnet.settings.iab_k == pytest.approx(expected_k)
    assert ptsnet.settings.iab_laminar_c_star == pytest.approx(
        iab_options.get("iab_laminar_c_star", 0.00476)
    )

    # Both APIs receive the same six-point linear 100%-to-0% closure from
    # 0.05 s through 0.10 s. PTSNet stores these settings and TSNet Plus
    # exposes the resulting public valve operation rule.
    np.testing.assert_allclose(
        np.diff(VALVE_SETTING_TIMES_S), TIME_STEP_S, rtol=0.0, atol=1e-14
    )
    assert VALVE_SETTING_TIMES_S[0] == pytest.approx(0.05)
    assert VALVE_SETTING_TIMES_S[-1] == pytest.approx(0.10)
    assert VALVE_SETTINGS[0] == pytest.approx(1.0)
    assert VALVE_SETTINGS[-1] == pytest.approx(0.0)
    np.testing.assert_allclose(
        ptsnet.element_settings["valve"].values, VALVE_SETTINGS, rtol=0.0, atol=1e-14
    )
    tsnet_times = np.arange(len(tsnet.get_link("V1").operation_rule)) * TIME_STEP_S
    expected_tsnet_schedule = np.interp(
        tsnet_times, VALVE_SETTING_TIMES_S, VALVE_SETTINGS, left=1.0, right=0.0
    )
    np.testing.assert_allclose(
        tsnet.get_link("V1").operation_rule,
        expected_tsnet_schedule,
        rtol=0.0,
        atol=1e-14,
    )

    # Both observation APIs describe the same physical station: MID is P1's
    # downstream node, requested in PTSNet at the P1 fraction endpoint.
    request = ptsnet.pipe_output_requests[0]
    assert (request.pipe_name, request.position) == ("P1", 1.0)
    assert ptsnet.wn.get_link("P1").end_node_name == "MID"
    assert tsnet.get_link("P1").end_node_name == "MID"


def _assert_parameter_case_histories(ptsnet, tsnet):
    """Compare all captured histories using explicit units/tolerances."""
    pts_interior = ptsnet.interior_results["interior"]
    ts_interior = tsnet.get_node("MID")
    _assert_histories_agree(
        pts_interior["head"], ts_interior._head, rtol=HEAD_RTOL, atol=HEAD_ATOL_M
    )
    _assert_histories_agree(
        pts_interior["flowrate"],
        tsnet.get_link("P1").end_node_flowrate,
        rtol=FLOW_RTOL,
        atol=FLOW_ATOL_M3_S,
    )
    for node_name in ("RES", "JV1", "JV2", "OUT"):
        _assert_histories_agree(
            ptsnet.results["node"].head[node_name],
            tsnet.get_node(node_name)._head,
            rtol=HEAD_RTOL,
            atol=HEAD_ATOL_M,
        )
    for pipe_name in ("P2", "P3"):
        _assert_histories_agree(
            ptsnet.results["pipe.end"].flowrate[pipe_name],
            tsnet.get_link(pipe_name).end_node_flowrate,
            rtol=FLOW_RTOL,
            atol=FLOW_ATOL_M3_S,
        )


@pytest.mark.parametrize(
    "case_name,iab_options",
    (
        pytest.param(
            "friction-factor",
            {"iab_normalization": "friction-factor"},
            id="explicit-friction-factor",
        ),
        pytest.param(
            "momentum-source",
            {"iab_normalization": "momentum-source"},
            id="momentum-source-prefactor",
        ),
        # Exercise the constant-k API option; this is not a fitted coefficient.
        pytest.param("constant-k", {"iab_k": 0.015}, id="constant-k-override"),
    ),
)
def test_active_unsteady_parameter_cases_agree_with_tsnetplus(
    case_name, iab_options, tmp_path, monkeypatch, tsnetplus_api
):
    """Cross-solver checks verify implementation agreement, not physical truth."""
    tsnetplus, tsnetplus_viscosity = tsnetplus_api
    inp_file = _write_comparison_network(
        tmp_path / f"reservoir-pipe-valve-{case_name}.inp"
    )
    monkeypatch.chdir(tmp_path)
    ptsnet = _run_ptsnet_case(
        inp_file, f"ptsnet-{case_name}", "unsteady",
        iab_options=iab_options, duration_s=PARAMETER_CASE_DURATION_S,
    )
    tsnet, tsnet_roughness = _run_tsnetplus_case(
        tsnetplus, inp_file, "unsteady", iab_options=iab_options,
        duration_s=PARAMETER_CASE_DURATION_S,
    )

    _assert_unsteady_parameter_case_setup(
        ptsnet, tsnet, tsnet_roughness, tsnetplus_viscosity, iab_options,
        PARAMETER_CASE_DURATION_S,
    )
    _assert_parameter_case_histories(ptsnet, tsnet)


def test_laminar_c_star_alternative_agrees_with_tsnetplus(
    tmp_path, monkeypatch, tsnetplus_api
):
    """Exercise alternate C* only after confirming the shared flow is laminar."""
    tsnetplus, tsnetplus_viscosity = tsnetplus_api
    laminar_demand_lps = 0.05
    inp_file = _write_comparison_network(
        tmp_path / "reservoir-pipe-valve-laminar.inp",
        outlet_demand_lps=laminar_demand_lps,
    )
    monkeypatch.chdir(tmp_path)
    iab_options = {"iab_laminar_c_star": 0.000476}
    ptsnet = _run_ptsnet_case(
        inp_file, "ptsnet-unsteady-laminar-cstar", "unsteady",
        iab_options=iab_options, duration_s=PARAMETER_CASE_DURATION_S,
    )
    tsnet, tsnet_roughness = _run_tsnetplus_case(
        tsnetplus, inp_file, "unsteady", iab_options=iab_options,
        duration_s=PARAMETER_CASE_DURATION_S,
    )

    _assert_unsteady_parameter_case_setup(
        ptsnet, tsnet, tsnet_roughness, tsnetplus_viscosity, iab_options,
        PARAMETER_CASE_DURATION_S,
    )
    pipe_diameter_m = 0.1
    pts_flow = ptsnet.interior_results["interior"]["flowrate"][0]
    ts_flow = tsnet.get_link("P1").end_node_flowrate[0]
    area_m2 = np.pi * pipe_diameter_m**2 / 4.0
    pts_reynolds = abs(pts_flow) / area_m2 * pipe_diameter_m / PTSNET_VISCOSITY
    ts_reynolds = abs(ts_flow) / area_m2 * pipe_diameter_m / tsnetplus_viscosity
    assert pts_reynolds < 2000.0
    assert ts_reynolds < 2000.0
    _assert_parameter_case_histories(ptsnet, tsnet)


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
    ptsnet = _run_ptsnet_case(inp_file, f"ptsnet-{friction_model}", friction_model)
    tsnet, tsnet_roughness = _run_tsnetplus_case(tsnetplus, inp_file, friction_model)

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
