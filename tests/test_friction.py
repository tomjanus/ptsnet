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
    from ptsnet.simulation.friction import (
        darcy_friction_factor,
        quasi_steady_resistance,
    )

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


def test_quasi_steady_resistance_matches_moc_equation():
    from ptsnet.simulation.friction import quasi_steady_resistance

    diameter = 0.1004
    area = np.pi * diameter**2 / 4.0
    resistance = quasi_steady_resistance(
        flowrate=np.array([area]),
        diameter=np.array([diameter]),
        area=np.array([area]),
        dx=np.array([10.0]),
        relative_roughness=np.array([0.001]),
    )
    expected_factor = 0.02234241216395183
    expected_resistance = expected_factor * 10.0 / (2.0 * 9.807 * diameter * area**2)

    assert resistance[0] == pytest.approx(expected_resistance, rel=2e-13)


def test_quasi_steady_damping_has_finite_laminar_limit_through_reversal():
    from ptsnet.simulation.friction import (
        quasi_steady_damping_coefficient,
        quasi_steady_resistance,
    )

    diameter = 0.1
    area = np.pi * diameter**2 / 4.0
    dx = 10.0
    flowrate = np.array([-1e-12, 0.0, 1e-12, 0.0, -1e-12, 1e-12])
    damping = quasi_steady_damping_coefficient(
        flowrate,
        np.full(flowrate.shape, diameter),
        np.full(flowrate.shape, area),
        np.full(flowrate.shape, dx),
        np.full(flowrate.shape, 0.001),
    )
    laminar_limit = 32.0 * 1.004e-6 * dx / (9.807 * diameter**2 * area)

    assert np.all(np.isfinite(damping))
    np.testing.assert_allclose(damping, laminar_limit, rtol=1e-14, atol=0.0)
    friction_head = damping * flowrate
    assert friction_head[1] == 0.0
    assert friction_head[0] < 0.0
    assert friction_head[2] > 0.0
    np.testing.assert_allclose(
        np.abs(friction_head[[0, 4]]), np.abs(friction_head[[2, 5]])
    )

    tiny_flow = np.array([-1e-320, 0.0, 1e-320])
    tiny_diameter = np.full(3, diameter)
    tiny_area = np.full(3, area)
    tiny_dx = np.full(3, dx)
    tiny_roughness = np.full(3, 0.001)
    assert np.all(
        np.isfinite(
            quasi_steady_damping_coefficient(
                tiny_flow, tiny_diameter, tiny_area, tiny_dx, tiny_roughness
            )
        )
    )
    tiny_resistance = quasi_steady_resistance(
        tiny_flow, tiny_diameter, tiny_area, tiny_dx, tiny_roughness
    )
    assert np.all(np.isfinite(tiny_resistance))
    assert tiny_resistance[1] == 0.0


def test_quasi_steady_kernels_use_finite_zero_flow_damping():
    from ptsnet.parallel.worker import (
        run_interior_step_quasi_steady as worker_step,
    )
    from ptsnet.simulation.funcs import (
        run_interior_step_quasi_steady as compiled_step,
    )
    from ptsnet.simulation._sfuncs import (
        run_interior_step_quasi_steady as python_step,
    )
    from ptsnet.simulation.friction import quasi_steady_damping_coefficient

    assert worker_step is compiled_step
    flow = np.array([0.0, 1e-12, 0.0, -1e-12])
    damping = quasi_steady_damping_coefficient(
        flow,
        np.full(flow.shape, 0.1),
        np.full(flow.shape, np.pi * 0.1**2 / 4.0),
        np.full(flow.shape, 10.0),
        np.full(flow.shape, 0.001),
    )
    has_characteristic = np.ones(flow.shape, dtype=np.int64)
    expected_plus = 100.0 + damping[:-2]
    expected_minus = 100.0 + damping[2:]
    results = []

    for kernel in (python_step, compiled_step):
        next_flow = np.zeros(flow.shape)
        next_head = np.zeros(flow.shape)
        cp = np.zeros(flow.shape)
        bp = np.zeros(flow.shape)
        cm = np.zeros(flow.shape)
        bm = np.zeros(flow.shape)
        kernel(
            flow.copy(),
            np.full(flow.shape, 100.0),
            next_flow,
            next_head,
            np.full(flow.shape, 100.0),
            np.zeros(flow.shape),
            cp,
            bp,
            cm,
            bm,
            has_characteristic,
            has_characteristic,
            damping,
        )
        assert np.all(np.isfinite(next_flow))
        assert np.all(np.isfinite(next_head))
        np.testing.assert_allclose(bp[1:-1], expected_plus, rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(bm[1:-1], expected_minus, rtol=1e-14, atol=0.0)
        results.append((next_flow, next_head, cp, bp, cm, bm))

    for compiled, python in zip(*results):
        np.testing.assert_allclose(compiled, python, rtol=1e-14, atol=0.0)


def test_initial_relative_roughness_calibrates_to_existing_factor():
    from ptsnet.simulation.friction import calibrate_relative_roughness

    relative_roughness = calibrate_relative_roughness(
        initial_friction_factor=0.018994752724681867,
        reynolds=100000.0,
        diameter=0.5,
        input_roughness=0.0001,
    )

    assert relative_roughness == pytest.approx(0.0002, rel=1e-10)


def test_transitional_calibration_matches_epanet_oracle_and_fallbacks():
    from ptsnet.simulation.friction import calibrate_relative_roughness

    assert calibrate_relative_roughness(
        initial_friction_factor=0.033616497713860855,
        reynolds=3000.0,
        diameter=0.5,
        input_roughness=None,
    ) == pytest.approx(0.001, rel=1e-10)

    # No admissible epsilon/D reproduces f0=0.01 at Re=1e5 (the smooth-pipe
    # factor already exceeds it): the closest attainable endpoint, 0, is
    # returned instead of silently falling back to the input roughness.
    assert calibrate_relative_roughness(
        initial_friction_factor=0.01,
        reynolds=100000.0,
        diameter=0.5,
        input_roughness=0.0001,
    ) == 0.0
    # Symmetrically, a factor above the epsilon/D=1 value (~0.77 at this
    # Reynolds number) clamps to 1.
    assert calibrate_relative_roughness(
        initial_friction_factor=0.9,
        reynolds=100000.0,
        diameter=0.5,
        input_roughness=0.0001,
    ) == 1.0


def test_laminar_and_zero_flow_use_input_roughness_or_smooth_pipe_assumption():
    from ptsnet.simulation.friction import calibrate_relative_roughness

    assert calibrate_relative_roughness(
        initial_friction_factor=0.032,
        reynolds=2000.0,
        diameter=0.5,
        input_roughness=0.0001,
    ) == pytest.approx(0.0002)
    assert (
        calibrate_relative_roughness(
            initial_friction_factor=0.035,
            reynolds=0.0,
            diameter=0.5,
            input_roughness=None,
        )
        == 0.0
    )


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


def test_steady_initial_conditions_omit_friction_only_pipe_state(tmp_path):
    from ptsnet.simulation.init import get_initial_conditions

    input_file = tmp_path / "steady-friction-schema.inp"
    input_file.write_text(ZERO_FLOW_DARCY_NETWORK, encoding="utf-8")
    with pytest.warns(UserWarning, match="Changing the headloss formula"):
        initial_conditions = get_initial_conditions(str(input_file))

    assert not hasattr(initial_conditions["pipe"], "roughness")
    assert not hasattr(initial_conditions["pipe"], "relative_roughness")


def test_zero_flow_without_darcy_roughness_uses_smooth_fallback(tmp_path):
    from ptsnet.simulation.constants import DEFAULT_FFACTOR
    from ptsnet.simulation.init import get_initial_conditions

    input_file = tmp_path / "zero-flow-smooth.inp"
    input_file.write_text(
        ZERO_FLOW_DARCY_NETWORK.replace("100 4 0.1 0 OPEN", "100 4 140 0 OPEN").replace(
            "Headloss D-W", "Headloss H-W"
        ),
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
    assert (
        PTSNETSettings(friction_model="quasi-steady").friction_model == "quasi-steady"
    )
    assert PTSNETSettings(friction_model="unsteady").friction_model == "unsteady"
    with pytest.raises(ValueError, match="friction_model"):
        PTSNETSettings(friction_model="unsupported")
    settings = PTSNETSettings()
    with pytest.raises(ValueError, match="friction_model"):
        settings.friction_model = "unsupported"


def test_simulation_rejects_post_construction_friction_model_changes(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from ptsnet.simulation.sim import PTSNETSimulation

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    simulation = PTSNETSimulation(
        workspace_name="friction-model-lifecycle-test",
        inpfile=str(root / "ptsnet" / "examples" / "TNET3.inp"),
        settings={
            "time_step": 0.01,
            "duration": 0.02,
            "default_wave_speed": 1000,
            "warnings_on": False,
            "show_progress": False,
            "save_results": False,
            "friction_model": "quasi-steady",
        },
    )

    with pytest.raises(ValueError, match="construct a new simulation"):
        simulation.settings.friction_model = "unsteady"
    with pytest.raises(ValueError, match="friction_model"):
        simulation.settings.friction_model = "unsupported"

    simulation.initialize()
    assert simulation.settings.friction_model == "quasi-steady"
    assert simulation.worker.friction_model == "quasi-steady"
    assert hasattr(simulation.worker.point_properties, "relative_roughness")


def test_load_restores_saved_friction_model(tmp_path, monkeypatch):
    from pathlib import Path

    import ptsnet.simulation.sim as sim_module
    from ptsnet.simulation.sim import PTSNETSimulation

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    simulation = PTSNETSimulation(
        workspace_name="friction-model-load-test",
        inpfile=str(root / "ptsnet" / "examples" / "TNET3.inp"),
        settings={
            "time_step": 0.01,
            "duration": 0.02,
            "default_wave_speed": 1000,
            "warnings_on": False,
            "show_progress": False,
            "save_results": False,
            "friction_model": "steady",
        },
    )

    saved_model = {"value": "quasi-steady"}

    class FakeStorage:
        def __init__(self, *args, **kwargs):
            pass

        def load_data(self, name):
            if name == "settings":
                return {
                    "friction_model": saved_model["value"],
                    "save_results": False,
                }
            if name == "inpfile":
                return str(root / "ptsnet" / "examples" / "TNET3.inp")
            raise AssertionError(f"unexpected stored value {name!r}")

    class FakeProfiler:
        def __init__(self, *args, **kwargs):
            pass

        def summarize_step_times(self):
            pass

    class FakeInitializer:
        def __init__(self, *args, **kwargs):
            self.friction_model = kwargs["friction_model"]

    monkeypatch.setattr(sim_module, "StorageManager", FakeStorage)
    monkeypatch.setattr(sim_module, "Profiler", FakeProfiler)
    monkeypatch.setattr(sim_module, "Initializer", FakeInitializer)

    simulation.load("friction-model-load-test")

    assert simulation.settings.friction_model == "quasi-steady"
    assert simulation.initializer.friction_model == "quasi-steady"
    with pytest.raises(ValueError, match="construct a new simulation"):
        simulation.settings.friction_model = "unsteady"

    saved_model["value"] = "unsupported"
    with pytest.raises(ValueError, match="friction_model"):
        simulation.load("friction-model-load-test")


def test_steady_worker_omits_friction_only_point_state(tmp_path, monkeypatch):
    from pathlib import Path

    from ptsnet.simulation.sim import PTSNETSimulation

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    simulation = PTSNETSimulation(
        workspace_name="steady-friction-schema-test",
        inpfile=str(root / "ptsnet" / "examples" / "TNET3.inp"),
        settings={
            "time_step": 0.01,
            "duration": 0.02,
            "default_wave_speed": 1000,
            "warnings_on": False,
            "show_progress": False,
            "save_results": False,
        },
    )
    simulation.initialize()

    assert simulation.settings.friction_model == "steady"
    assert not hasattr(simulation.worker.point_properties, "diameter")
    assert not hasattr(simulation.worker.point_properties, "relative_roughness")


def test_iab_gradient_uses_local_acceleration_stencils_and_vardy_coefficient():
    from ptsnet.simulation.friction import (
        iab_friction_gradient,
        vardy_shear_decay_coefficient,
    )

    velocity = np.array([1.0, 3.0, 5.0, -2.0, -4.0])
    previous_velocity = np.array([1.0, 2.0, 3.0, -1.0, -4.0])
    diameter = np.full(5, 0.1)
    wave_speed = np.full(5, 1000.0)
    dx = np.full(5, 2.0)
    point_indices = np.arange(5)
    pipe_indices = np.array([0, 0, 0, 1, 1])
    dt = 0.5

    coefficient = vardy_shear_decay_coefficient(1000.0)
    assert coefficient == pytest.approx(0.00476)
    turbulent_reynolds = 100000.0
    expected_turbulent = 7.41 / turbulent_reynolds ** np.log10(
        14.3 / turbulent_reynolds**0.05
    )
    assert vardy_shear_decay_coefficient(turbulent_reynolds) == pytest.approx(
        expected_turbulent
    )

    # Point 1 uses the centered stencil within pipe 0. Point 3 is at the
    # beginning of pipe 1 and must not differentiate across the pipe boundary.
    gradients = iab_friction_gradient(
        velocity,
        previous_velocity,
        diameter,
        wave_speed,
        dx,
        dt,
        point_indices,
        pipe_indices,
        first_step=False,
    )
    coefficient_at_point_1 = vardy_shear_decay_coefficient(
        abs(velocity[1]) * diameter[1] / 1.004e-6
    )
    expected_point_1 = (
        np.sqrt(coefficient_at_point_1)
        / (4.0 * 9.807)
        * ((3.0 - 2.0) / dt - 1000.0 * abs((5.0 - 1.0) / (2.0 * dx[1])))
    )
    np.testing.assert_allclose(gradients[1], expected_point_1, rtol=1e-13)

    coefficient_at_point_3 = vardy_shear_decay_coefficient(
        abs(velocity[3]) * diameter[3] / 1.004e-6
    )
    expected_point_3 = (
        np.sqrt(coefficient_at_point_3)
        / (4.0 * 9.807)
        * ((-2.0 + 1.0) / dt - 1000.0 * -1.0 * abs((-4.0 - -2.0) / dx[3]))
    )
    np.testing.assert_allclose(gradients[3], expected_point_3, rtol=1e-13)

    initial_gradients = iab_friction_gradient(
        velocity,
        previous_velocity,
        diameter,
        wave_speed,
        dx,
        dt,
        point_indices,
        pipe_indices,
        first_step=True,
    )
    assert np.all(np.isfinite(initial_gradients))
    # Initial conditions suppress temporal acceleration but retain the spatial
    # component of the local IAB formula.
    assert initial_gradients[1] != pytest.approx(gradients[1])
    zero_flow_gradient = iab_friction_gradient(
        np.zeros(5),
        np.zeros(5),
        diameter,
        wave_speed,
        dx,
        dt,
        point_indices,
        pipe_indices,
    )
    np.testing.assert_array_equal(zero_flow_gradient, np.zeros(5))


def test_iab_gradient_normalization_and_coefficient_options():
    from ptsnet.simulation.friction import (
        iab_friction_gradient,
        vardy_shear_decay_coefficient,
    )

    velocity = np.array([-0.01, 0.02, 0.03])
    previous_velocity = np.array([-0.01, 0.01, 0.02])
    diameter = np.full(3, 0.001)
    wave_speed = np.full(3, 10.0)
    dx = np.full(3, 2.0)
    points = np.arange(3)
    pipes = np.zeros(3, dtype=int)
    dt = 0.5
    acceleration = (velocity[1] - previous_velocity[1]) / dt
    spatial_gradient = abs((velocity[2] - velocity[0]) / (2 * dx[1]))
    bracket = acceleration - wave_speed[1] * spatial_gradient

    default = iab_friction_gradient(
        velocity, previous_velocity, diameter, wave_speed, dx, dt, points, pipes
    )
    default_k = np.sqrt(0.00476) / 2.0
    assert default[1] == pytest.approx(default_k / (2 * 9.807) * bracket)

    alternate_laminar = iab_friction_gradient(
        velocity, previous_velocity, diameter, wave_speed, dx, dt, points, pipes,
        iab_laminar_c_star=0.000476,
    )
    assert alternate_laminar[1] == pytest.approx(
        np.sqrt(0.000476) / (4 * 9.807) * bracket
    )
    assert alternate_laminar[1] / default[1] == pytest.approx(np.sqrt(0.1))

    constant_k = 0.25
    fixed = iab_friction_gradient(
        velocity, previous_velocity, diameter, wave_speed, dx, dt, points, pipes,
        iab_k=constant_k,
    )
    assert fixed[1] == pytest.approx(constant_k / (2 * 9.807) * bracket)
    momentum_source = iab_friction_gradient(
        velocity, previous_velocity, diameter, wave_speed, dx, dt, points, pipes,
        iab_k=constant_k, iab_normalization="momentum-source",
    )
    assert momentum_source[1] == pytest.approx(
        constant_k / 9.807 * bracket
    )
    np.testing.assert_allclose(momentum_source, 2.0 * fixed, rtol=1e-14, atol=0.0)

    turbulent_reynolds = 100000.0
    assert vardy_shear_decay_coefficient(
        turbulent_reynolds, laminar_c_star=0.000476
    ) == pytest.approx(vardy_shear_decay_coefficient(turbulent_reynolds))


def test_spatial_velocity_gradient_exact_for_polynomials_on_nonuniform_grid():
    from ptsnet.simulation.friction import spatial_velocity_gradient

    # Strongly graded spacings (ratios up to 5) in a single pipe.
    x = np.array([0.0, 0.5, 2.0, 2.5, 5.0, 9.0])
    points = np.arange(x.size)
    pipes = np.zeros(x.size, dtype=int)

    constant = spatial_velocity_gradient(np.full(x.size, 2.0), x, points, pipes)
    np.testing.assert_allclose(constant, 0.0, atol=1e-14)

    linear = spatial_velocity_gradient(3.0 * x - 1.0, x, points, pipes)
    np.testing.assert_allclose(linear, 3.0, rtol=1e-13, atol=1e-13)

    # The three-point interior formula is exact for quadratics; pipe ends
    # use the first-order one-sided difference over the actual interval.
    quadratic = 2.0 * x**2 + 3.0 * x + 1.0
    gradient = spatial_velocity_gradient(quadratic, x, points, pipes)
    np.testing.assert_allclose(
        gradient[1:-1], 4.0 * x[1:-1] + 3.0, rtol=1e-13, atol=1e-12
    )
    assert gradient[0] == pytest.approx(
        (quadratic[1] - quadratic[0]) / (x[1] - x[0])
    )
    assert gradient[-1] == pytest.approx(
        (quadratic[-1] - quadratic[-2]) / (x[-1] - x[-2])
    )


def test_spatial_velocity_gradient_respects_pipe_boundaries_and_minimum_pipes():
    from ptsnet.simulation.friction import spatial_velocity_gradient

    # Pipe 0 has slope +2, pipe 1 slope -3, pipe 2 a single point, and
    # pipe 3 two points. Coordinates reset at every pipe boundary.
    x = np.array([0.0, 1.0, 3.0, 0.0, 2.0, 3.0, 0.0, 0.0, 4.0])
    velocity = np.array([2.0, 4.0, 8.0, 10.0, 4.0, 1.0, 7.0, -1.0, 3.0])
    points = np.arange(x.size)
    pipes = np.array([0, 0, 0, 1, 1, 1, 2, 3, 3])

    gradient = spatial_velocity_gradient(velocity, x, points, pipes)

    # Exact linear fields per pipe: no stencil crosses a pipe boundary.
    np.testing.assert_allclose(gradient[:3], 2.0, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gradient[3:6], -3.0, rtol=1e-13, atol=1e-13)
    assert gradient[6] == 0.0
    np.testing.assert_allclose(gradient[7:], 1.0, rtol=1e-13, atol=1e-13)


def test_spatial_velocity_gradient_second_order_convergence_on_graded_grids():
    from ptsnet.simulation.friction import spatial_velocity_gradient

    length = 10.0
    errors = []
    for count in (21, 41, 81, 161, 321):
        unit = np.linspace(0.0, 1.0, count)
        # Smoothly graded mapping with bounded but non-uniform spacing.
        x = length * (unit + 0.25 * np.sin(2.0 * np.pi * unit) / (2.0 * np.pi))
        velocity = np.sin(2.0 * np.pi * x / length)
        gradient = spatial_velocity_gradient(
            velocity, x, np.arange(count), np.zeros(count, dtype=int)
        )
        exact = (2.0 * np.pi / length) * np.cos(2.0 * np.pi * x / length)
        # Interior points only: pipe ends are first-order by design.
        errors.append(np.max(np.abs(gradient[1:-1] - exact[1:-1])))

    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    np.testing.assert_allclose(orders, 2.0, atol=0.25)


def test_iab_gradient_nonuniform_coordinates_preserve_velocity_sign_convention():
    from ptsnet.simulation.friction import iab_friction_gradient

    x = np.array([0.0, 0.5, 2.0, 2.5, 5.0])
    points = np.arange(x.size)
    pipes = np.zeros(x.size, dtype=int)
    diameter = np.full(x.size, 0.1)
    wave_speed = np.full(x.size, 1000.0)
    dx = np.full(x.size, 1.0)
    dt = 0.5
    k = 0.25

    # Positive velocity with positive interior derivative 4x + 3, and the
    # sign-reversed velocity with derivative -(4x + 3). With the temporal
    # term suppressed, the Vitkovsky |dV/dx| term must depend on the
    # derivative magnitude while sign(V) carries the flow direction.
    for velocity, sign in ((2.0 * x**2 + 3.0 * x + 1.0, 1.0),
                           (-(2.0 * x**2 + 3.0 * x + 1.0), -1.0)):
        gradients = iab_friction_gradient(
            velocity,
            velocity,
            diameter,
            wave_speed,
            dx,
            dt,
            points,
            pipes,
            first_step=True,
            iab_k=k,
            spatial_coordinates=x,
        )
        expected = (k / (2.0 * 9.807)) * (
            -1000.0 * sign * np.abs(4.0 * x + 3.0)
        )
        np.testing.assert_allclose(
            gradients[1:-1], expected[1:-1], rtol=1e-13, atol=1e-12
        )


def test_iab_gradient_coordinates_match_legacy_dx_on_uniform_pipes():
    from ptsnet.simulation.friction import iab_friction_gradient

    velocity = np.array([1.0, 3.0, 5.0, -2.0, -4.0])
    previous_velocity = np.array([1.0, 2.0, 3.0, -1.0, -4.0])
    diameter = np.full(5, 0.1)
    wave_speed = np.full(5, 1000.0)
    # Per-pipe uniform spacings: the coordinate formula must reduce to the
    # legacy dx stencil on each pipe.
    dx = np.array([2.0, 2.0, 2.0, 3.0, 3.0])
    x = np.array([0.0, 2.0, 4.0, 0.0, 3.0])
    points = np.arange(5)
    pipes = np.array([0, 0, 0, 1, 1])

    legacy = iab_friction_gradient(
        velocity, previous_velocity, diameter, wave_speed, dx, 0.5,
        points, pipes, iab_k=0.25,
    )
    on_coordinates = iab_friction_gradient(
        velocity, previous_velocity, diameter, wave_speed, dx, 0.5,
        points, pipes, iab_k=0.25, spatial_coordinates=x,
    )
    np.testing.assert_allclose(on_coordinates, legacy, rtol=1e-12, atol=1e-12)


def test_spatial_coordinates_validation_rejects_non_increasing_within_pipe():
    from ptsnet.simulation.friction import (
        iab_friction_gradient,
        spatial_velocity_gradient,
    )

    velocity = np.ones(3)
    points = np.arange(3)
    pipes = np.zeros(3, dtype=int)

    with pytest.raises(ValueError, match="strictly increase"):
        spatial_velocity_gradient(
            velocity, np.array([0.0, 1.0, 1.0]), points, pipes
        )
    with pytest.raises(ValueError, match="strictly increase"):
        iab_friction_gradient(
            velocity, velocity, np.full(3, 0.1), np.full(3, 1000.0),
            np.full(3, 1.0), 0.5, points, pipes,
            spatial_coordinates=np.array([0.0, 2.0, 1.0]),
        )
    with pytest.raises(ValueError, match="finite"):
        spatial_velocity_gradient(
            velocity, np.array([0.0, np.nan, 2.0]), points, pipes
        )
    with pytest.raises(ValueError, match="matching shapes"):
        spatial_velocity_gradient(velocity, np.array([0.0, 1.0]), points, pipes)


def test_worker_spatial_coordinates_consistent_across_grid_generation_methods(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from ptsnet.simulation.friction import iab_friction_gradient
    from ptsnet.simulation.sim import PTSNETSimulation

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    for method in ("optimal", "critical", "user", "dt"):
        simulation = PTSNETSimulation(
            workspace_name=f"iab-grid-{method}",
            inpfile=str(root / "ptsnet" / "examples" / "TNET3.inp"),
            settings={
                "time_step": 0.01,
                "duration": 0.02,
                "default_wave_speed": 1000,
                "wave_speed_method": method,
                "warnings_on": False,
                "show_progress": False,
                "save_results": False,
                "friction_model": "unsteady",
            },
        )
        simulation.initialize()
        worker = simulation.worker
        coordinates = worker.point_properties.spatial_coordinate
        pipes = worker.global_where.points["to_pipes"][worker.points]
        same_pipe = pipes[1:] == pipes[:-1]
        increments = np.diff(coordinates)[same_pipe]
        assert np.all(increments > 0.0)
        np.testing.assert_allclose(
            increments, worker.point_properties.dx[:-1][same_pipe]
        )

        # On PTSNet's per-pipe uniform grids, the coordinate-based IAB
        # stencil reproduces the legacy dx stencil.
        velocity = (
            worker.mem_pool_points.flowrate[:, 0] / worker.point_properties.area
        )
        wave_speed = (
            worker.point_properties.B * 9.807 * worker.point_properties.area
        )
        common = dict(
            diameter=worker.point_properties.diameter,
            wave_speed=wave_speed,
            dx=worker.point_properties.dx,
            time_step=simulation.time_step,
            point_indices=worker.points,
            pipe_indices=pipes,
            first_step=True,
            iab_k=0.1,
        )
        legacy = iab_friction_gradient(velocity, velocity, **common)
        on_coordinates = iab_friction_gradient(
            velocity, velocity, spatial_coordinates=coordinates, **common
        )
        np.testing.assert_allclose(
            on_coordinates, legacy, rtol=1e-12, atol=1e-12
        )


def test_iab_settings_validate_parameters():
    from ptsnet.simulation.sim import PTSNETSettings

    settings = PTSNETSettings(friction_model="unsteady")
    assert settings.iab_normalization == "friction-factor"
    assert settings.iab_k is None
    assert settings.iab_laminar_c_star == pytest.approx(0.00476)

    for value in ("invalid", None):
        with pytest.raises(ValueError, match="iab_normalization"):
            settings.iab_normalization = value
    for value in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="iab_k"):
            settings.iab_k = value
    for value in (0.0, -0.00476, np.inf, np.nan):
        with pytest.raises(ValueError, match="iab_laminar_c_star"):
            settings.iab_laminar_c_star = value

    settings.iab_normalization = "momentum-source"
    settings.iab_k = 0.0
    settings.iab_laminar_c_star = 0.000476


def test_iab_settings_round_trip_through_simplified_dict():
    from ptsnet.simulation.sim import PTSNETSettings

    settings = PTSNETSettings(
        friction_model="unsteady",
        iab_normalization="momentum-source",
        iab_k=0.015,
        iab_laminar_c_star=0.000476,
    )
    restored = PTSNETSettings(**settings.to_dict(simplified=True))

    assert restored.iab_normalization == settings.iab_normalization
    assert restored.iab_k == settings.iab_k
    assert restored.iab_laminar_c_star == settings.iab_laminar_c_star


def test_unsteady_characteristics_integrate_head_gradient_with_sign_and_dt():
    from ptsnet.parallel.worker import (
        run_interior_step_unsteady as compiled_step,
    )
    from ptsnet.simulation._sfuncs import (
        run_interior_step_unsteady as python_step,
    )

    initial_flow = np.array([0.0, 0.01, -0.005, 0.0])
    initial_head = np.array([100.0, 99.0, 98.0, 97.0])
    wave_resistance = np.full(4, 100.0)
    steady_resistance = np.zeros(4)
    friction_gradient = np.array([0.01, 0.02, -0.01, 0.03])
    wave_speed = 1000.0
    dt = 0.01
    friction_head = wave_speed * dt * friction_gradient
    has_characteristic = np.ones(4, dtype=np.int64)

    def run(kernel, timestep):
        increment = wave_speed * timestep * friction_gradient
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
            steady_resistance.copy(),
            cp,
            bp,
            cm,
            bm,
            has_characteristic,
            has_characteristic,
            increment,
        )
        return next_flow, next_head, cp, bp, cm, bm

    compiled_results = run(compiled_step, dt)
    python_results = run(python_step, dt)
    for compiled, python in zip(compiled_results, python_results):
        np.testing.assert_allclose(compiled, python, rtol=1e-13, atol=1e-13)

    next_flow, next_head, cp, bp, cm, bm = compiled_results
    assert cp[1] == pytest.approx(
        initial_head[0] + wave_resistance[1] * initial_flow[0] - friction_head[0]
    )
    assert cm[1] == pytest.approx(
        initial_head[2] - wave_resistance[1] * initial_flow[2] + friction_head[2]
    )
    assert cm[0] == pytest.approx(
        initial_head[1] - wave_resistance[0] * initial_flow[1] + friction_head[1]
    )
    assert cp[-1] == pytest.approx(
        initial_head[-2] + wave_resistance[-2] * initial_flow[-2] - friction_head[-2]
    )
    assert next_head[1] == pytest.approx(
        (cp[1] * bm[1] + cm[1] * bp[1]) / (bp[1] + bm[1])
    )
    assert next_flow[1] == pytest.approx((cp[1] - cm[1]) / (bp[1] + bm[1]))

    doubled_results = run(compiled_step, 2.0 * dt)
    assert doubled_results[2][1] - cp[1] == pytest.approx(-friction_head[0])
    assert doubled_results[4][1] - cm[1] == pytest.approx(friction_head[2])


def test_quasi_steady_kernels_use_donor_resistance_in_characteristics():
    from ptsnet.parallel.worker import run_interior_step_quasi_steady as compiled_step
    from ptsnet.simulation._sfuncs import run_interior_step_quasi_steady as python_step

    flow = np.array([0.012, 0.01, -0.005, -0.02])
    initial_head = np.array([100.0, 99.0, 98.0, 97.0])
    wave_resistance = np.full(4, 100.0)
    resistance = np.array([2.0, 11.0, 37.0, 83.0])
    has_characteristic = np.ones(4, dtype=np.int64)

    def run(kernel):
        next_flow = np.zeros(4)
        next_head = np.zeros(4)
        cp = np.zeros(4)
        bp = np.zeros(4)
        cm = np.zeros(4)
        bm = np.zeros(4)
        kernel(
            flow.copy(),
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
    for results in (compiled_results, python_results):
        next_flow, next_head, cp, bp, cm, bm = results
        expected_cp = initial_head[:-2] + wave_resistance[1:-1] * flow[:-2]
        expected_bp = wave_resistance[1:-1] + resistance[:-2] * np.abs(flow[:-2])
        expected_cm = initial_head[2:] - wave_resistance[1:-1] * flow[2:]
        expected_bm = wave_resistance[1:-1] + resistance[2:] * np.abs(flow[2:])
        expected_head = (expected_cp * expected_bm + expected_cm * expected_bp) / (
            expected_bp + expected_bm
        )
        expected_flow = (expected_cp - expected_cm) / (expected_bp + expected_bm)

        np.testing.assert_allclose(cp[1:-1], expected_cp, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(bp[1:-1], expected_bp, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(cm[1:-1], expected_cm, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(bm[1:-1], expected_bm, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            next_head[1:-1], expected_head, rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            next_flow[1:-1], expected_flow, rtol=1e-13, atol=1e-13
        )
        assert bm[0] == pytest.approx(wave_resistance[0] + resistance[1] * abs(flow[1]))
        assert bp[-1] == pytest.approx(
            wave_resistance[-2] + resistance[-2] * abs(flow[-2])
        )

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
    assert hasattr(simulation.ss["pipe"], "roughness")
    assert hasattr(simulation.worker.point_properties, "relative_roughness")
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


def test_quasi_steady_first_step_uses_zero_flow_laminar_damping(
    tmp_path, monkeypatch
):
    from pathlib import Path

    import ptsnet.parallel.worker as worker_module
    from ptsnet.simulation.friction import quasi_steady_damping_coefficient
    from ptsnet.simulation.sim import PTSNETSimulation

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    simulation = PTSNETSimulation(
        workspace_name="quasi-steady-zero-first-step-test",
        inpfile=str(root / "ptsnet" / "examples" / "TNET3.inp"),
        settings={
            "time_step": 0.01,
            "duration": 0.02,
            "default_wave_speed": 1000,
            "warnings_on": False,
            "show_progress": False,
            "save_results": False,
            "friction_model": "quasi-steady",
        },
    )
    simulation.initialize()
    simulation.worker.mem_pool_points.flowrate[:, 0] = 0.0

    original_step = worker_module.run_interior_step_quasi_steady
    captured_damping = []

    def capture_damping(*args):
        captured_damping.append(args[-1].copy())
        return original_step(*args)

    monkeypatch.setattr(
        worker_module, "run_interior_step_quasi_steady", capture_damping
    )
    initial_resistance = simulation.worker.point_properties.R.copy()
    simulation.run_step()

    expected_damping = quasi_steady_damping_coefficient(
        np.zeros(initial_resistance.shape),
        simulation.worker.point_properties.diameter,
        simulation.worker.point_properties.area,
        simulation.worker.point_properties.dx,
        simulation.worker.point_properties.relative_roughness,
    )
    np.testing.assert_allclose(captured_damping[0], expected_damping)
    assert np.all(captured_damping[0] > 0.0)
    np.testing.assert_array_equal(
        simulation.worker.point_properties.R, initial_resistance
    )


def test_unsteady_simulation_updates_dead_end_compatibility_with_local_state(
    tmp_path,
    monkeypatch,
):
    from pathlib import Path

    from ptsnet.simulation.sim import PTSNETSimulation

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    simulation = PTSNETSimulation(
        workspace_name="unsteady-dead-end-test",
        inpfile=str(root / "ptsnet" / "examples" / "TNET3.inp"),
        settings={
            "time_step": 0.01,
            "duration": 0.06,
            "default_wave_speed": 1000,
            "warnings_on": False,
            "show_progress": False,
            "save_results": False,
            "friction_model": "unsteady",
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
    assert hasattr(simulation.ss["pipe"], "roughness")
    assert hasattr(simulation.worker.point_properties, "relative_roughness")
    assert np.any(simulation.ss["node"].degree == 1)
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
    assert np.all(np.isfinite(simulation.worker.mem_pool_points.head))
    assert np.all(np.isfinite(simulation.worker.point_properties.Cp))
    assert np.all(np.isfinite(simulation.worker.point_properties.Cm))


def test_zero_iab_k_matches_quasi_steady_simulation_within_tolerance(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from ptsnet.simulation.sim import PTSNETSimulation

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)

    def run_model(workspace_name, friction_model, **iab_settings):
        simulation = PTSNETSimulation(
            workspace_name=workspace_name,
            inpfile=str(root / "ptsnet" / "examples" / "TNET3.inp"),
            settings={
                "time_step": 0.01,
                "duration": 0.06,
                "default_wave_speed": 1000,
                "warnings_on": False,
                "show_progress": False,
                "save_results": False,
                "friction_model": friction_model,
                **iab_settings,
            },
        )
        simulation.define_valve_operation(
            "VALVE-179",
            initial_setting=1.0,
            final_setting=0.0,
            start_time=0.01,
            end_time=0.04,
        )
        pipe_name = simulation.wn.pipe_name_list[0]
        simulation.add_pipe_output(
            "history", pipe_name, 0.5, variables=("head", "flowrate")
        )
        simulation.run()
        history = simulation.interior_results["history"]
        assert history["head"].shape == (simulation.settings.time_steps,)
        assert history["flowrate"].shape == (simulation.settings.time_steps,)
        return history["flowrate"], history["head"]

    quasi_steady = run_model("iab-zero-quasi", "quasi-steady")
    unsteady_zero_k = run_model("iab-zero-unsteady", "unsteady", iab_k=0.0)

    # The zero-k limit is expected to match quasi-steady results within 1e-12
    # relative and absolute tolerance to allow for floating-point arithmetic.
    for actual, expected in zip(unsteady_zero_k, quasi_steady):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_characteristic_segment_iab_slopes_follow_branches_and_pipe_geometry():
    from ptsnet.simulation.friction import iab_friction_gradient

    coordinates = np.array([0.0, 0.5, 2.0, 0.0, 1.5, 0.0])
    velocity = np.array([0.0, 1.0, 16.0, 3.0, 0.0, -2.0])
    previous_velocity = velocity.copy()
    diameter = np.full(6, 0.1)
    wave_speed = np.full(6, 1000.0)
    dx = np.ones(6)
    point_indices = np.array([0, 1, 2, 4, 5, 7])
    pipe_indices = np.array([0, 0, 0, 1, 1, 2])
    common = dict(
        velocity=velocity,
        previous_velocity=previous_velocity,
        diameter=diameter,
        wave_speed=wave_speed,
        dx=dx,
        time_step=0.5,
        point_indices=point_indices,
        pipe_indices=pipe_indices,
        first_step=True,
        iab_k=0.25,
        spatial_coordinates=coordinates,
        spatial_scheme="characteristic-segment",
    )

    point_centered_default = iab_friction_gradient(
        velocity,
        previous_velocity,
        diameter,
        wave_speed,
        dx,
        0.5,
        point_indices,
        pipe_indices,
        first_step=True,
        iab_k=0.25,
        spatial_coordinates=coordinates,
    )
    point_centered_explicit = iab_friction_gradient(
        velocity,
        previous_velocity,
        diameter,
        wave_speed,
        dx,
        0.5,
        point_indices,
        pipe_indices,
        first_step=True,
        iab_k=0.25,
        spatial_coordinates=coordinates,
        spatial_scheme="point-centered",
    )
    np.testing.assert_array_equal(point_centered_default, point_centered_explicit)

    plus = iab_friction_gradient(**common, characteristic_direction="plus")
    minus = iab_friction_gradient(**common, characteristic_direction="minus")
    prefactor = 0.25 / (2.0 * 9.807)
    expected_plus_slope = np.array([2.0, 10.0, 10.0, -2.0, -2.0, 0.0])
    expected_minus_slope = np.array([2.0, 2.0, 10.0, -2.0, -2.0, 0.0])
    np.testing.assert_allclose(
        plus,
        prefactor * (-wave_speed * np.sign(velocity) * np.abs(expected_plus_slope)),
    )
    np.testing.assert_allclose(
        minus,
        prefactor * (-wave_speed * np.sign(velocity) * np.abs(expected_minus_slope)),
    )
    assert plus[1] != pytest.approx(minus[1])

    # Reversing the velocity changes the IAB sign correction, not the
    # characteristic's fixed geometric interval.
    reverse = iab_friction_gradient(
        **{**common, "velocity": -velocity, "previous_velocity": -velocity},
        characteristic_direction="plus",
    )
    np.testing.assert_allclose(reverse, -plus)


@pytest.mark.parametrize(
    "step",
    [
        pytest.param(
            __import__("ptsnet.simulation._sfuncs", fromlist=["run_interior_step_unsteady"])
            .run_interior_step_unsteady,
            id="python",
        ),
        pytest.param(
            __import__("ptsnet.simulation.funcs", fromlist=["run_interior_step_unsteady"])
            .run_interior_step_unsteady,
            id="numba",
        ),
    ],
)
def test_unsteady_characteristics_accept_distinct_branch_iab_sources(step):
    q0 = np.array([0.0, 0.01, 0.02, 0.0])
    h0 = np.array([100.0, 99.0, 98.0, 97.0])
    b = np.full(4, 2.0)
    resistance = np.zeros(4)
    cp, bp, cm, bm = (np.zeros(4) for _ in range(4))
    q1, h1 = np.zeros(4), np.zeros(4)
    has_characteristic = np.ones(4, dtype=np.int64)
    common_source = np.zeros(4)
    plus_source = np.array([1.0, 2.0, 3.0, 4.0])
    minus_source = np.array([10.0, 20.0, 30.0, 40.0])

    step(
        q0,
        h0,
        q1,
        h1,
        b,
        resistance,
        cp,
        bp,
        cm,
        bm,
        has_characteristic,
        has_characteristic,
        common_source,
        np.zeros(4),
        friction_head_plus=plus_source,
        friction_head_minus=minus_source,
    )

    assert cp[1] == pytest.approx(h0[0] + b[1] * q0[0] - plus_source[0])
    assert cm[1] == pytest.approx(h0[2] - b[1] * q0[2] + minus_source[2])
