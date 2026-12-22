"""Tests for the friction configuration API (config objects + settings keys)."""

import math
from pathlib import Path

import numpy as np
import pytest

NETWORK_PATH = Path(__file__).resolve().parents[1] / "examples" / "tsnetplus_tnet0.inp"


def _colebrook_independent(reynolds, relative_roughness):
    """Independent Colebrook-White solve by bisection on f (test oracle)."""
    def residual(f):
        return 1.0 / math.sqrt(f) + 2.0 * math.log10(
            relative_roughness / 3.7 + 2.51 / (reynolds * math.sqrt(f))
        )

    lo, hi = 1e-8, 0.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# -- Configuration objects -------------------------------------------------

def test_config_defaults_defer_to_settings():
    from ptsnet.simulation.friction import FrictionConfig, IABConfig
    from ptsnet.simulation.sim import PTSNETSettings

    assert FrictionConfig().to_flat_dict() == {}
    assert IABConfig().to_flat_dict() == {}
    settings = PTSNETSettings()
    assert settings.friction_model == "steady"
    assert settings.kinematic_viscosity == pytest.approx(1.004e-6)
    assert settings.friction_factor_method == "epanet"
    assert settings.roughness_source == "calibrated"
    assert settings.relative_roughness is None
    assert settings.iab_coefficient_method == "vardy_brown"
    assert settings.iab_normalization == "friction-factor"
    assert settings.iab_laminar_c_star == pytest.approx(0.00476)


def test_config_to_dict_from_dict_roundtrip():
    from ptsnet.simulation.friction import FrictionConfig, IABConfig

    config = FrictionConfig(
        model="unsteady",
        kinematic_viscosity=2.0e-6,
        friction_factor_method="colebrook",
        roughness_source="input",
        iab=IABConfig(coefficient_method="constant", k=0.015, laminar_c_star=0.000476),
    )
    assert FrictionConfig.from_dict(config.to_dict()) == config
    assert config.to_dict()["iab"]["k"] == pytest.approx(0.015)


@pytest.mark.parametrize(
    "make",
    [
        lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(model="turbulent"),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(kinematic_viscosity=0.0),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(kinematic_viscosity=-1e-6),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(friction_factor_method="haaland"),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(roughness_source="guess"),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(relative_roughness=-0.1),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["IABConfig"]).IABConfig(normalization="other"),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["IABConfig"]).IABConfig(k=-1.0),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["IABConfig"]).IABConfig(laminar_c_star=0.0),
    ],
)
def test_config_invalid_values_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_flatten_precedence_and_conflict():
    from ptsnet.simulation.friction import FrictionConfig, IABConfig, flatten_friction_config

    config = FrictionConfig(model="unsteady", iab=IABConfig(k=0.015))
    merged = flatten_friction_config({"duration": 5.0}, config)
    assert merged["friction_model"] == "unsteady"
    assert merged["iab_k"] == pytest.approx(0.015)
    assert merged["duration"] == 5.0

    same = flatten_friction_config({"iab_k": 0.015}, config)
    assert same["iab_k"] == pytest.approx(0.015)

    with pytest.raises(ValueError, match="Conflicting friction values"):
        flatten_friction_config({"iab_k": 0.02}, config)

    original = {"duration": 5.0}
    flatten_friction_config(original, config)
    assert original == {"duration": 5.0}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kinematic_viscosity": 0.0},
        {"kinematic_viscosity": None},
        {"friction_factor_method": "haaland"},
        {"roughness_source": "guess"},
        {"relative_roughness": -1.0},
        {"iab_coefficient_method": "constant"},  # no iab_k
        {"iab_coefficient_method": "custom"},
    ],
)
def test_settings_invalid_new_keys_rejected(kwargs):
    from ptsnet.simulation.sim import PTSNETSettings

    with pytest.raises(ValueError):
        PTSNETSettings(**kwargs)


def test_settings_constant_method_accepts_legacy_iab_k():
    from ptsnet.simulation.sim import PTSNETSettings

    settings = PTSNETSettings(iab_coefficient_method="constant", iab_k=0.015)
    assert settings.iab_k == pytest.approx(0.015)
    # Legacy iab_k alone keeps working (effective constant-k precedence).
    legacy = PTSNETSettings(iab_k=0.0)
    assert legacy.iab_k == 0.0


def test_new_keys_serialise_in_simplified_settings():
    from ptsnet.simulation.sim import PTSNETSettings

    settings = PTSNETSettings(
        friction_model="unsteady",
        kinematic_viscosity=2.0e-6,
        friction_factor_method="colebrook",
        roughness_source="smooth",
        relative_roughness=0.002,
        iab_coefficient_method="constant",
        iab_k=0.01,
    )
    simplified = settings.to_dict(simplified=True)
    for key in (
        "kinematic_viscosity", "friction_factor_method", "roughness_source",
        "relative_roughness", "iab_coefficient_method",
    ):
        assert key in simplified
    assert simplified["kinematic_viscosity"] == pytest.approx(2.0e-6)


# -- Numerical kernels ------------------------------------------------------

def test_colebrook_matches_independent_solve():
    from ptsnet.simulation.friction import darcy_friction_factor

    for reynolds, roughness in [(4000.0, 0.0), (1.0e5, 0.001), (1.0e6, 0.01), (2.0e4, 0.0002)]:
        assert darcy_friction_factor(reynolds, roughness, method="colebrook") == pytest.approx(
            _colebrook_independent(reynolds, roughness), rel=1e-10
        )
    with pytest.raises(ValueError):
        darcy_friction_factor(1.0e5, 0.001, method="haaland")


def test_epanet_method_is_default_and_unchanged():
    from ptsnet.simulation.friction import darcy_friction_factor

    assert darcy_friction_factor(1.0e5, 0.001) == pytest.approx(0.02234241216395183, rel=2e-13)
    assert darcy_friction_factor(1.0e5, 0.001) == darcy_friction_factor(1.0e5, 0.001, method="epanet")


def test_colebrook_calibration_roundtrip():
    from ptsnet.simulation.friction import calibrate_relative_roughness, darcy_friction_factor

    factor = darcy_friction_factor(1.0e5, 0.001, method="colebrook")
    assert calibrate_relative_roughness(
        factor, 1.0e5, 0.5, None, friction_factor_method="colebrook"
    ) == pytest.approx(0.001, rel=1e-9)


def test_kinematic_viscosity_reaches_quasi_steady_kernel():
    from ptsnet.simulation.friction import quasi_steady_damping_coefficient

    diameter = np.full(3, 0.1)
    area = np.full(3, np.pi * 0.1**2 / 4.0)
    dx = np.full(3, 10.0)
    roughness = np.full(3, 0.001)
    flow = np.array([1e-9, 0.0, -1e-9])  # laminar: damping is linear in nu
    default = quasi_steady_damping_coefficient(flow, diameter, area, dx, roughness)
    doubled = quasi_steady_damping_coefficient(flow, diameter, area, dx, roughness, 2.008e-6)
    np.testing.assert_allclose(doubled, 2.0 * default, rtol=1e-12)


def test_kinematic_viscosity_reaches_iab_kernel():
    from ptsnet.simulation.friction import iab_friction_gradient

    n = 5
    kw = dict(
        diameter=np.full(n, 0.1),
        wave_speed=np.full(n, 1000.0),
        dx=np.full(n, 10.0),
        time_step=0.01,
        point_indices=np.arange(n),
        pipe_indices=np.zeros(n, dtype=int),
    )
    velocity = np.full(n, 0.05)
    previous = np.full(n, 0.04)
    default = iab_friction_gradient(velocity, previous, kinematic_viscosity=1.004e-6, **kw)
    # 20x viscosity puts Re in the laminar C* branch: k must change.
    viscous = iab_friction_gradient(velocity, previous, kinematic_viscosity=2.008e-5, **kw)
    assert np.all(np.isfinite(viscous))
    assert not np.allclose(default, viscous)


# -- Integration on Tnet0 ----------------------------------------------------

def _run_tnet0(tmp_path, monkeypatch, name, *, settings_extra=None, friction=None, run=True):
    from ptsnet.simulation.sim import PTSNETSimulation

    monkeypatch.chdir(tmp_path)
    settings = {
        "time_step": 0.01,
        # 5 s: the valve wave needs ~2.5 s to reach the pipe-1 midpoint
        # observation site, so a shorter run would only compare noise.
        "duration": 5.0,
        "default_wave_speed": 1200.0,
        "wave_speed_method": "user",
        "warnings_on": False,
        "show_progress": False,
        "save_results": False,
    }
    settings.update(settings_extra or {})
    sim = PTSNETSimulation(
        workspace_name=name,
        inpfile=str(NETWORK_PATH),
        settings=settings,
        friction=friction,
    )
    diagnostics = sim.friction
    if not run:
        return None, diagnostics
    sim.add_pipe_output("mid", "1", 0.5, variables=("head",))
    valve_steps = np.arange(10, 21)
    valve_times = np.nextafter(valve_steps * 0.01, np.inf)
    sim.add_curve(
        "case_valve_curve", "valve",
        [1.0, 0.8, 0.6, 0.4, 0.2, 0.0],
        [0.067, 0.044, 0.024, 0.011, 0.004, 0.0],
    )
    sim.assign_curve_to("case_valve_curve", "3")
    sim.define_valve_settings("3", valve_times, np.linspace(1.0, 0.0, valve_times.size))
    sim.run()
    return np.asarray(sim.interior_results["mid"]["head"], dtype=float), diagnostics


def test_config_object_matches_legacy_settings_on_tnet0(tmp_path, monkeypatch):
    from ptsnet.simulation.friction import FrictionConfig

    legacy, diag_legacy = _run_tnet0(
        tmp_path, monkeypatch, "cfg-legacy", settings_extra={"friction_model": "unsteady"}
    )
    configured, diag_config = _run_tnet0(
        tmp_path, monkeypatch, "cfg-object", friction=FrictionConfig(model="unsteady")
    )
    np.testing.assert_allclose(configured, legacy, rtol=0, atol=0)
    assert diag_config.model == diag_legacy.model == "unsteady"
    assert diag_config.relative_roughness is not None
    assert np.all(np.isfinite(diag_config.relative_roughness))


def test_viscosity_changes_unsteady_but_not_steady_tnet0(tmp_path, monkeypatch):
    default_unsteady, _ = _run_tnet0(
        tmp_path, monkeypatch, "nu-default", settings_extra={"friction_model": "unsteady"}
    )
    viscous_unsteady, diag = _run_tnet0(
        tmp_path, monkeypatch, "nu-double",
        settings_extra={"friction_model": "unsteady", "kinematic_viscosity": 2.008e-6},
    )
    assert diag.kinematic_viscosity == pytest.approx(2.008e-6)
    assert np.max(np.abs(viscous_unsteady - default_unsteady)) > 0

    steady_default, _ = _run_tnet0(tmp_path, monkeypatch, "nu-steady-default")
    steady_viscous, diag_steady = _run_tnet0(
        tmp_path, monkeypatch, "nu-steady-double",
        settings_extra={"kinematic_viscosity": 2.008e-6},
    )
    np.testing.assert_allclose(steady_viscous, steady_default, rtol=0, atol=0)
    assert diag_steady.model == "steady"
    assert diag_steady.relative_roughness is None


def test_colebrook_changes_quasi_steady_tnet0(tmp_path, monkeypatch):
    epanet, _ = _run_tnet0(
        tmp_path, monkeypatch, "qs-epanet", settings_extra={"friction_model": "quasi-steady"}
    )
    colebrook, diag = _run_tnet0(
        tmp_path, monkeypatch, "qs-colebrook",
        settings_extra={"friction_model": "quasi-steady", "friction_factor_method": "colebrook"},
    )
    assert diag.friction_factor_method == "colebrook"
    assert np.all(np.isfinite(colebrook))
    assert np.max(np.abs(colebrook - epanet)) > 0


def test_friction_settings_frozen_after_construction(tmp_path, monkeypatch):
    from ptsnet.simulation.sim import PTSNETSimulation

    monkeypatch.chdir(tmp_path)
    sim = PTSNETSimulation(
        workspace_name="frozen-settings",
        inpfile=str(NETWORK_PATH),
        settings={
            "time_step": 0.01, "duration": 0.5, "default_wave_speed": 1200.0,
            "wave_speed_method": "user", "save_results": False,
            "friction_model": "unsteady",
        },
    )
    # Baked into initialised pipe state at construction: frozen immediately.
    with pytest.raises(ValueError, match="fixed when a simulation is constructed"):
        sim.settings.kinematic_viscosity = 2.008e-6
    with pytest.raises(ValueError, match="fixed when a simulation is constructed"):
        sim.settings.friction_factor_method = "colebrook"
    # Worker-cached IAB settings freeze once initialisation has begun.
    sim.settings.iab_k = 0.01  # still allowed before initialisation
    sim.settings.is_initialized = True
    with pytest.raises(ValueError, match="fixed when a simulation is constructed"):
        sim.settings.iab_k = 0.02
    # Persistence restore bypasses the freeze but still validates.
    sim.settings._restore_friction_setting("kinematic_viscosity", 2.008e-6)
    assert sim.settings.kinematic_viscosity == pytest.approx(2.008e-6)
    with pytest.raises(ValueError):
        sim.settings._restore_friction_setting("kinematic_viscosity", -1.0)


def test_quasi_steady_viscosity_and_roughness_propagate(tmp_path, monkeypatch):
    baseline, _ = _run_tnet0(
        tmp_path, monkeypatch, "qs-base", settings_extra={"friction_model": "quasi-steady"}
    )
    viscous, _ = _run_tnet0(
        tmp_path, monkeypatch, "qs-viscous",
        settings_extra={"friction_model": "quasi-steady", "kinematic_viscosity": 2.008e-6},
    )
    assert np.max(np.abs(viscous - baseline)) > 0

    smooth, _ = _run_tnet0(
        tmp_path, monkeypatch, "qs-smooth",
        settings_extra={"friction_model": "quasi-steady", "roughness_source": "smooth"},
    )
    assert np.max(np.abs(smooth - baseline)) > 0

    override, _ = _run_tnet0(
        tmp_path, monkeypatch, "qs-override",
        settings_extra={"friction_model": "quasi-steady", "relative_roughness": 0.005},
    )
    assert np.max(np.abs(override - baseline)) > 0


def test_config_object_nondefault_fields_match_legacy_settings(tmp_path, monkeypatch):
    """Non-default FrictionConfig fields must flatten to the legacy keys."""
    from ptsnet.simulation.friction import FrictionConfig, IABConfig

    legacy_qs, diag_legacy = _run_tnet0(
        tmp_path, monkeypatch, "cfg-legacy-qs",
        settings_extra={
            "friction_model": "quasi-steady",
            "roughness_source": "input",
            "kinematic_viscosity": 2.008e-6,
        },
    )
    configured_qs, diag_config = _run_tnet0(
        tmp_path, monkeypatch, "cfg-object-qs",
        friction=FrictionConfig(
            model="quasi-steady",
            roughness_source="input",
            kinematic_viscosity=2.008e-6,
        ),
    )
    np.testing.assert_allclose(configured_qs, legacy_qs, rtol=0, atol=0)
    # roughness_source="input": per-pipe eps/D is the INP eps/D (2e-5 m / D).
    np.testing.assert_allclose(
        diag_config.relative_roughness, [2e-5 / 0.6, 2e-5 / 1.2]
    )
    assert diag_config.roughness_source == diag_legacy.roughness_source == "input"

    legacy_un, _ = _run_tnet0(
        tmp_path, monkeypatch, "cfg-legacy-un",
        settings_extra={
            "friction_model": "unsteady",
            "iab_coefficient_method": "constant",
            "iab_k": 0.015,
            "iab_normalization": "momentum-source",
        },
    )
    configured_un, diag_un = _run_tnet0(
        tmp_path, monkeypatch, "cfg-object-un",
        friction=FrictionConfig(
            model="unsteady",
            iab=IABConfig(
                coefficient_method="constant",
                k=0.015,
                normalization="momentum-source",
            ),
        ),
    )
    np.testing.assert_allclose(configured_un, legacy_un, rtol=0, atol=0)
    assert diag_un.iab_k == pytest.approx(0.015)
    assert diag_un.iab_normalization == "momentum-source"
    # The configured constant-k/momentum-source case must actually differ
    # from the default unsteady transient (wave has reached the site by 5 s).
    default_un, _ = _run_tnet0(
        tmp_path, monkeypatch, "cfg-default-un",
        settings_extra={"friction_model": "unsteady"},
    )
    assert np.max(np.abs(configured_un - default_un)) > 0.1


def test_roughness_source_and_override_reach_initialisation(tmp_path, monkeypatch):
    _, smooth = _run_tnet0(
        tmp_path, monkeypatch, "rough-smooth",
        settings_extra={"friction_model": "quasi-steady", "roughness_source": "smooth"},
        run=False,
    )
    np.testing.assert_allclose(smooth.relative_roughness, 0.0)

    _, override = _run_tnet0(
        tmp_path, monkeypatch, "rough-override",
        settings_extra={"friction_model": "quasi-steady", "relative_roughness": 0.002},
        run=False,
    )
    np.testing.assert_allclose(override.relative_roughness, 0.002)
    assert override.relative_roughness_override == pytest.approx(0.002)

    _, calibrated = _run_tnet0(
        tmp_path, monkeypatch, "rough-calibrated",
        settings_extra={"friction_model": "quasi-steady"},
        run=False,
    )
    assert np.any(calibrated.relative_roughness > 0.0)
    assert calibrated.initial_friction_factor is not None
    assert len(calibrated.pipe_labels) == len(calibrated.relative_roughness)
