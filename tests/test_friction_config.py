"""Tests for the friction configuration API (config objects + settings keys).

Contract under test: the static friction component is EPANET's initial
Darcy factor and is not configurable. Only dynamic-component parameters
exist: ``kinematic_viscosity`` (quasi-steady/unsteady) and the IAB
parameters (unsteady only). Supplying a parameter that does not apply to
the selected model raises ``ValueError``; removed settings keys raise an
informative migration error on every entry path.
"""

from pathlib import Path

import numpy as np
import pytest

NETWORK_PATH = Path(__file__).resolve().parents[1] / "examples" / "tsnetplus_tnet0.inp"

REMOVED_KEYS = ("friction_factor_method", "roughness_source", "relative_roughness")


# -- Configuration objects -------------------------------------------------

def test_config_defaults_defer_to_settings():
    from ptsnet.simulation.friction import FrictionConfig, IABConfig
    from ptsnet.simulation.sim import PTSNETSettings

    assert FrictionConfig().to_flat_dict() == {}
    assert IABConfig().to_flat_dict() == {}
    settings = PTSNETSettings()
    assert settings.friction_model == "steady"
    assert settings.kinematic_viscosity == pytest.approx(1.004e-6)
    assert settings.iab_coefficient_method == "vardy_brown"
    assert settings.iab_normalization == "friction-factor"
    assert settings.iab_laminar_c_star == pytest.approx(0.00476)
    for key in REMOVED_KEYS:
        assert not hasattr(settings, key)


def test_config_to_dict_from_dict_roundtrip():
    from ptsnet.simulation.friction import FrictionConfig, IABConfig

    config = FrictionConfig(
        model="unsteady",
        kinematic_viscosity=2.0e-6,
        iab=IABConfig(coefficient_method="constant", k=0.015, laminar_c_star=0.000476),
    )
    assert FrictionConfig.from_dict(config.to_dict()) == config
    assert config.to_dict()["iab"]["k"] == pytest.approx(0.015)


def test_iab_spatial_scheme_validates_and_round_trips():
    from ptsnet.simulation.friction import FrictionConfig, IABConfig
    from ptsnet.simulation.sim import PTSNETSettings

    assert IABConfig().to_flat_dict() == {}
    assert PTSNETSettings().iab_spatial_scheme == "point-centered"

    config = FrictionConfig(
        model="unsteady",
        iab=IABConfig(spatial_scheme="characteristic-segment"),
    )
    assert FrictionConfig.from_dict(config.to_dict()) == config
    assert config.to_dict()["iab"]["spatial_scheme"] == "characteristic-segment"

    settings = PTSNETSettings(
        friction_model="unsteady", iab_spatial_scheme="characteristic-segment"
    )
    restored = PTSNETSettings(**settings.to_dict(simplified=True))
    assert restored.iab_spatial_scheme == "characteristic-segment"
    assert settings.to_dict(simplified=True)["iab_spatial_scheme"] == (
        "characteristic-segment"
    )

    with pytest.raises(ValueError, match="iab_spatial_scheme"):
        IABConfig(spatial_scheme="flow-upwind")
    with pytest.raises(ValueError, match="iab_spatial_scheme"):
        PTSNETSettings(friction_model="unsteady", iab_spatial_scheme="flow-upwind")
    with pytest.raises(ValueError, match="only applicable"):
        PTSNETSettings(
            friction_model="quasi-steady",
            iab_spatial_scheme="point-centered",
        )


@pytest.mark.parametrize(
    "make",
    [
        lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(model="turbulent"),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(model="unsteady", kinematic_viscosity=0.0),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(model="unsteady", kinematic_viscosity=-1e-6),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["IABConfig"]).IABConfig(normalization="other"),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["IABConfig"]).IABConfig(k=-1.0),
        lambda: __import__("ptsnet.simulation.friction", fromlist=["IABConfig"]).IABConfig(laminar_c_star=0.0),
    ],
)
def test_config_invalid_values_rejected(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize("key,value", [
    ("friction_factor_method", "epanet"),
    ("roughness_source", "calibrated"),
    ("relative_roughness", 0.001),
])
def test_config_removed_keys_rejected(key, value):
    from ptsnet.simulation.friction import FrictionConfig

    with pytest.raises(ValueError, match="was removed"):
        FrictionConfig(model="quasi-steady", **{key: value})
    with pytest.raises(ValueError, match="was removed"):
        FrictionConfig.from_dict({"model": "quasi-steady", key: value})


@pytest.mark.parametrize("make", [
    # Dynamic parameters supplied for steady mode (config-object path).
    lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(model="steady", kinematic_viscosity=1.004e-6),
    lambda: __import__("ptsnet.simulation.friction", fromlist=["FrictionConfig"]).FrictionConfig(model="steady", kinematic_viscosity=2.0e-6),
    lambda: __import__("ptsnet.simulation.friction", fromlist=["IABConfig"]).FrictionConfig(model="steady", iab=__import__("ptsnet.simulation.friction", fromlist=["IABConfig"]).IABConfig(k=0.01)),
    # IAB parameters supplied for quasi-steady mode.
    lambda: __import__("ptsnet.simulation.friction", fromlist=["IABConfig"]).FrictionConfig(model="quasi-steady", iab=__import__("ptsnet.simulation.friction", fromlist=["IABConfig"]).IABConfig(normalization="momentum-source")),
])
def test_config_inapplicable_parameters_rejected(make):
    with pytest.raises(ValueError, match="not applicable|only applicable"):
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


def test_flatten_rejects_split_inapplicable_combinations():
    from ptsnet.simulation.friction import FrictionConfig, flatten_friction_config

    # Model in legacy settings, dynamic parameter in the config object.
    with pytest.raises(ValueError, match="not applicable"):
        flatten_friction_config(
            {"friction_model": "steady"}, FrictionConfig(kinematic_viscosity=2.0e-6)
        )
    # Legacy-only combination.
    with pytest.raises(ValueError, match="not applicable"):
        flatten_friction_config({"kinematic_viscosity": 2.0e-6}, None)
    # Removed keys arriving through the legacy mapping.
    with pytest.raises(ValueError, match="was removed"):
        flatten_friction_config(
            {"friction_model": "quasi-steady", "roughness_source": "input"}, None
        )
    # Applicable combination passes.
    merged = flatten_friction_config(
        {"friction_model": "quasi-steady"}, FrictionConfig(kinematic_viscosity=2.0e-6)
    )
    assert merged["kinematic_viscosity"] == pytest.approx(2.0e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"friction_model": "unsteady", "kinematic_viscosity": 0.0},
        {"friction_model": "unsteady", "kinematic_viscosity": None},
        {"friction_model": "unsteady", "iab_coefficient_method": "constant"},  # no iab_k
        {"friction_model": "unsteady", "iab_coefficient_method": "custom"},
    ],
)
def test_settings_invalid_new_keys_rejected(kwargs):
    from ptsnet.simulation.sim import PTSNETSettings

    with pytest.raises(ValueError):
        PTSNETSettings(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"friction_factor_method": "epanet"},
    {"roughness_source": "calibrated"},
    {"relative_roughness": 0.001},
    {"friction_model": "quasi-steady", "relative_roughness": None},
])
def test_settings_removed_keys_rejected(kwargs):
    from ptsnet.simulation.sim import PTSNETSettings

    with pytest.raises(ValueError, match="was removed"):
        PTSNETSettings(**kwargs)


@pytest.mark.parametrize("kwargs", [
    # Steady takes no dynamic configuration, even values equal to defaults.
    {"kinematic_viscosity": 1.004e-6},
    {"kinematic_viscosity": 2.0e-6},
    {"iab_k": 0.01},
    {"iab_normalization": "friction-factor"},
    {"iab_laminar_c_star": 0.00476},
    {"iab_coefficient_method": "vardy_brown"},
    # IAB parameters are unsteady-only.
    {"friction_model": "quasi-steady", "iab_k": 0.01},
    {"friction_model": "quasi-steady", "iab_normalization": "momentum-source"},
    {"friction_model": "quasi-steady", "iab_laminar_c_star": 0.000476},
    {"friction_model": "quasi-steady", "iab_coefficient_method": "constant", "iab_k": 0.01},
])
def test_settings_inapplicable_parameters_rejected(kwargs):
    from ptsnet.simulation.sim import PTSNETSettings

    with pytest.raises(ValueError, match="not applicable|only applicable"):
        PTSNETSettings(**kwargs)


def test_settings_constant_method_accepts_legacy_iab_k():
    from ptsnet.simulation.sim import PTSNETSettings

    settings = PTSNETSettings(
        friction_model="unsteady", iab_coefficient_method="constant", iab_k=0.015
    )
    assert settings.iab_k == pytest.approx(0.015)
    # Legacy iab_k alone keeps working (effective constant-k precedence).
    legacy = PTSNETSettings(friction_model="unsteady", iab_k=0.0)
    assert legacy.iab_k == 0.0


def test_new_keys_serialise_in_simplified_settings():
    from ptsnet.simulation.sim import PTSNETSettings

    settings = PTSNETSettings(
        friction_model="unsteady",
        kinematic_viscosity=2.0e-6,
        iab_coefficient_method="constant",
        iab_k=0.01,
    )
    simplified = settings.to_dict(simplified=True)
    for key in ("kinematic_viscosity", "iab_coefficient_method"):
        assert key in simplified
    for key in REMOVED_KEYS:
        assert key not in simplified
    assert simplified["kinematic_viscosity"] == pytest.approx(2.0e-6)


def test_removed_key_attribute_assignment_rejected():
    from ptsnet.simulation.sim import PTSNETSettings

    settings = PTSNETSettings(friction_model="quasi-steady")
    for key, value in (
        ("friction_factor_method", "epanet"),
        ("roughness_source", "input"),
        ("relative_roughness", 0.001),
    ):
        with pytest.raises(ValueError, match="was removed"):
            setattr(settings, key, value)


# -- Numerical kernels ------------------------------------------------------

def test_epanet_correlation_is_the_only_method():
    from ptsnet.simulation.friction import darcy_friction_factor

    assert darcy_friction_factor(1.0e5, 0.001) == pytest.approx(0.02234241216395183, rel=2e-13)
    with pytest.raises(TypeError):
        darcy_friction_factor(1.0e5, 0.001, method="epanet")


def test_calibration_roundtrip_epanet():
    from ptsnet.simulation.friction import calibrate_relative_roughness, darcy_friction_factor

    factor = darcy_friction_factor(1.0e5, 0.001)
    assert calibrate_relative_roughness(factor, 1.0e5, 0.5, None) == pytest.approx(0.001, rel=1e-9)
    with pytest.raises(TypeError):
        calibrate_relative_roughness(factor, 1.0e5, 0.5, None, friction_factor_method="epanet")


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
    assert diag_config.iab_spatial_scheme == "point-centered"
    assert diag_config.relative_roughness is not None
    assert np.all(np.isfinite(diag_config.relative_roughness))


def test_characteristic_segment_scheme_is_used_and_reported_on_tnet0(
    tmp_path, monkeypatch
):
    centered, centered_diagnostics = _run_tnet0(
        tmp_path,
        monkeypatch,
        "iab-point-centered",
        settings_extra={"friction_model": "unsteady"},
    )
    segmented, segmented_diagnostics = _run_tnet0(
        tmp_path,
        monkeypatch,
        "iab-characteristic-segment",
        settings_extra={
            "friction_model": "unsteady",
            "iab_spatial_scheme": "characteristic-segment",
        },
    )

    assert centered_diagnostics.iab_spatial_scheme == "point-centered"
    assert segmented_diagnostics.iab_spatial_scheme == "characteristic-segment"
    assert np.all(np.isfinite(segmented))
    assert np.max(np.abs(segmented - centered)) > 0.0


def test_characteristic_segment_rejects_non_aligned_dt_grid(tmp_path, monkeypatch):
    from ptsnet.simulation.sim import PTSNETSimulation

    monkeypatch.chdir(tmp_path)
    simulation = PTSNETSimulation(
        workspace_name="iab-nonaligned-dt",
        inpfile=str(NETWORK_PATH),
        settings={
            "time_step": 0.013,
            "duration": 0.026,
            "default_wave_speed": 1000.0,
            "wave_speed_method": "dt",
            "warnings_on": False,
            "show_progress": False,
            "save_results": False,
            "friction_model": "unsteady",
            "iab_spatial_scheme": "characteristic-segment",
        },
    )

    with pytest.raises(ValueError, match="characteristic-segment.*aligned"):
        simulation.initialize()


@pytest.mark.parametrize(
    ("name", "time_step", "spatial_scheme"),
    [
        ("iab-aligned-dt", 0.01, "characteristic-segment"),
        ("iab-point-centered-nonaligned-dt", 0.013, "point-centered"),
    ],
)
def test_characteristic_alignment_constraint_accepts_supported_dt_grids(
    tmp_path, monkeypatch, name, time_step, spatial_scheme
):
    from ptsnet.simulation.sim import PTSNETSimulation

    monkeypatch.chdir(tmp_path)
    simulation = PTSNETSimulation(
        workspace_name=name,
        inpfile=str(NETWORK_PATH),
        settings={
            "time_step": time_step,
            "duration": 2 * time_step,
            "default_wave_speed": 1000.0,
            "wave_speed_method": "dt",
            "warnings_on": False,
            "show_progress": False,
            "save_results": False,
            "friction_model": "unsteady",
            "iab_spatial_scheme": spatial_scheme,
        },
    )

    simulation.initialize()


def test_viscosity_changes_unsteady_but_steady_rejects_it(tmp_path, monkeypatch):
    from ptsnet.simulation.friction import FrictionConfig

    default_unsteady, _ = _run_tnet0(
        tmp_path, monkeypatch, "nu-default", settings_extra={"friction_model": "unsteady"}
    )
    viscous_unsteady, diag = _run_tnet0(
        tmp_path, monkeypatch, "nu-double",
        settings_extra={"friction_model": "unsteady", "kinematic_viscosity": 2.008e-6},
    )
    assert diag.kinematic_viscosity == pytest.approx(2.008e-6)
    assert np.max(np.abs(viscous_unsteady - default_unsteady)) > 0

    # Steady takes no dynamic configuration: both input paths reject it.
    with pytest.raises(ValueError, match="not applicable"):
        _run_tnet0(
            tmp_path, monkeypatch, "nu-steady-legacy",
            settings_extra={"kinematic_viscosity": 2.008e-6},
        )
    with pytest.raises(ValueError, match="not applicable"):
        _run_tnet0(
            tmp_path, monkeypatch, "nu-steady-config",
            friction=FrictionConfig(model="steady", kinematic_viscosity=2.008e-6),
        )

    # The steady snapshot honestly reports EPANET's factor and no active
    # dynamic parameters.
    _, diag_steady = _run_tnet0(tmp_path, monkeypatch, "steady-diag")
    assert diag_steady.model == "steady"
    assert diag_steady.kinematic_viscosity is None
    assert diag_steady.iab_k is None
    assert diag_steady.iab_normalization is None
    assert diag_steady.iab_spatial_scheme is None
    assert diag_steady.relative_roughness is None
    assert diag_steady.calibration_anchored is None
    assert diag_steady.initial_friction_factor is not None
    assert np.all(np.isfinite(diag_steady.initial_friction_factor))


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
    # Removed settings cannot be assigned at all.
    with pytest.raises(ValueError, match="was removed"):
        sim.settings.friction_factor_method = "epanet"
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


def test_load_rejects_serialized_removed_settings(tmp_path, monkeypatch):
    from ptsnet.simulation import sim as sim_module
    from ptsnet.simulation.sim import PTSNETSimulation

    monkeypatch.chdir(tmp_path)
    sim = PTSNETSimulation(
        workspace_name="load-removed-test",
        inpfile=str(NETWORK_PATH),
        settings={
            "time_step": 0.01, "duration": 0.5, "default_wave_speed": 1200.0,
            "wave_speed_method": "user", "save_results": False,
        },
    )

    class FakeStorage:
        def __init__(self, *args, **kwargs):
            pass

        def load_data(self, name):
            return {"friction_model": "steady", "friction_factor_method": "epanet"}

    monkeypatch.setattr(sim_module, "StorageManager", FakeStorage)
    with pytest.raises(ValueError, match="was removed"):
        sim.load("load-removed-test")


def test_quasi_steady_viscosity_propagates_and_stays_anchored(tmp_path, monkeypatch):
    baseline, diag_base = _run_tnet0(
        tmp_path, monkeypatch, "qs-base", settings_extra={"friction_model": "quasi-steady"}
    )
    # Default calibration reproduces EPANET's f0 at the initial state.
    assert np.all(diag_base.calibration_anchored)
    np.testing.assert_allclose(
        diag_base.achieved_initial_friction_factor,
        diag_base.initial_friction_factor,
        rtol=1e-6, atol=0.0,
    )

    viscous, diag_viscous = _run_tnet0(
        tmp_path, monkeypatch, "qs-viscous",
        settings_extra={"friction_model": "quasi-steady", "kinematic_viscosity": 2.008e-6},
    )
    assert np.max(np.abs(viscous - baseline)) > 0
    # Anchoring is reported per pipe: admissible pipes reproduce f0 exactly;
    # inadmissible ones are exposed, with the achieved factor recorded.
    assert diag_viscous.calibration_anchored is not None
    assert diag_viscous.achieved_initial_friction_factor is not None
    anchored = diag_viscous.calibration_anchored
    np.testing.assert_allclose(
        diag_viscous.achieved_initial_friction_factor[anchored],
        diag_viscous.initial_friction_factor[anchored],
        rtol=1e-6, atol=0.0,
    )

    # Half viscosity stays admissible on this case: anchored and different.
    half, diag_half = _run_tnet0(
        tmp_path, monkeypatch, "qs-half-viscous",
        settings_extra={"friction_model": "quasi-steady", "kinematic_viscosity": 0.502e-6},
    )
    assert np.max(np.abs(half - baseline)) > 0
    assert np.all(diag_half.calibration_anchored)


def test_config_object_nondefault_fields_match_legacy_settings(tmp_path, monkeypatch):
    """Non-default FrictionConfig fields must flatten to the legacy keys."""
    from ptsnet.simulation.friction import FrictionConfig, IABConfig

    legacy_qs, diag_legacy = _run_tnet0(
        tmp_path, monkeypatch, "cfg-legacy-qs",
        settings_extra={
            "friction_model": "quasi-steady",
            "kinematic_viscosity": 2.008e-6,
        },
    )
    configured_qs, diag_config = _run_tnet0(
        tmp_path, monkeypatch, "cfg-object-qs",
        friction=FrictionConfig(
            model="quasi-steady",
            kinematic_viscosity=2.008e-6,
        ),
    )
    np.testing.assert_allclose(configured_qs, legacy_qs, rtol=0, atol=0)
    np.testing.assert_allclose(
        diag_config.relative_roughness, diag_legacy.relative_roughness
    )
    assert diag_config.kinematic_viscosity == pytest.approx(2.008e-6)
    # Quasi-steady snapshots report no active IAB parameters.
    assert diag_config.iab_k is None
    assert diag_config.iab_laminar_c_star is None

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


def test_calibrated_relative_roughness_reaches_initialisation(tmp_path, monkeypatch):
    _, calibrated = _run_tnet0(
        tmp_path, monkeypatch, "rough-calibrated",
        settings_extra={"friction_model": "quasi-steady"},
        run=False,
    )
    assert np.any(calibrated.relative_roughness > 0.0)
    assert calibrated.initial_friction_factor is not None
    assert len(calibrated.pipe_labels) == len(calibrated.relative_roughness)
    assert np.all(calibrated.calibration_anchored)
    np.testing.assert_allclose(
        calibrated.achieved_initial_friction_factor,
        calibrated.initial_friction_factor,
        rtol=1e-6, atol=0.0,
    )


@pytest.mark.parametrize("key,value", [
    ("friction_factor_method", "epanet"),
    ("roughness_source", "smooth"),
    ("relative_roughness", 0.005),
])
def test_removed_settings_rejected_at_simulation_construction(tmp_path, monkeypatch, key, value):
    with pytest.raises(ValueError, match="was removed"):
        _run_tnet0(
            tmp_path, monkeypatch, f"removed-{key}",
            settings_extra={"friction_model": "quasi-steady", key: value},
            run=False,
        )


# -- Default preservation against pre-change reference histories -----------
#
# SHA-256 of the node-head history bytes for the original Tnet0 case
# (duration 2.0 s, dt 0.01 s, wave speed 1200 m/s "user", no valve action),
# recorded on the base revision before the simplification. The simplified
# API must reproduce default steady/quasi-steady/unsteady results
# bit-for-bit; config-vs-legacy comparisons alone cannot detect a joint
# regression of both paths.

_REFERENCE_HEAD_SHA256 = {
    "steady": "4fb403c406dab3e15ba11afe79e367bf4c31634328af911c3d056243862330ae",
    "quasi-steady": "e4365bd8f24d4a224ed65c9a373018c469687388eedd7d04ddada888ae13e3a3",
    "unsteady": "dac87ef5d57a99e7b44dbc05810f8af6bea2db2c6e8795a3c1a762b0f3235f18",
}


def test_default_histories_match_pre_change_reference(tmp_path, monkeypatch):
    import hashlib

    from ptsnet.simulation.sim import PTSNETSimulation

    monkeypatch.chdir(tmp_path)
    for model, expected in _REFERENCE_HEAD_SHA256.items():
        sim = PTSNETSimulation(
            workspace_name=f"ref-{model}",
            inpfile=str(NETWORK_PATH),
            settings={
                "friction_model": model,
                "duration": 2.0,
                "time_step": 0.01,
                "show_progress": False,
                "save_results": False,
                "default_wave_speed": 1200,
                "wave_speed_method": "user",
            },
        )
        sim.run()
        digest = hashlib.sha256(np.asarray(sim["node"].head).tobytes()).hexdigest()
        assert digest == expected, model


def test_post_construction_inapplicable_assignments_rejected():
    from ptsnet.simulation.sim import PTSNETSettings

    steady = PTSNETSettings()
    with pytest.raises(ValueError, match="not applicable"):
        steady.kinematic_viscosity = 2.0e-6
    with pytest.raises(ValueError, match="not applicable"):
        steady.iab_k = 0.01

    quasi = PTSNETSettings(friction_model="quasi-steady")
    with pytest.raises(ValueError, match="only applicable"):
        quasi.iab_k = 0.01
    quasi.kinematic_viscosity = 2.0e-6  # applicable: allowed
    with pytest.raises(ValueError, match="not applicable"):
        quasi.friction_model = "steady"


def test_load_restores_older_serialized_defaults(tmp_path, monkeypatch):
    """Old workspaces serialized every dynamic key (defaults included).

    Restoring them must succeed (applicability is a construction-time
    contract, bypassed by the restore path), while removed keys still fail
    (covered by test_load_rejects_serialized_removed_settings).
    """
    from ptsnet.simulation import sim as sim_module
    from ptsnet.simulation.sim import PTSNETSimulation

    monkeypatch.chdir(tmp_path)
    sim = PTSNETSimulation(
        workspace_name="load-old-defaults-test",
        inpfile=str(NETWORK_PATH),
        settings={
            "time_step": 0.01, "duration": 0.5, "default_wave_speed": 1200.0,
            "wave_speed_method": "user", "save_results": False,
        },
    )

    old_settings = {
        "friction_model": "steady",
        "save_results": False,
        "kinematic_viscosity": 1.004e-6,
        "iab_coefficient_method": "vardy_brown",
        "iab_normalization": "friction-factor",
        "iab_k": None,
        "iab_laminar_c_star": 0.00476,
    }

    class FakeStorage:
        def __init__(self, *args, **kwargs):
            pass

        def load_data(self, name):
            if name == "settings":
                return dict(old_settings)
            if name == "inpfile":
                return str(NETWORK_PATH)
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

    sim.load("load-old-defaults-test")
    assert sim.settings.friction_model == "steady"
    assert sim.settings.kinematic_viscosity == pytest.approx(1.004e-6)
    assert sim.initializer.friction_model == "steady"


def test_new_diagnostic_fields_survive_persistence_roundtrip(tmp_path, monkeypatch):
    from ptsnet.simulation.sim import PTSNETSimulation

    monkeypatch.chdir(tmp_path)
    sim = PTSNETSimulation(
        workspace_name="persist-diag-test",
        inpfile=str(NETWORK_PATH),
        settings={
            "friction_model": "quasi-steady",
            "kinematic_viscosity": 2.008e-6,
            "time_step": 0.01, "duration": 0.5, "default_wave_speed": 1200.0,
            "wave_speed_method": "user", "save_results": True,
            "show_progress": False,
        },
    )
    sim.run()
    before = sim.friction
    assert before.calibration_anchored is not None
    assert before.achieved_initial_friction_factor is not None

    with PTSNETSimulation("persist-diag-test") as loaded:
        after = loaded.friction
    assert after.model == "quasi-steady"
    np.testing.assert_array_equal(
        after.calibration_anchored, before.calibration_anchored
    )
    np.testing.assert_allclose(
        after.achieved_initial_friction_factor,
        before.achieved_initial_friction_factor,
        rtol=0, atol=0,
    )
    np.testing.assert_allclose(
        after.initial_friction_factor, before.initial_friction_factor, rtol=0, atol=0
    )
