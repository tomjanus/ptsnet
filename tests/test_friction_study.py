import numpy as np
import pytest


def test_study_runs_all_models_and_records_effective_user_grid(tmp_path, monkeypatch):
    from publication.friction_model_study import StudyConfig, run_case

    monkeypatch.chdir(tmp_path)
    config = StudyConfig(
        duration_s=0.12,
        requested_time_steps_s=(0.01,),
        sensitivity_time_step_s=0.01,
        runtime_time_step_s=0.01,
        valve_start_s=0.02,
        valve_end_s=0.06,
    )

    for friction_model in config.friction_models:
        case = run_case(
            config,
            friction_model,
            requested_time_step_s=0.01,
            case_id=f"smoke-{friction_model}",
            workspace_name=f"smoke-{friction_model}",
        )

        effective = case.metadata["effective"]
        assert effective["friction_model"] == friction_model
        assert effective["time_step_s"] == pytest.approx(0.01)
        assert effective["time_steps"] == 12
        assert effective["integration_intervals"] == 11
        closure = effective["valve_schedule"]
        assert closure["interval_count"] == 4
        assert closure["sample_count"] == 5
        assert closure["sample_times_s"][0] == pytest.approx(0.02)
        assert closure["sample_times_s"][-1] == pytest.approx(0.06)
        np.testing.assert_allclose(np.diff(closure["sample_times_s"]), 0.01)
        assert effective["wave_speed_method"] == "user"
        assert case.metadata["requested"]["time_step_s"] == pytest.approx(0.01)
        assert case.metadata["requested"]["duration_s"] == pytest.approx(0.12)
        assert effective["nominal_step_count_duration_s"] == pytest.approx(0.12)
        assert effective["simulated_interval_s"] == pytest.approx(0.11)
        assert effective["time_vector_last_s"] == pytest.approx(0.11)
        assert len(effective["pipes"]) == 168
        assert all(pipe["segments"] >= 2 for pipe in effective["pipes"])
        assert all(pipe["spacing_m"] > 0.0 for pipe in effective["pipes"])
        np.testing.assert_allclose(
            [pipe["courant"] for pipe in effective["pipes"]],
            1.0,
            rtol=2e-12,
            atol=2e-12,
        )

        assert set(case.head_m) == set(config.observation_nodes)
        for head in case.head_m.values():
            assert head.shape == case.time_s.shape == (effective["time_steps"],)
            assert np.isfinite(head).all()


def test_default_duration_covers_remote_observation_arrival_with_margin():
    import wntr

    from publication.friction_model_study import (
        StudyConfig,
        _network_distances,
        smoke_config,
    )

    config = StudyConfig()
    assert config.requested_time_steps_s == (0.01, 0.005, 0.0025, 0.00125)
    assert config.sensitivity_time_step_s == pytest.approx(0.005)
    assert config.runtime_time_step_s == pytest.approx(0.005)
    with pytest.raises(ValueError, match="sampled time vector"):
        StudyConfig(duration_s=0.2)

    network = wntr.network.WaterNetworkModel(str(config.network_input))
    observations = _network_distances(
        network, config.valve_name, config.observation_nodes
    )
    remote_distance_m = observations["JUNCTION-13"]["distance_from_valve_m"]
    estimated_arrival_s = remote_distance_m / config.default_wave_speed_m_s

    assert observations["JUNCTION-23"]["distance_from_valve_m"] == pytest.approx(562.4, abs=1.0)
    assert observations["408-A"]["distance_from_valve_m"] == pytest.approx(741.6, abs=1.0)
    assert remote_distance_m == pytest.approx(4261.4, abs=1.0)
    assert config.duration_s >= estimated_arrival_s + 5.0
    short_config = smoke_config()
    assert short_config.duration_s == pytest.approx(0.12)
    assert short_config.requested_time_steps_s == (0.01, 0.005)
    assert short_config.sensitivity_time_step_s == pytest.approx(0.005)
    assert short_config.runtime_time_step_s == pytest.approx(0.005)


def test_arrival_time_ignores_roundoff_noise_but_detects_clear_signal():
    from publication.friction_model_study import _arrival_time

    times = np.array([0.0, 1.0, 2.0])
    tiny_noise = np.array([100.0, 100.0 + 2e-13, 100.0 - 8e-13])
    tiny_excursion = float(np.max(np.abs(tiny_noise - tiny_noise[0])))
    assert _arrival_time(times, tiny_noise, 0.05 * tiny_excursion) is None

    smoke_roundoff_drift = np.array(
        [263.35432514646453, 263.3543251464700, 263.35432514647664]
    )
    smoke_excursion = float(
        np.max(np.abs(smoke_roundoff_drift - smoke_roundoff_drift[0]))
    )
    assert _arrival_time(times, smoke_roundoff_drift, 0.05 * smoke_excursion) is None

    clear_signal = np.array([100.0, 100.0, 100.5])
    assert _arrival_time(times, clear_signal, 0.1) == pytest.approx(1.2)


def test_valve_schedule_has_grid_aligned_endpoints_and_n_plus_one_samples():
    from publication.friction_model_study import build_valve_closure_schedule

    schedule = build_valve_closure_schedule(
        start_s=0.1,
        end_s=0.2,
        time_step_s=0.01,
        initial_setting=1.0,
        final_setting=0.0,
    )
    assert schedule["interval_count"] == 10
    assert schedule["sample_count"] == 11
    assert schedule["time_s"][0] == pytest.approx(0.1)
    assert schedule["time_s"][-1] == pytest.approx(0.2)
    assert schedule["setting"][0] == pytest.approx(1.0)
    assert schedule["setting"][-1] == pytest.approx(0.0)
    np.testing.assert_allclose(np.diff(schedule["time_s"]), 0.01, atol=1e-14)
    np.testing.assert_allclose(np.diff(schedule["setting"]), -0.1, atol=1e-14)

    with pytest.raises(ValueError, match="grid-aligned"):
        build_valve_closure_schedule(
            start_s=0.101, end_s=0.2, time_step_s=0.01,
            initial_setting=1.0, final_setting=0.0,
        )
