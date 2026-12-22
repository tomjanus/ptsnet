"""Reproducible TNET3 valve-closure friction study.

Run from the repository root with ``python publication/friction_model_study.py``.
Generated tables and figures default to the user cache; use ``--output-dir`` to
select another destination. TNET3 has no measured transient trace here, so this
is a numerical case study, not experimental validation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import os
import platform
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_NETWORK = ROOT / "ptsnet" / "examples" / "TNET3.inp"
FRICTION_MODELS = ("steady", "quasi-steady", "unsteady")
OBSERVATION_NODES = ("408-A", "JUNCTION-23", "JUNCTION-13")
CONSTANT_K_EXAMPLE = {
    "k": 0.015,
    "source": (
        "Zhou, L., Elong, A., & Karney, B. (2019), Unsteady friction in a rapid "
        "filling pipeline with trapped air, 38th IAHR World Congress, 3386-3393, "
        "https://doi.org/10.3850/38wc092019-1818"
    ),
    "source_context": (
        "Case-specific value reported for a rapid-filling vertical pipeline "
        "with trapped air; it is illustrative only and is not calibrated to TNET3."
    ),
    "ptsnet_interpretation": (
        "Applied with PTSNet's friction-factor k/(2g) prefactor; this does not "
        "reproduce the source experiment or establish equivalent conventions."
    ),
}
SCOPE_NOTE = (
    "TNET3 has no measured transient trace in this repository. Numerical grid "
    "refinement and software-to-software agreement are not physical validation; "
    "the finest tested grid is only a numerical reference."
)


def build_valve_closure_schedule(
    *,
    start_s: float,
    end_s: float,
    time_step_s: float,
    initial_setting: float,
    final_setting: float,
) -> dict[str, Any]:
    """Build a grid-aligned linear ramp with one sample per solver time point.

    An interval containing ``N`` integration steps has ``N + 1`` samples,
    including both endpoints. Unaligned requested times are rejected.
    """
    parameters = np.asarray(
        [start_s, end_s, time_step_s, initial_setting, final_setting],
        dtype=float,
    )
    if np.any(~np.isfinite(parameters)):
        raise ValueError("valve schedule values must be finite")
    if start_s < 0.0 or end_s <= start_s or time_step_s <= 0.0:
        raise ValueError("valve times and time step must define a positive interval")
    if not 0.0 <= initial_setting <= 1.0 or not 0.0 <= final_setting <= 1.0:
        raise ValueError("valve settings must be in [0, 1]")

    start_index = round(start_s / time_step_s)
    end_index = round(end_s / time_step_s)
    if not np.isclose(start_s / time_step_s, start_index, rtol=0.0, atol=1e-8):
        raise ValueError("valve start time must be grid-aligned with the time step")
    if not np.isclose(end_s / time_step_s, end_index, rtol=0.0, atol=1e-8):
        raise ValueError("valve end time must be grid-aligned with the time step")
    interval_count = end_index - start_index
    if interval_count < 1:
        raise ValueError("valve closure must span at least one integration interval")

    sample_times = np.arange(start_index, end_index + 1, dtype=float) * time_step_s
    sample_settings = np.linspace(initial_setting, final_setting, interval_count + 1)
    return {
        "time_s": sample_times,
        "setting": sample_settings,
        "start_s": float(sample_times[0]),
        "end_s": float(sample_times[-1]),
        "time_step_s": float(time_step_s),
        "interval_count": int(interval_count),
        "sample_count": int(sample_times.size),
    }


def snap_time_to_grid(time_s: float, time_step_s: float) -> float:
    """Snap a benchmark event time to the nearest solver grid point."""
    if not np.isfinite(time_s) or not np.isfinite(time_step_s) or time_step_s <= 0.0:
        raise ValueError(
            "time and time step must be finite; time step must be positive"
        )
    return float(round(time_s / time_step_s) * time_step_s)


def configure_valve_closure(
    simulation: Any,
    *,
    valve_name: str,
    valve_type: str,
    time_step_s: float,
    start_s: float,
    end_s: float,
    initial_setting: float,
    final_setting: float,
    curve_settings: tuple[float, ...],
    curve_loss_coefficients: tuple[float, ...],
) -> dict[str, Any]:
    """Configure the grid ramp with PTSNet's public element-setting APIs.

    PTSNet bins setting times using floor division. Each nominal grid time is
    nudged upward by one float64 ULP when passed to it, preventing decimal
    rounding (for example 0.03 // 0.01) from placing a sample in the prior bin.
    The returned metadata retains the exact nominal grid times.
    """
    schedule = build_valve_closure_schedule(
        start_s=start_s,
        end_s=end_s,
        time_step_s=time_step_s,
        initial_setting=initial_setting,
        final_setting=final_setting,
    )
    simulation.add_curve(
        valve_type, "valve", list(curve_settings), list(curve_loss_coefficients)
    )
    simulation.assign_curve_to(valve_type, valve_name)
    solver_times = np.nextafter(schedule["time_s"], np.inf)
    simulation.define_valve_settings(valve_name, solver_times, schedule["setting"])
    return {
        "start_s": schedule["start_s"],
        "end_s": schedule["end_s"],
        "time_step_s": schedule["time_step_s"],
        "interval_count": schedule["interval_count"],
        "sample_count": schedule["sample_count"],
        "sample_times_s": schedule["time_s"].tolist(),
        "settings": schedule["setting"].tolist(),
    }


@dataclass(frozen=True)
class StudyConfig:
    """Inputs shared by the script, notebook, tests, and runtime measurements."""

    network_input: Path = DEFAULT_NETWORK
    duration_s: float = 10.0  # remote-node arrival (~4.3 s) plus reflections
    requested_time_steps_s: tuple[float, ...] = (0.01, 0.005, 0.0025, 0.00125)
    default_wave_speed_m_s: float = 1000.0
    wave_speed_method: str = "user"
    friction_models: tuple[str, ...] = FRICTION_MODELS
    observation_nodes: tuple[str, ...] = OBSERVATION_NODES
    valve_name: str = "VALVE-179"
    valve_initial_setting: float = 1.0
    valve_final_setting: float = 0.0
    valve_start_s: float = 0.1
    valve_end_s: float = 0.2
    valve_type: str = "butterfly"
    valve_curve_settings: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)
    valve_curve_loss_coefficients: tuple[float, ...] = (
        0.067,
        0.044,
        0.024,
        0.011,
        0.004,
        0.0,
    )
    sensitivity_time_step_s: float = 0.005
    runtime_time_step_s: float = 0.005
    runtime_repeats: int = 3
    iab_normalization: str = "friction-factor"
    iab_k: float | None = None
    iab_laminar_c_star: float = 0.00476

    def __post_init__(self) -> None:
        if self.wave_speed_method != "user":
            raise ValueError("the refinement study requires wave_speed_method='user'")
        if self.duration_s <= 0.0 or self.default_wave_speed_m_s <= 0.0:
            raise ValueError("duration and default wave speed must be positive")
        if not self.requested_time_steps_s or any(
            not np.isfinite(dt) or dt <= 0.0 for dt in self.requested_time_steps_s
        ):
            raise ValueError("requested time steps must be finite and positive")
        if len(set(self.requested_time_steps_s)) != len(self.requested_time_steps_s):
            raise ValueError("requested time steps must be unique")
        if self.sensitivity_time_step_s not in self.requested_time_steps_s:
            raise ValueError("sensitivity_time_step_s must be one of the tested steps")
        if self.runtime_time_step_s not in self.requested_time_steps_s:
            raise ValueError("runtime_time_step_s must be one of the tested steps")
        if set(self.friction_models) != set(FRICTION_MODELS):
            raise ValueError(f"the study must include all models: {FRICTION_MODELS}")
        if len(self.observation_nodes) < 3 or len(set(self.observation_nodes)) != len(
            self.observation_nodes
        ):
            raise ValueError("select at least three unique observation nodes")
        if (
            not 0.0 <= self.valve_initial_setting <= 1.0
            or not 0.0 <= (self.valve_final_setting) <= 1.0
        ):
            raise ValueError("valve settings must be in [0, 1]")
        if not 0.0 <= self.valve_start_s < self.valve_end_s <= self.duration_s:
            raise ValueError(
                "valve closure times must satisfy 0 <= start < end <= duration"
            )
        for dt in self.requested_time_steps_s:
            schedule = build_valve_closure_schedule(
                start_s=self.valve_start_s,
                end_s=self.valve_end_s,
                time_step_s=dt,
                initial_setting=self.valve_initial_setting,
                final_setting=self.valve_final_setting,
            )
            if schedule["interval_count"] < 1:
                raise ValueError("valve closure must span an integration interval")
            time_steps = round(self.duration_s / dt)
            if time_steps < 1:
                raise ValueError(
                    "duration must produce at least one sampled time point"
                )
            last_sample_s = (time_steps - 1) * dt
            endpoint_tolerance_s = (
                16.0
                * np.finfo(np.float64).eps
                * max(1.0, abs(last_sample_s), abs(self.valve_end_s))
            )
            # PTSNet includes t=0: the last output sample is (N - 1) * dt.
            if self.valve_end_s > last_sample_s + endpoint_tolerance_s:
                raise ValueError(
                    "valve end time must be within the sampled time vector "
                    f"for every requested time step; {self.valve_end_s:g} s exceeds "
                    f"the last sample {last_sample_s:g} s at dt={dt:g} s"
                )
        if self.runtime_repeats < 1:
            raise ValueError("runtime_repeats must be at least one")


@dataclass
class CaseResult:
    """A simulated waveform set and its requested/effective run metadata."""

    case_id: str
    metadata: dict[str, Any]
    time_s: np.ndarray
    head_m: dict[str, np.ndarray]
    runtime_s: float


@contextmanager
def temporary_workspace_directory() -> Iterator[Path]:
    """Keep PTSNet's temporary workspaces outside the repository."""
    previous_directory = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="ptsnet-tnet3-study-") as temporary:
        os.chdir(temporary)
        try:
            yield Path(temporary)
        finally:
            os.chdir(previous_directory)


def _valid_case_name(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "-"
        for character in value
    )


def _network_distances(
    wn: Any, valve_name: str, node_names: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    """Compute pipe-length distances from each side of the operated valve."""
    valve = wn.get_link(valve_name)
    adjacency: dict[str, list[tuple[str, float]]] = {
        node: [] for node in wn.node_name_list
    }

    def add_link(start: str, end: str, distance: float) -> None:
        adjacency[start].append((end, distance))
        adjacency[end].append((start, distance))

    for link_name in wn.pipe_name_list:
        link = wn.get_link(link_name)
        add_link(link.start_node_name, link.end_node_name, float(link.length))
    zero_length_links = set(wn.valve_name_list) | set(wn.pump_name_list)
    for link_name in zero_length_links:
        if link_name == valve_name:
            continue
        link = wn.get_link(link_name)
        add_link(link.start_node_name, link.end_node_name, 0.0)

    distances_by_side: dict[str, dict[str, float]] = {}
    for origin in (valve.start_node_name, valve.end_node_name):
        distances = {origin: 0.0}
        queue = [(0.0, origin)]
        while queue:
            distance, node = heapq.heappop(queue)
            if distance != distances[node]:
                continue
            for neighbor, link_distance in adjacency[node]:
                candidate = distance + link_distance
                if candidate < distances.get(neighbor, float("inf")):
                    distances[neighbor] = candidate
                    heapq.heappush(queue, (candidate, neighbor))
        distances_by_side[origin] = distances

    observations = {}
    for node in node_names:
        options = [
            (distances[node], side)
            for side, distances in distances_by_side.items()
            if node in distances
        ]
        if not options:
            raise ValueError(
                f"observation node {node!r} is disconnected from {valve_name}"
            )
        distance, side = min(options)
        observations[node] = {
            "node": node,
            "nearest_valve_side_node": side,
            "distance_from_valve_m": float(distance),
        }
    return observations


def _pipe_grid_metadata(simulation: Any) -> list[dict[str, Any]]:
    pipes = simulation.ss["pipe"]
    records = []
    for index, label in enumerate(pipes.labels):
        segments = round(float(pipes.segments[index]))
        time_step_s = float(simulation.time_step)
        spacing_m = float(pipes.dx[index])
        adjusted_speed = float(pipes.wave_speed[index])
        desired_speed = float(pipes.desired_wave_speed[index])
        records.append(
            {
                "pipe": str(label),
                "segments": segments,
                "spacing_m": spacing_m,
                "desired_wave_speed_m_s": desired_speed,
                "adjusted_wave_speed_m_s": adjusted_speed,
                "wave_speed_adjustment_percent": float(
                    pipes.wave_speed_adjustment[index]
                ),
                "courant": adjusted_speed * time_step_s / spacing_m,
            }
        )
    return records


def _run_metadata(
    simulation: Any,
    config: StudyConfig,
    friction_model: str,
    requested_time_step_s: float,
    case_id: str,
    case_group: str,
    iab_options: dict[str, Any],
    valve_schedule: dict[str, Any],
) -> dict[str, Any]:
    if friction_model != "unsteady":
        iab_options = {
            "iab_normalization": None,
            "iab_k": None,
            "iab_laminar_c_star": None,
        }
    effective_step_s = float(simulation.time_step)
    time_steps = int(simulation.settings.time_steps)
    time_values = np.asarray(simulation.time_stamps, dtype=float)
    pipes = _pipe_grid_metadata(simulation)
    return {
        "case_id": case_id,
        "case_group": case_group,
        "network_input": str(config.network_input),
        "network_sha256": hashlib.sha256(config.network_input.read_bytes()).hexdigest(),
        "scope_note": SCOPE_NOTE,
        "grid_control_note": (
            "The user wave-speed method preserves requested time steps, but segment "
            "counts and spacing are derived from pipe lengths and speeds; time and "
            "space resolution are coupled, not independent controls."
        ),
        "requested": {
            "time_step_s": float(requested_time_step_s),
            "duration_s": float(config.duration_s),
            "wave_speed_method": config.wave_speed_method,
            "default_wave_speed_m_s": float(config.default_wave_speed_m_s),
            "valve": {
                "name": config.valve_name,
                "type": config.valve_type,
                "initial_setting": float(config.valve_initial_setting),
                "final_setting": float(config.valve_final_setting),
                "start_s": float(config.valve_start_s),
                "end_s": float(config.valve_end_s),
                "closure_function": "linear",
                "curve_settings": list(config.valve_curve_settings),
                "curve_loss_coefficients": list(config.valve_curve_loss_coefficients),
            },
            "friction_model": friction_model,
            "iab_normalization": iab_options["iab_normalization"],
            "iab_k": iab_options["iab_k"],
            "iab_laminar_c_star": (None if iab_options["iab_laminar_c_star"] is None else float(iab_options["iab_laminar_c_star"])),
            "observation_nodes": list(config.observation_nodes),
        },
        "effective": {
            "friction_model": friction_model,
            "iab_normalization": iab_options["iab_normalization"],
            "iab_k": iab_options["iab_k"],
            "iab_laminar_c_star": (None if iab_options["iab_laminar_c_star"] is None else float(iab_options["iab_laminar_c_star"])),
            "wave_speed_method": config.wave_speed_method,
            "time_step_s": effective_step_s,
            "time_steps": time_steps,
            "integration_intervals": max(1, time_values.size - 1),
            "valve_schedule": valve_schedule,
            "configured_duration_s": float(simulation.settings.duration),
            "nominal_step_count_duration_s": float(time_steps * effective_step_s),
            "time_vector_first_s": float(time_values[0]) if time_values.size else None,
            "time_vector_last_s": float(time_values[-1]) if time_values.size else None,
            "simulated_interval_s": (
                float(time_values[-1] - time_values[0]) if time_values.size else 0.0
            ),
            "duration_semantics": (
                "simulated_interval_s is time_vector[-1] - time_vector[0]; "
                "nominal_step_count_duration_s is time_steps * time_step and is not "
                "the sampled interval because the initial state is included."
            ),
            "num_pipes": len(pipes),
            "num_segments": int(sum(pipe["segments"] for pipe in pipes)),
            "num_points": int(simulation.settings.num_points),
            "min_spacing_m": min(pipe["spacing_m"] for pipe in pipes),
            "max_spacing_m": max(pipe["spacing_m"] for pipe in pipes),
            "courant_min": min(pipe["courant"] for pipe in pipes),
            "courant_max": max(pipe["courant"] for pipe in pipes),
            "pipes": pipes,
            "observations": _network_distances(
                simulation.wn, config.valve_name, config.observation_nodes
            ),
            "process_count": int(simulation.settings.num_processors),
            "parallel": False,
            "save_results": bool(simulation.settings.save_results),
        },
    }


def run_case(
    config: StudyConfig,
    friction_model: str,
    *,
    requested_time_step_s: float,
    case_id: str,
    workspace_name: str,
    case_group: str = "model_comparison",
    iab_overrides: dict[str, Any] | None = None,
) -> CaseResult:
    """Run one case and capture node heads plus initialized solver metadata."""
    from ptsnet.simulation.sim import PTSNETSimulation

    if friction_model not in config.friction_models:
        raise ValueError(f"unsupported friction model: {friction_model!r}")
    if requested_time_step_s not in config.requested_time_steps_s:
        raise ValueError("requested_time_step_s must be in the study time-step set")
    if not config.network_input.is_file():
        raise FileNotFoundError(config.network_input)

    iab_options: dict[str, Any] = {
        "iab_normalization": config.iab_normalization,
        "iab_k": config.iab_k,
        "iab_laminar_c_star": config.iab_laminar_c_star,
    }
    if iab_overrides:
        iab_options.update(iab_overrides)

    settings = {
        "time_step": float(requested_time_step_s),
        "duration": float(config.duration_s),
        "default_wave_speed": float(config.default_wave_speed_m_s),
        "wave_speed_method": config.wave_speed_method,
        "warnings_on": False,
        "show_progress": False,
        "save_results": False,
        "parallel": False,
        "friction_model": friction_model,
        # IAB parameters apply to unsteady mode only; supplying them for
        # steady/quasi-steady is rejected by PTSNet.
        **(iab_options if friction_model == "unsteady" else {}),
    }
    started = time.perf_counter()
    simulation = PTSNETSimulation(
        workspace_name=_valid_case_name(workspace_name),
        inpfile=str(config.network_input),
        settings=settings,
    )
    if simulation.settings.num_processors != 1:
        raise RuntimeError("the reproducible friction study requires a serial run")
    missing_nodes = set(config.observation_nodes).difference(
        simulation.wn.node_name_list
    )
    if missing_nodes:
        raise ValueError(f"unknown observation nodes: {sorted(missing_nodes)}")
    valve_schedule = configure_valve_closure(
        simulation,
        valve_name=config.valve_name,
        valve_type=config.valve_type,
        time_step_s=float(simulation.time_step),
        start_s=config.valve_start_s,
        end_s=config.valve_end_s,
        initial_setting=config.valve_initial_setting,
        final_setting=config.valve_final_setting,
        curve_settings=config.valve_curve_settings,
        curve_loss_coefficients=config.valve_curve_loss_coefficients,
    )
    simulation.run()
    elapsed_s = time.perf_counter() - started

    time_values = np.asarray(simulation.time_stamps, dtype=float).copy()
    head_by_node = {
        node: np.asarray(simulation.results["node"].head[node], dtype=float).copy()
        for node in config.observation_nodes
    }
    metadata = _run_metadata(
        simulation,
        config,
        friction_model,
        requested_time_step_s,
        case_id,
        case_group,
        iab_options,
        valve_schedule,
    )
    for node, head in head_by_node.items():
        if head.shape != time_values.shape:
            raise RuntimeError(
                f"time/head length mismatch for {node}: {time_values.shape} vs {head.shape}"
            )
        if not np.all(np.isfinite(head)):
            raise RuntimeError(f"non-finite head history for observation node {node}")
    return CaseResult(case_id, metadata, time_values, head_by_node, elapsed_s)


def _software_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for distribution in ("ptsnet", "numpy", "scipy", "numba", "wntr", "matplotlib"):
        try:
            versions[distribution] = version(distribution)
        except PackageNotFoundError:
            versions[distribution] = "not installed"
    return versions


def _hardware_metadata() -> dict[str, Any]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cpu_count": os.cpu_count(),
    }


def _serialize_config(config: StudyConfig) -> dict[str, Any]:
    values = asdict(config)
    values["network_input"] = str(config.network_input)
    for key, value in tuple(values.items()):
        if isinstance(value, tuple):
            values[key] = list(value)
    return values


def _csv_write(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _waveform_rows(cases: list[CaseResult]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        requested = case.metadata["requested"]
        effective = case.metadata["effective"]
        for node, head in case.head_m.items():
            distance = effective["observations"][node]["distance_from_valve_m"]
            for time_s, head_m in zip(case.time_s, head):
                rows.append(
                    {
                        "case_id": case.case_id,
                        "case_group": case.metadata["case_group"],
                        "friction_model": effective["friction_model"],
                        "requested_time_step_s": requested["time_step_s"],
                        "effective_time_step_s": effective["time_step_s"],
                        "time_steps": effective["time_steps"],
                        "iab_normalization": effective["iab_normalization"],
                        "iab_k": effective["iab_k"],
                        "iab_laminar_c_star": effective["iab_laminar_c_star"],
                        "observation_node": node,
                        "distance_from_valve_m": distance,
                        "time_s": float(time_s),
                        "head_m": float(head_m),
                    }
                )
    return rows


ARRIVAL_NOISE_TOLERANCE_ULPS = 512.0


def _arrival_noise_floor_m(head_m: np.ndarray) -> float:
    """Return a round-off floor: 512 float64 epsilons at the head scale.

    The scale is ``max(1 m, max(abs(head)))``. This is a numerical tolerance,
    not a physical head-change threshold.
    """
    head_m = np.asarray(head_m, dtype=np.float64)
    if head_m.size == 0:
        return float("inf")
    head_scale_m = max(1.0, float(np.max(np.abs(head_m))))
    return float(ARRIVAL_NOISE_TOLERANCE_ULPS * np.finfo(np.float64).eps * head_scale_m)


def _arrival_time(
    time_s: np.ndarray, head_m: np.ndarray, threshold_m: float
) -> float | None:
    """Return the first threshold-crossing time, ignoring round-off-only signals.

    Excursions at or below 512 float64 epsilons times the head scale are treated
    as numerical noise. The crossing threshold is also never set below that
    scale-relative numerical floor.
    """
    if threshold_m <= 0.0:
        return None
    time_s = np.asarray(time_s, dtype=float)
    head_m = np.asarray(head_m, dtype=float)
    if head_m.size == 0 or time_s.shape != head_m.shape:
        return None
    noise_floor_m = _arrival_noise_floor_m(head_m)
    deviation = np.abs(head_m - head_m[0])
    if float(np.max(deviation)) <= noise_floor_m:
        return None
    crossing_threshold_m = max(float(threshold_m), noise_floor_m)
    hits = np.flatnonzero(deviation >= crossing_threshold_m)
    if hits.size == 0:
        return None
    index = int(hits[0])
    if index == 0:
        return float(time_s[0])
    low, high = deviation[index - 1], deviation[index]
    if high == low:
        return float(time_s[index])
    fraction = (crossing_threshold_m - low) / (high - low)
    return float(time_s[index - 1] + fraction * (time_s[index] - time_s[index - 1]))


def _refinement_metrics(
    cases_by_model_step: dict[tuple[str, float], CaseResult], config: StudyConfig
) -> list[dict[str, Any]]:
    finest_step = min(config.requested_time_steps_s)
    rows = []
    for friction_model in config.friction_models:
        reference = cases_by_model_step[(friction_model, finest_step)]
        for requested_step in config.requested_time_steps_s:
            if requested_step == finest_step:
                continue
            case = cases_by_model_step[(friction_model, requested_step)]
            for node in config.observation_nodes:
                reference_head = reference.head_m[node]
                actual_head = case.head_m[node]
                reference_on_actual_grid = np.interp(
                    case.time_s, reference.time_s, reference_head
                )
                peak_excursion = float(
                    np.max(np.abs(reference_head - reference_head[0]))
                )
                arrival_noise_floor_m = _arrival_noise_floor_m(reference_head)
                threshold = max(0.05 * peak_excursion, arrival_noise_floor_m)
                case_arrival = _arrival_time(case.time_s, actual_head, threshold)
                reference_arrival = _arrival_time(
                    reference.time_s, reference_head, threshold
                )
                rows.append(
                    {
                        "friction_model": friction_model,
                        "observation_node": node,
                        "requested_time_step_s": requested_step,
                        "effective_time_step_s": case.metadata["effective"][
                            "time_step_s"
                        ],
                        "reference_time_step_s": reference.metadata["effective"][
                            "time_step_s"
                        ],
                        "reference_grid_role": "finest tested numerical reference only",
                        "peak_head_difference_m": float(
                            np.max(actual_head) - np.max(reference_on_actual_grid)
                        ),
                        "waveform_rmse_m": float(
                            np.sqrt(
                                np.mean((actual_head - reference_on_actual_grid) ** 2)
                            )
                        ),
                        "arrival_noise_floor_m": arrival_noise_floor_m,
                        "arrival_threshold_m": threshold,
                        "arrival_time_s": case_arrival,
                        "reference_arrival_time_s": reference_arrival,
                        "arrival_time_difference_s": (
                            None
                            if case_arrival is None or reference_arrival is None
                            else case_arrival - reference_arrival
                        ),
                    }
                )
    return rows


def _parameter_sensitivity_rows(
    baseline: CaseResult, sensitivity_cases: list[CaseResult], config: StudyConfig
) -> list[dict[str, Any]]:
    rows = []
    for case in [baseline, *sensitivity_cases]:
        effective = case.metadata["effective"]
        for node in config.observation_nodes:
            head = case.head_m[node]
            reference_head = baseline.head_m[node]
            rows.append(
                {
                    "case_id": case.case_id,
                    "observation_node": node,
                    "friction_model": effective["friction_model"],
                    "iab_normalization": effective["iab_normalization"],
                    "iab_k": effective["iab_k"],
                    "iab_laminar_c_star": effective["iab_laminar_c_star"],
                    "max_head_difference_from_default_m": float(
                        np.max(head) - np.max(reference_head)
                    ),
                    "waveform_rmse_from_default_m": float(
                        np.sqrt(np.mean((head - reference_head) ** 2))
                    ),
                    "comparison_baseline": baseline.case_id,
                }
            )
    return rows


def _write_plots(
    output_dir: Path,
    cases_by_model_step: dict[tuple[str, float], CaseResult],
    sensitivity_baseline: CaseResult,
    sensitivity_cases: list[CaseResult],
    refinement_rows: list[dict[str, Any]],
    runtime_rows: list[dict[str, Any]],
    config: StudyConfig,
) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "plot generation requires the optional matplotlib dependency"
        ) from error

    written = []
    comparison_step = config.sensitivity_time_step_s
    figure, axes = plt.subplots(
        len(config.observation_nodes),
        1,
        figsize=(10, 3.2 * len(config.observation_nodes)),
        sharex=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for axis, node in zip(axes, config.observation_nodes):
        for friction_model in config.friction_models:
            case = cases_by_model_step[(friction_model, comparison_step)]
            axis.plot(case.time_s, case.head_m[node], label=friction_model)
        axis.set_ylabel(f"{node} head (m)")
        axis.grid(True, alpha=0.25)
        axis.legend()
    axes[-1].set_xlabel("Time (s)")
    figure.suptitle("TNET3 valve closure: friction-model comparison")
    path = output_dir / "model_waveforms.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    written.append(path.name)

    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    selected_node = config.observation_nodes[-1]
    for case in [sensitivity_baseline, *sensitivity_cases]:
        axis.plot(
            case.time_s,
            case.head_m[selected_node],
            label=(
                f"{case.case_id}: {case.metadata['effective']['iab_normalization']}, "
                f"k={case.metadata['effective']['iab_k']}"
            ),
        )
    axis.set(
        title=f"IAB sensitivity at {selected_node}",
        xlabel="Time (s)",
        ylabel="Head (m)",
    )
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize="small")
    path = output_dir / "iab_sensitivity.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    written.append(path.name)

    if refinement_rows:
        figure, axes = plt.subplots(
            1,
            len(config.observation_nodes),
            figsize=(5 * len(config.observation_nodes), 4),
            constrained_layout=True,
        )
        axes = np.atleast_1d(axes)
        for axis, node in zip(axes, config.observation_nodes):
            for model in config.friction_models:
                selected = [
                    row
                    for row in refinement_rows
                    if row["observation_node"] == node
                    and row["friction_model"] == model
                ]
                selected.sort(key=lambda row: row["requested_time_step_s"])
                axis.plot(
                    [row["effective_time_step_s"] for row in selected],
                    [row["waveform_rmse_m"] for row in selected],
                    marker="o",
                    label=model,
                )
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_title(node)
            axis.set_xlabel("Effective time step (s)")
            axis.set_ylabel("RMSE vs finest tested grid (m)")
            axis.grid(True, which="both", alpha=0.25)
            axis.legend()
        path = output_dir / "refinement_rmse.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        written.append(path.name)

    if runtime_rows:
        figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
        labels = [row["friction_model"] for row in runtime_rows]
        medians = [row["median_runtime_s"] for row in runtime_rows]
        lower = [
            row["median_runtime_s"] - row["minimum_runtime_s"] for row in runtime_rows
        ]
        upper = [
            row["maximum_runtime_s"] - row["median_runtime_s"] for row in runtime_rows
        ]
        axis.bar(labels, medians, yerr=np.array([lower, upper]), capsize=4)
        axis.set_ylabel("Total runtime (s), median and range")
        axis.grid(True, axis="y", alpha=0.25)
        path = output_dir / "runtime_comparison.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        written.append(path.name)
    return written


def benchmark_runtime(
    config: StudyConfig,
    *,
    repeats: int | None = None,
    case_prefix: str = "runtime",
) -> list[dict[str, Any]]:
    """Warm each model path, then measure matched serial runs repeatedly."""
    repeats = config.runtime_repeats if repeats is None else repeats
    if repeats < 1:
        raise ValueError("repeats must be at least one")
    rows = []
    for friction_model in config.friction_models:
        warmup = run_case(
            config,
            friction_model,
            requested_time_step_s=config.runtime_time_step_s,
            case_id=f"{case_prefix}-{friction_model}-warmup",
            workspace_name=f"{case_prefix}-{friction_model}-warmup",
            case_group="runtime_warmup",
        )
        measured = [
            run_case(
                config,
                friction_model,
                requested_time_step_s=config.runtime_time_step_s,
                case_id=f"{case_prefix}-{friction_model}-repeat-{index + 1}",
                workspace_name=f"{case_prefix}-{friction_model}-repeat-{index + 1}",
                case_group="runtime_measurement",
            )
            for index in range(repeats)
        ]
        runtimes = np.asarray([case.runtime_s for case in measured], dtype=float)
        steps = measured[0].metadata["effective"]["time_steps"]
        intervals = max(1, len(measured[0].time_s) - 1)
        rows.append(
            {
                "friction_model": friction_model,
                "requested_time_step_s": config.runtime_time_step_s,
                "effective_time_step_s": measured[0].metadata["effective"][
                    "time_step_s"
                ],
                "configured_duration_s": config.duration_s,
                "time_steps": steps,
                "intervals": intervals,
                "nominal_step_count_duration_s": float(
                    steps * measured[0].metadata["effective"]["time_step_s"]
                ),
                "simulated_interval_s": float(
                    measured[0].time_s[-1] - measured[0].time_s[0]
                ),
                "warmup_runtime_s": warmup.runtime_s,
                "repeats": repeats,
                "runtime_samples_s": runtimes.tolist(),
                "median_runtime_s": float(np.median(runtimes)),
                "minimum_runtime_s": float(np.min(runtimes)),
                "maximum_runtime_s": float(np.max(runtimes)),
                "iqr_runtime_s": float(
                    np.percentile(runtimes, 75) - np.percentile(runtimes, 25)
                ),
                "runtime_per_interval_samples_s": (runtimes / intervals).tolist(),
                "median_runtime_per_interval_s": float(np.median(runtimes / intervals)),
                "runtime_conditions": {
                    "process_count": 1,
                    "parallel": False,
                    "save_results": False,
                    "intervals": intervals,
                    "configured_duration_s": config.duration_s,
                    "simulated_interval_s": float(
                        measured[0].time_s[-1] - measured[0].time_s[0]
                    ),
                    "wave_speed_method": config.wave_speed_method,
                    "grid_metadata": measured[0].metadata["effective"]["pipes"],
                },
            }
        )
    return rows


def run_study(
    config: StudyConfig | None = None,
    *,
    output_dir: Path | str | None = None,
    runtime_repeats: int | None = None,
) -> dict[str, Any]:
    """Run model, refinement, IAB sensitivity, and matched runtime experiments."""
    config = StudyConfig() if config is None else config
    destination = default_output_dir() if output_dir is None else Path(output_dir)
    destination = destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    cases_by_model_step: dict[tuple[str, float], CaseResult] = {}
    primary_cases = []
    with temporary_workspace_directory():
        for requested_step in config.requested_time_steps_s:
            for model in config.friction_models:
                case_id = f"grid-{requested_step:g}s-{model}"
                case = run_case(
                    config,
                    model,
                    requested_time_step_s=requested_step,
                    case_id=case_id,
                    workspace_name=case_id,
                    case_group="model_comparison_refinement",
                )
                cases_by_model_step[(model, requested_step)] = case
                primary_cases.append(case)

        sensitivity_baseline = cases_by_model_step[
            ("unsteady", config.sensitivity_time_step_s)
        ]
        sensitivity_specs = (
            ("iab-laminar-cstar-0p000476", {"iab_laminar_c_star": 0.000476}),
            ("iab-k-zero", {"iab_k": 0.0}),
            ("iab-k-0p015-case-example", {"iab_k": CONSTANT_K_EXAMPLE["k"]}),
            ("iab-momentum-source-prefactor", {"iab_normalization": "momentum-source"}),
        )
        sensitivity_cases = []
        for case_id, overrides in sensitivity_specs:
            case = run_case(
                config,
                "unsteady",
                requested_time_step_s=config.sensitivity_time_step_s,
                case_id=case_id,
                workspace_name=case_id,
                case_group="iab_one_factor_sensitivity",
                iab_overrides=overrides,
            )
            sensitivity_cases.append(case)

        runtime_rows = benchmark_runtime(
            config, repeats=runtime_repeats, case_prefix="study-runtime"
        )

    all_cases = [*primary_cases, *sensitivity_cases]
    refinement_rows = _refinement_metrics(cases_by_model_step, config)
    parameter_rows = _parameter_sensitivity_rows(
        sensitivity_baseline, sensitivity_cases, config
    )
    _csv_write(
        destination / "waveforms.csv",
        [
            "case_id",
            "case_group",
            "friction_model",
            "requested_time_step_s",
            "effective_time_step_s",
            "time_steps",
            "iab_normalization",
            "iab_k",
            "iab_laminar_c_star",
            "observation_node",
            "distance_from_valve_m",
            "time_s",
            "head_m",
        ],
        _waveform_rows(all_cases),
    )
    _csv_write(
        destination / "refinement_metrics.csv",
        [
            "friction_model",
            "observation_node",
            "requested_time_step_s",
            "effective_time_step_s",
            "reference_time_step_s",
            "reference_grid_role",
            "peak_head_difference_m",
            "waveform_rmse_m",
            "arrival_noise_floor_m",
            "arrival_threshold_m",
            "arrival_time_s",
            "reference_arrival_time_s",
            "arrival_time_difference_s",
        ],
        refinement_rows,
    )
    _csv_write(
        destination / "iab_sensitivity.csv",
        [
            "case_id",
            "observation_node",
            "friction_model",
            "iab_normalization",
            "iab_k",
            "iab_laminar_c_star",
            "max_head_difference_from_default_m",
            "waveform_rmse_from_default_m",
            "comparison_baseline",
        ],
        parameter_rows,
    )
    _csv_write(
        destination / "runtime_summary.csv",
        [
            "friction_model",
            "requested_time_step_s",
            "effective_time_step_s",
            "configured_duration_s",
            "time_steps",
            "intervals",
            "nominal_step_count_duration_s",
            "simulated_interval_s",
            "warmup_runtime_s",
            "repeats",
            "runtime_samples_s",
            "median_runtime_s",
            "minimum_runtime_s",
            "maximum_runtime_s",
            "iqr_runtime_s",
            "runtime_per_interval_samples_s",
            "median_runtime_per_interval_s",
            "runtime_conditions",
        ],
        [
            {
                **row,
                "runtime_samples_s": json.dumps(row["runtime_samples_s"]),
                "runtime_conditions": json.dumps(row["runtime_conditions"]),
            }
            for row in runtime_rows
        ],
    )
    plots = _write_plots(
        destination,
        cases_by_model_step,
        sensitivity_baseline,
        sensitivity_cases,
        refinement_rows,
        runtime_rows,
        config,
    )

    metadata = {
        "study_id": "PTSNet TNET3 friction-model sensitivity",
        "scope_note": SCOPE_NOTE,
        "config": _serialize_config(config),
        "software_versions": _software_versions(),
        "hardware": _hardware_metadata(),
        "runtime_conditions": {
            "parallel": False,
            "process_count": 1,
            "save_results": False,
            "warmup_runs_per_model": 1,
            "measured_repeats_per_model": runtime_rows[0]["repeats"],
            "runtime_models_matched": list(config.friction_models),
            "runtime_requested_time_step_s": config.runtime_time_step_s,
            "runtime_configured_duration_s": config.duration_s,
            "runtime_time_steps": runtime_rows[0]["time_steps"],
            "runtime_intervals": runtime_rows[0]["intervals"],
            "runtime_simulated_interval_s": runtime_rows[0]["simulated_interval_s"],
        },
        "arrival_detection": {
            "fraction_of_reference_peak_excursion": 0.05,
            "numerical_noise_floor_m": (
                "512 * float64_epsilon * max(1 m, max(abs(head_m)))"
            ),
            "rule": (
                "Return no arrival when total excursion is at or below the floor; "
                "the crossing threshold is at least the scale-relative floor."
            ),
        },
        "constant_k_example": CONSTANT_K_EXAMPLE,
        "normalization_note": (
            "momentum-source is a prefactor-only k/g sensitivity using the same "
            "spatial sign operator; it is not an exact reproduction of Jensen et al.'s "
            "full equation or stencil."
        ),
        "cases": [case.metadata for case in all_cases],
        "runtime_summary": runtime_rows,
        "generated_files": [
            "waveforms.csv",
            "refinement_metrics.csv",
            "iab_sensitivity.csv",
            "runtime_summary.csv",
            *plots,
        ],
        "results_are_simulated_not_observed": True,
        "output_directory": str(destination),
    }
    metadata_path = destination / "study_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "output_dir": str(destination),
        "metadata_file": str(metadata_path),
        "case_count": len(all_cases),
        "runtime_models": list(config.friction_models),
        "generated_files": metadata["generated_files"] + [metadata_path.name],
    }


def default_output_dir() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "ptsnet" / "tnet3-friction-study"


def smoke_config() -> StudyConfig:
    """Return the intentionally short configuration used by ``--smoke``."""
    return StudyConfig(
        duration_s=0.12,
        requested_time_steps_s=(0.01, 0.005),
        valve_start_s=0.02,
        valve_end_s=0.06,
        sensitivity_time_step_s=0.005,
        runtime_time_step_s=0.005,
        runtime_repeats=1,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="destination for generated CSV/JSON/PNG files (default: user cache)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="measured runtime repetitions per friction model (default: 3)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="use a short duration and two coarse grids for a lightweight end-to-end run",
    )
    args = parser.parse_args(argv)
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be at least one")

    config = StudyConfig()
    if args.smoke:
        config = smoke_config()
    if args.repeats is not None:
        config = replace(config, runtime_repeats=args.repeats)
    print(
        json.dumps(
            run_study(config, output_dir=args.output_dir, runtime_repeats=args.repeats),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
