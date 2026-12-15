"""Darcy--Weisbach and IAB friction calculations."""

from __future__ import annotations

import numpy as np
from numba import njit

from ptsnet.simulation.constants import G

KINEMATIC_VISCOSITY = 1.004e-6  # m²/s; water near 20 °C
_MAX_FLOAT = np.finfo(np.float64).max


@njit(cache=True)
def _darcy_friction_factor_scalar(reynolds: float, relative_roughness: float) -> float:
    if reynolds <= 0.0:
        return 0.0
    if reynolds <= 2000.0:
        return 64.0 / reynolds
    if reynolds >= 4000.0:
        return 0.25 / np.log10(relative_roughness / 3.7 + 5.74 / reynolds**0.9) ** 2

    ab = 3.28895476345399058690e-03
    ac = -5.14214965799093883760e-03
    a9 = -8.68588963806503655300e-01
    y2 = relative_roughness / 3.7 + ab
    y3 = a9 * np.log(y2)
    fa = 1.0 / y3**2
    fb = (2.0 + ac / (y2 * y3)) * fa
    r = reynolds / 2000.0
    x1 = 7.0 * fa - fb
    x2 = 0.128 - 17.0 * fa + 2.5 * fb
    x3 = -0.128 + 13.0 * fa - 2.0 * fb
    x4 = 0.032 - 3.0 * fa + 0.5 * fb
    return x1 + r * (x2 + r * (x3 + r * x4))


@njit(cache=True)
def _calibrate_transition_roughness(
    initial_friction_factor: float,
    reynolds: float,
) -> float:
    if initial_friction_factor < _darcy_friction_factor_scalar(
        reynolds, 0.0
    ) or initial_friction_factor > _darcy_friction_factor_scalar(reynolds, 1.0):
        return -1.0
    lower = 0.0
    upper = 1.0
    for _ in range(64):
        midpoint = (lower + upper) / 2.0
        if _darcy_friction_factor_scalar(reynolds, midpoint) < initial_friction_factor:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2.0


def darcy_friction_factor(
    reynolds: float | np.ndarray,
    relative_roughness: float | np.ndarray,
) -> float | np.ndarray:
    """Return EPANET-style Darcy friction factors for local Reynolds numbers.

    The laminar regime uses ``64/Re``, the turbulent regime uses the
    Swamee–Jain approximation, and the transition regime uses EPANET 2.2's
    Dunlop cubic interpolation. Reynolds number is non-negative; zero flow
    returns a zero factor so that the resulting drag is zero.
    """
    reynolds_array, roughness_array = np.broadcast_arrays(
        np.asarray(reynolds, dtype=float),
        np.asarray(relative_roughness, dtype=float),
    )
    if np.any(~np.isfinite(reynolds_array)) or np.any(reynolds_array < 0.0):
        raise ValueError("Reynolds number must be finite and non-negative")
    if np.any(~np.isfinite(roughness_array)) or np.any(roughness_array < 0.0):
        raise ValueError("relative roughness must be finite and non-negative")

    factors = np.zeros(reynolds_array.shape, dtype=float)
    laminar = (reynolds_array > 0.0) & (reynolds_array <= 2000.0)
    factors[laminar] = 64.0 / reynolds_array[laminar]

    turbulent = reynolds_array >= 4000.0
    turbulent_reynolds = reynolds_array[turbulent]
    turbulent_roughness = roughness_array[turbulent]
    factors[turbulent] = (
        0.25 / np.log10(turbulent_roughness / 3.7 + 5.74 / turbulent_reynolds**0.9) ** 2
    )

    transitional = (reynolds_array > 2000.0) & (reynolds_array < 4000.0)
    if np.any(transitional):
        # Constants and interpolation are from EPANET 2.2's implementation of
        # Dunlop's cubic Moody-diagram interpolation.
        ab = 3.28895476345399058690e-03
        ac = -5.14214965799093883760e-03
        a9 = -8.68588963806503655300e-01
        relative = roughness_array[transitional]
        y2 = relative / 3.7 + ab
        y3 = a9 * np.log(y2)
        fa = 1.0 / y3**2
        fb = (2.0 + ac / (y2 * y3)) * fa
        r = reynolds_array[transitional] / 2000.0
        x1 = 7.0 * fa - fb
        x2 = 0.128 - 17.0 * fa + 2.5 * fb
        x3 = -0.128 + 13.0 * fa - 2.0 * fb
        x4 = 0.032 - 3.0 * fa + 0.5 * fb
        factors[transitional] = x1 + r * (x2 + r * (x3 + r * x4))

    if factors.ndim == 0:
        return float(factors)
    return factors


def calibrate_relative_roughness(
    initial_friction_factor: float,
    reynolds: float,
    diameter: float,
    input_roughness: float | None,
) -> float:
    """Calibrate relative roughness to PTSNet's initial steady factor.

    Input roughness and diameter are in metres. In the laminar regime, or
    when no non-negative roughness can reproduce the initial factor, the
    supplied roughness is retained when available; otherwise a smooth-pipe
    assumption (zero relative roughness) is returned. The initial steady
    factor itself is preserved separately by the solver for its first step.
    """
    if not np.isfinite(diameter) or diameter <= 0.0:
        raise ValueError("pipe diameter must be finite and positive")
    if input_roughness is not None and (
        not np.isfinite(input_roughness) or input_roughness < 0.0
    ):
        raise ValueError("Darcy roughness must be finite and non-negative")

    input_relative_roughness = (
        0.0 if input_roughness is None else input_roughness / diameter
    )
    if (
        not np.isfinite(initial_friction_factor)
        or initial_friction_factor <= 0.0
        or not np.isfinite(reynolds)
        or reynolds <= 2000.0
    ):
        return float(input_relative_roughness)

    if reynolds >= 4000.0:
        relative_roughness = 3.7 * (
            10.0 ** (-0.5 / np.sqrt(initial_friction_factor)) - 5.74 / reynolds**0.9
        )
        if 0.0 <= relative_roughness <= 1.0:
            return float(relative_roughness)
        return float(input_relative_roughness)

    relative_roughness = _calibrate_transition_roughness(
        initial_friction_factor,
        reynolds,
    )
    if relative_roughness < 0.0:
        return float(input_relative_roughness)
    return float(relative_roughness)


@njit(cache=True)
def quasi_steady_resistance(
    flowrate: np.ndarray,
    diameter: np.ndarray,
    area: np.ndarray,
    dx: np.ndarray,
    relative_roughness: np.ndarray,
) -> np.ndarray:
    """Return pointwise MOC resistance coefficients for the current flow.

    ``flowrate`` is signed; Reynolds number depends on its magnitude while
    the MOC kernel retains the sign through its existing characteristic
    equations. The returned resistance has units consistent with PTSNet's
    ``R * abs(Q)`` characteristic term.
    """
    resistance = np.empty(flowrate.shape, dtype=np.float64)
    for point in range(flowrate.size):
        flow_magnitude = abs(flowrate[point])
        velocity = flow_magnitude / area[point]
        reynolds = abs(velocity) * diameter[point] / KINEMATIC_VISCOSITY
        if reynolds <= 2000.0:
            damping = (
                32.0
                * KINEMATIC_VISCOSITY
                * dx[point]
                / (G * diameter[point] ** 2 * area[point])
            )
        else:
            factor = _darcy_friction_factor_scalar(
                reynolds,
                relative_roughness[point],
            )
            damping = (
                factor
                * dx[point]
                / (2.0 * G * diameter[point] * area[point] ** 2)
                * flow_magnitude
            )
        if flow_magnitude == 0.0:
            resistance[point] = 0.0
        elif flow_magnitude < damping / _MAX_FLOAT:
            resistance[point] = _MAX_FLOAT
        else:
            resistance[point] = damping / flow_magnitude
    return resistance


@njit(cache=True)
def quasi_steady_damping_coefficient(
    flowrate: np.ndarray,
    diameter: np.ndarray,
    area: np.ndarray,
    dx: np.ndarray,
    relative_roughness: np.ndarray,
) -> np.ndarray:
    """Return the finite MOC damping coefficient for local flow conditions.

    Unlike Darcy resistance itself, this coefficient has a finite laminar
    limit at zero flow. It depends on flow magnitude, so the value is identical
    for either flow direction and remains continuous through reversal.
    """
    damping = np.empty(flowrate.shape, dtype=np.float64)
    for point in range(flowrate.size):
        flow_magnitude = abs(flowrate[point])
        velocity = flow_magnitude / area[point]
        reynolds = velocity * diameter[point] / KINEMATIC_VISCOSITY
        if reynolds <= 2000.0:
            damping[point] = (
                32.0
                * KINEMATIC_VISCOSITY
                * dx[point]
                / (G * diameter[point] ** 2 * area[point])
            )
        else:
            factor = _darcy_friction_factor_scalar(
                reynolds,
                relative_roughness[point],
            )
            damping[point] = (
                factor
                * dx[point]
                / (2.0 * G * diameter[point] * area[point] ** 2)
                * flow_magnitude
            )
    return damping


def _validate_iab_scalar(value: float, name: str, *, allow_zero: bool) -> float:
    """Return a validated finite real-valued IAB scalar."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.number))
        or not np.isrealobj(value)
    ):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        numeric_value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real scalar") from error
    if not np.isfinite(numeric_value) or (
        numeric_value < 0.0 if allow_zero else numeric_value <= 0.0
    ):
        comparison = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {comparison}")
    return numeric_value


@njit(cache=True)
def _vardy_shear_decay_coefficient_scalar(
    reynolds: float, laminar_c_star: float
) -> float:
    """Return Vardy's coefficient for a non-negative Reynolds number."""
    if reynolds <= 2000.0:
        return laminar_c_star
    return 7.41 / reynolds ** np.log10(14.3 / reynolds**0.05)


def vardy_shear_decay_coefficient(
    reynolds: float | np.ndarray, *, laminar_c_star: float = 0.00476
) -> float | np.ndarray:
    """Return the Vardy shear-decay coefficient used by PTSNet's IAB model.

    The laminar branch (including zero flow) uses ``laminar_c_star``; the
    turbulent branch retains ``7.41 / Re**log10(14.3 / Re**0.05)``.
    """
    laminar_c_star = _validate_iab_scalar(
        laminar_c_star, "iab_laminar_c_star", allow_zero=False
    )
    reynolds_array = np.asarray(reynolds, dtype=float)
    if np.any(~np.isfinite(reynolds_array)) or np.any(reynolds_array < 0.0):
        raise ValueError("Reynolds number must be finite and non-negative")
    coefficients = np.empty(reynolds_array.shape, dtype=float)
    laminar = reynolds_array <= 2000.0
    coefficients[laminar] = laminar_c_star
    turbulent = ~laminar
    turbulent_reynolds = reynolds_array[turbulent]
    coefficients[turbulent] = 7.41 / turbulent_reynolds ** np.log10(
        14.3 / turbulent_reynolds**0.05
    )
    if coefficients.ndim == 0:
        return float(coefficients)
    return coefficients


@njit(cache=True)
def _iab_friction_gradient_kernel(
    velocity: np.ndarray,
    previous_velocity: np.ndarray,
    diameter: np.ndarray,
    wave_speed: np.ndarray,
    dx: np.ndarray,
    time_step: float,
    point_indices: np.ndarray,
    pipe_indices: np.ndarray,
    first_step: bool,
    iab_k: float,
    use_iab_k: bool,
    laminar_c_star: float,
    momentum_source_normalization: bool,
) -> np.ndarray:
    spatial_gradient = np.zeros_like(velocity)
    for point in range(velocity.size):
        has_left = (
            point > 0
            and pipe_indices[point - 1] == pipe_indices[point]
            and point_indices[point - 1] + 1 == point_indices[point]
        )
        has_right = (
            point + 1 < velocity.size
            and pipe_indices[point + 1] == pipe_indices[point]
            and point_indices[point] + 1 == point_indices[point + 1]
        )
        if has_left and has_right:
            spatial_gradient[point] = (velocity[point + 1] - velocity[point - 1]) / (
                2.0 * dx[point]
            )
        elif has_right:
            spatial_gradient[point] = (velocity[point + 1] - velocity[point]) / dx[
                point
            ]
        elif has_left:
            spatial_gradient[point] = (velocity[point] - velocity[point - 1]) / dx[
                point
            ]

    gradients = np.empty_like(velocity)
    for point in range(velocity.size):
        if first_step:
            temporal_acceleration = 0.0
        else:
            temporal_acceleration = (
                velocity[point] - previous_velocity[point]
            ) / time_step

        if use_iab_k:
            k = iab_k
        else:
            reynolds = abs(velocity[point]) * diameter[point] / KINEMATIC_VISCOSITY
            coefficient = _vardy_shear_decay_coefficient_scalar(
                reynolds, laminar_c_star
            )
            k = np.sqrt(coefficient) / 2.0
        normalization_factor = 2.0 if momentum_source_normalization else 1.0
        gradients[point] = (
            (k / (2.0 * G))
            * normalization_factor
            * (
                temporal_acceleration
                - wave_speed[point]
                * np.sign(velocity[point])
                * abs(spatial_gradient[point])
            )
        )
    return gradients


def iab_friction_gradient(
    velocity: np.ndarray,
    previous_velocity: np.ndarray,
    diameter: np.ndarray,
    wave_speed: np.ndarray,
    dx: np.ndarray,
    time_step: float,
    point_indices: np.ndarray,
    pipe_indices: np.ndarray,
    *,
    first_step: bool = False,
    iab_normalization: str = "friction-factor",
    iab_k: float | None = None,
    iab_laminar_c_star: float = 0.00476,
) -> np.ndarray:
    """Calculate local Vítkovský-modified Brunone friction gradients.

    Velocities are in m/s, lengths in m, time in s, and the returned
    friction gradient is dimensionless (m of head loss per m of pipe). The
    temporal derivative is a backward difference; the spatial derivative is
    centered within each pipe, with a one-sided stencil at pipe ends. Point
    arrays must be sorted by their global point indices and include the
    neighboring points required by these local stencils. The default
    ``friction-factor`` normalization uses ``k/(2g)``;
    ``momentum-source`` uses ``k/g`` with the same spatial sign operator. This
    is a prefactor sensitivity, not an exact reproduction of Jensen et al.'s
    complete equation, stencil, and sign convention. ``iab_k`` overrides the
    Reynolds-dependent value at every point; zero removes the IAB source.
    """
    if not isinstance(iab_normalization, str) or iab_normalization not in (
        "friction-factor",
        "momentum-source",
    ):
        raise ValueError(
            "iab_normalization must be 'friction-factor' or 'momentum-source'"
        )
    if iab_k is not None:
        iab_k = _validate_iab_scalar(iab_k, "iab_k", allow_zero=True)
    iab_laminar_c_star = _validate_iab_scalar(
        iab_laminar_c_star, "iab_laminar_c_star", allow_zero=False
    )

    velocity = np.asarray(velocity, dtype=float)
    previous_velocity = np.asarray(previous_velocity, dtype=float)
    diameter = np.asarray(diameter, dtype=float)
    wave_speed = np.asarray(wave_speed, dtype=float)
    dx = np.asarray(dx, dtype=float)
    point_indices = np.asarray(point_indices, dtype=np.int64)
    pipe_indices = np.asarray(pipe_indices, dtype=np.int64)
    arrays = (
        velocity,
        previous_velocity,
        diameter,
        wave_speed,
        dx,
        point_indices,
        pipe_indices,
    )
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("IAB point inputs must be one-dimensional arrays")
    if any(array.shape != velocity.shape for array in arrays[1:]):
        raise ValueError("IAB point inputs must have matching shapes")
    if time_step <= 0.0 or not np.isfinite(time_step):
        raise ValueError("time_step must be finite and positive")
    if np.any(diameter <= 0.0) or np.any(dx <= 0.0):
        raise ValueError("pipe diameter and point spacing must be positive")
    if np.any(np.diff(point_indices) <= 0):
        raise ValueError("point_indices must be strictly increasing")

    return _iab_friction_gradient_kernel(
        velocity,
        previous_velocity,
        diameter,
        wave_speed,
        dx,
        time_step,
        point_indices,
        pipe_indices,
        first_step,
        0.0 if iab_k is None else iab_k,
        iab_k is not None,
        iab_laminar_c_star,
        iab_normalization == "momentum-source",
    )
