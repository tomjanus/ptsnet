"""Darcy--Weisbach friction calculations for quasi-steady simulations."""

from __future__ import annotations

import numpy as np
from numba import njit

from ptsnet.simulation.constants import G

KINEMATIC_VISCOSITY = 1.004e-6  # m²/s; water near 20 °C


@njit(cache=True)
def _darcy_friction_factor_scalar(reynolds: float, relative_roughness: float) -> float:
    if reynolds <= 0.0:
        return 0.0
    if reynolds <= 2000.0:
        return 64.0 / reynolds
    if reynolds >= 4000.0:
        return 0.25 / np.log10(
            relative_roughness / 3.7 + 5.74 / reynolds**0.9
        ) ** 2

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
    if (
        initial_friction_factor < _darcy_friction_factor_scalar(reynolds, 0.0)
        or initial_friction_factor > _darcy_friction_factor_scalar(reynolds, 1.0)
    ):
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
    factors[turbulent] = 0.25 / np.log10(
        turbulent_roughness / 3.7 + 5.74 / turbulent_reynolds**0.9
    ) ** 2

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
            10.0 ** (-0.5 / np.sqrt(initial_friction_factor))
            - 5.74 / reynolds**0.9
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
        velocity = flowrate[point] / area[point]
        reynolds = abs(velocity) * diameter[point] / KINEMATIC_VISCOSITY
        factor = _darcy_friction_factor_scalar(
            reynolds,
            relative_roughness[point],
        )
        resistance[point] = (
            factor
            * dx[point]
            / (2.0 * G * diameter[point] * area[point] ** 2)
        )
    return resistance
