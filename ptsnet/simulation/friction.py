"""Darcy--Weisbach and IAB friction calculations."""

from __future__ import annotations

import numpy as np
from numba import njit

from ptsnet.simulation.constants import G

KINEMATIC_VISCOSITY = 1.004e-6  # m²/s; water near 20 °C
_MAX_FLOAT = np.finfo(np.float64).max


@njit(cache=True)
def _darcy_friction_factor_scalar(reynolds: float, relative_roughness: float) -> float:
    r"""Evaluate the Darcy–Weisbach friction factor.

    Parameters
    ----------
    reynolds : float
        Reynolds number, Re.
    relative_roughness : float
        Dimensionless relative roughness, epsilon/D.

    Returns
    -------
    float
        Darcy friction factor. The implementation returns zero for Re <= 0,
        making the corresponding zero-flow drag zero.

    Notes
    -----
    Following EPANET 2.2 (Rossman et al., 2020), including the
    Swamee–Jain approximation, this helper uses these regimes:

    .. math::

       f =
       \begin{cases}
       64/Re, & 0 < Re \le 2000,\\
       f_{\mathrm{Dunlop}}, & 2000 < Re < 4000,\\
       0.25\left[\log_{10}\left(\frac{\epsilon/D}{3.7}
       + \frac{5.74}{Re^{0.9}}\right)\right]^{-2}, & Re \ge 4000.
       \end{cases}

    In the transition regime region (2000 < Re < 4000) the intermediate terms and interpolated
    value are derived from the Moody Diagram (Dunlop 1991)

    Inputs are expected to be finite and non-negative; the public wrapper
    performs validation.

    References
    ----------
    * Rossman, L. A., et al. (2020). *EPANET 2.2 User Manual*,
       EPA/600/R-20/133, §§3.3 and 13.1. Documents the regime equations and
       EPANET implementation.
       https://usepa.github.io/EPANET2.2/12_analysis_algorithms.html
    * Swamee, P. K., and Jain, A. K. (1976). “Explicit Equations for
       Pipe-Flow Problems.” *Journal of the Hydraulics Division*, 102(5),
       657–664. https://doi.org/10.1061/JYCEAJ.0004542
    """
    if reynolds <= 0.0:
        return 0.0
    if reynolds <= 2000.0:
        return 64.0 / reynolds
    if reynolds >= 4000.0:
        # For fully turbulent flow we use Swamee and Jain approximation to the Colebrook - White equation (Bhave, 1991) 
        return 0.25 / np.log10(relative_roughness / 3.7 + 5.74 / reynolds**0.9) ** 2

    # For transitional flow f is computed using a cubic interpolation formula derived from the Moody Diagram 
    # by Dunlop (1991) - copied from https://usepa.github.io/EPANET2.2/12_analysis_algorithms.html
    aa = -1.5634601348517065795
    ab = 3.28895476345399058690e-03
    r = reynolds / 2000.0
    y2 = relative_roughness / 3.7 + ab
    y3 = -2 * np.log10(y2)
    fa = 1.0 / y3**2
    fb = fa * (2 - (aa*ab)/(y2*y3))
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
    r"""Invert the transition regime (2000 < Re < 4000) friction-factor interpolation by bisection.

    Parameters
    ----------
    initial_friction_factor : float
        Target Darcy factor, f0.
    reynolds : float
        Reynolds number in the ransition regime (2000 < Re < 4000).

    Returns
    -------
    float
        Relative roughness in [0, 1], or -1.0 when the target factor cannot
        be attained over that interval.

    Notes
    -----
    Solve the following inverse problem using 64 bisection iterations:

    .. math::

       f_{\mathrm{Dunlop}}(Re,\epsilon/D)=f_0,
       \qquad 0\le\epsilon/D\le1.

    The bounded interval is a numerical calibration choice, not a physical
    limit on roughness.

    References
    ----------
    * Rossman, L. A., et al. (2020). *EPANET 2.2 User Manual*,
       EPA/600/R-20/133, §13.1.
       https://usepa.github.io/EPANET2.2/12_analysis_algorithms.html
    """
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
    r"""Compute Darcy friction factors using EPANET 2.2 regime correlations.

    Parameters
    ----------
    reynolds : float or numpy.ndarray
        Non-negative Reynolds number(s).
    relative_roughness : float or numpy.ndarray
        Non-negative dimensionless relative roughness, epsilon/D. Inputs are
        broadcast using NumPy broadcasting rules.

    Returns
    -------
    float or numpy.ndarray
        Darcy friction factor(s). Scalar broadcast input returns a float;
        otherwise the result has the broadcast shape.

    Raises
    ------
    ValueError
        If either input contains a non-finite or negative value.

    Notes
    -----
    The laminar and turbulent factors are

    .. math::

       f =
       \begin{cases}
       64/Re, & 0 < Re \le 2000,\\
       0.25\left[\log_{10}\left(\frac{\epsilon/D}{3.7}
       + \frac{5.74}{Re^{0.9}}\right)\right]^{-2}, & Re \ge 4000.
       \end{cases}

    For 2000 < Re < 4000, EPANET 2.2 (Rossman et al., 2020) uses a
    cubic Moody-diagram interpolation attributed to Dunlop. 

    The laminar branch includes Re=2000;
    the turbulent branch includes Re=4000. At zero Reynolds number this
    implementation returns f=0 as a zero-flow convention; it does not
    represent a finite Darcy factor at rest. In a pipe coordinate directed
    with positive velocity, the signed Darcy–Weisbach friction gradient is

    .. math::

       J_{\mathrm{D}}=\frac{fV|V|}{2gD}.

    This function returns the factor f; the steady model holds its initialized
    value fixed, while quasi-steady mode updates it with local Reynolds number.
    Unsteady mode adds the IAB source to that quasi-steady contribution.

    References
    ----------
    * Rossman, L. A., et al. (2020). *EPANET 2.2 User Manual*,
       EPA/600/R-20/133, §§3.3 and 13.1.
       https://usepa.github.io/EPANET2.2/12_analysis_algorithms.html
    * Swamee, P. K., and Jain, A. K. (1976). “Explicit Equations for
       Pipe-Flow Problems.” *Journal of the Hydraulics Division*, 102(5),
       657–664. https://doi.org/10.1061/JYCEAJ.0004542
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
        aa = -1.5634601348517065795
        ab = 3.28895476345399058690e-03
        relative = roughness_array[transitional]
        r = reynolds_array[transitional] / 2000.0
        y2 = relative / 3.7 + ab
        y3 = -2 * np.log10(y2)
        fa = 1.0 / y3**2
        fb = fa * (2 - (aa*ab)/(y2*y3))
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
    r"""Calibrate relative roughness to reproduce the initial Darcy factor.

    Parameters
    ----------
    initial_friction_factor : float
        Initial Darcy factor. Calibration is attempted only when it is finite
        and positive.
    reynolds : float
        Initial Reynolds number; roughness calibration is attempted only for
        Re > 2000.
    diameter : float
        Pipe internal diameter in metres.
    input_roughness : float or None
        Darcy–Weisbach absolute roughness in metres, when available. None
        selects the smooth-pipe fallback.

    Returns
    -------
    float
        Calibrated dimensionless relative roughness, epsilon/D.

    Raises
    ------
    ValueError
        If diameter is not finite and positive, or supplied roughness is
        non-finite or negative.

    Notes
    -----
    For Re >= 4000, the Swamee–Jain formula (Swamee and Jain, 1976) is
    inverted analytically:

    .. math::

       \frac{\epsilon}{D}
       = 3.7\left(10^{-0.5/\sqrt{f_0}}-\frac{5.74}{Re^{0.9}}\right).

    In the transitional regime the EPANET/Dunlop relation is inverted
    numerically. In the laminar regime, or when no admissible roughness
    reproduces the initial factor, the supplied absolute roughness divided
    by diameter is returned. Without input roughness, the fallback is a
    smooth pipe. The solver preserves the initial steady factor separately
    for its first step.

    References
    ----------
    * Rossman, L. A., et al. (2020). *EPANET 2.2 User Manual*,
       EPA/600/R-20/133, §13.1.
       https://usepa.github.io/EPANET2.2/12_analysis_algorithms.html
    * Bentley Systems. *HAMMER CONNECT Edition Help*, “Quasi-Steady
       Friction.”
       https://docs.bentley.com/LiveContent/web/Bentley%20HAMMER%20SS6-v1/en/GUID-47F20F66-BB49-4D69-95F4-EE4BFE33FFB1.html
    * Swamee, P. K., and Jain, A. K. (1976). “Explicit Equations for
       Pipe-Flow Problems.” *Journal of the Hydraulics Division*, 102(5),
       657–664. https://doi.org/10.1061/JYCEAJ.0004542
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
    r"""Compute pointwise Darcy resistance coefficients for an MOC update.

    Parameters
    ----------
    flowrate : numpy.ndarray
        Signed pipe-point flow rates, Q, in m^3/s.
    diameter : numpy.ndarray
        Pipe diameters, D, in metres.
    area : numpy.ndarray
        Pipe cross-sectional areas, A, in m^2.
    dx : numpy.ndarray
        Point spacings, delta x, in metres.
    relative_roughness : numpy.ndarray
        Dimensionless local relative roughness, epsilon/D.

    Returns
    -------
    numpy.ndarray
        Resistance coefficient(s) R, with the input point-array shape.
        The characteristic term uses R*abs(Q); the solver's characteristic
        equations preserve the flow-direction sign.

    Notes
    -----
    Following the EPANET Darcy–Weisbach implementation (Rossman et al.,
    2020), the magnitude velocity and Reynolds number use PTSNet's fixed
    kinematic-viscosity default. The coefficient is arranged from the
    Darcy–Weisbach factor as

    .. math::

       |V|=|Q|/A, \qquad Re=|V|D/\nu.

    .. math::

       R = \frac{f\,\Delta x}{2gDA^2}.

    In laminar flow its coefficient-level product has the finite value

    .. math::

       R|Q| = \frac{32\nu\,\Delta x}{gD^2A}.

    At exactly zero flow this function stores R=0; the damping-coefficient
    helper computes the finite limiting MOC coefficient. If division by a
    very small nonzero flow could overflow, the result is capped at the
    largest finite floating-point value.

    References
    ----------
    * Rossman, L. A., et al. (2020). *EPANET 2.2 User Manual*,
       EPA/600/R-20/133, §§3.3 and 13.1.
       https://usepa.github.io/EPANET2.2/12_analysis_algorithms.html
    * Riaño-Briceño, G., Sela, L., and Hodges, B. R. (2022).
       “Distributed and vectorized method of characteristics for fast
       transient simulations in water distribution systems.”
       *Computer-Aided Civil and Infrastructure Engineering*, 37, 163–184.
       https://doi.org/10.1111/mice.12709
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
    r"""Compute the pointwise MOC damping coefficient R*abs(Q).

    Parameters
    ----------
    flowrate : numpy.ndarray
        Signed pipe-point flow rates, Q, in m^3/s.
    diameter : numpy.ndarray
        Pipe diameters, D, in metres.
    area : numpy.ndarray
        Pipe cross-sectional areas, A, in m^2.
    dx : numpy.ndarray
        Point spacings, delta x, in metres.
    relative_roughness : numpy.ndarray
        Dimensionless relative roughness, epsilon/D.

    Returns
    -------
    numpy.ndarray
        Pointwise coefficient R*abs(Q), with units of s/m^2 and the input
        shape. The coefficient depends on flow magnitude and is the same for
        either flow direction.

    Notes
    -----
    For Reynolds number at or below 2000, the EPANET laminar factor
    branch (Rossman et al., 2020) evaluates the coefficient directly,
    including at zero flow. Reynolds number is

    .. math::

       Re=|Q|D/(A\nu).

    .. math::

       R|Q| = \frac{32\nu\,\Delta x}{gD^2A}.

    Above the laminar range, the EPANET Darcy factor is used:

    .. math::

       R|Q| = \frac{f\,\Delta x\,|Q|}{2gDA^2}.

    Computing the product directly avoids forming an infinite Darcy
    resistance at zero flow and preserves its finite laminar limit through
    flow reversal.

    References
    ----------
    * Rossman, L. A., et al. (2020). *EPANET 2.2 User Manual*,
       EPA/600/R-20/133, §§3.3 and 13.1.
       https://usepa.github.io/EPANET2.2/12_analysis_algorithms.html
    * Riaño-Briceño, G., Sela, L., and Hodges, B. R. (2022).
       “Distributed and vectorized method of characteristics for fast
       transient simulations in water distribution systems.”
       *Computer-Aided Civil and Infrastructure Engineering*, 37, 163–184.
       https://doi.org/10.1111/mice.12709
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
    r"""Validate and convert one scalar IAB parameter.

    Parameters
    ----------
    value : float
        Value to validate. Booleans and non-real values are not accepted.
    name : str
        Parameter name used in the validation error message.
    allow_zero : bool
        If true, accept zero as well as positive values; otherwise require a
        strictly positive value.

    Returns
    -------
    float
        Validated value converted to a built-in floating-point scalar.

    Raises
    ------
    ValueError
        If value is not a finite real scalar or violates the selected
        positivity constraint.
    """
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
    r"""Evaluate the scalar Vardy shear-decay coefficient.

    Parameters
    ----------
    reynolds : float
        Non-negative Reynolds number, Re.
    laminar_c_star : float
        Positive laminar value of C-star.

    Returns
    -------
    float
        Shear-decay coefficient C-star.

    Notes
    -----
    The implementation uses the specified laminar value through Re=2000
    and the Vardy and Brown (1995) turbulent relation above it:

    .. math::

       C^* =
       \begin{cases}
       C^*_{\mathrm{lam}}, & Re \le 2000,\\
       \displaystyle\frac{7.41}
       {Re^{\log_{10}(14.3/Re^{0.05})}}, & Re > 2000.
       \end{cases}

    The laminar constant is an implementation parameter; PTSNet defaults to
    0.00476. Jensen et al. report a different laminar value in the
    main-text equation than in their appendix implementation.

    References
    ----------
    * Vardy, A. E., and Brown, J. M. B. (1995). “Transient, Turbulent,
       Smooth Pipe Friction.” *Journal of Hydraulic Research*, 33(4),
       435–456. https://doi.org/10.1080/00221689509498654
    * Jensen, R. K., et al. (2018). “Implementation and Validation of a
       Free Open Source 1D Water Hammer Code.” *Fluids*, 3(3), 64.
       https://doi.org/10.3390/fluids3030064
    """
    if reynolds <= 2000.0:
        return laminar_c_star
    return 7.41 / reynolds ** np.log10(14.3 / reynolds**0.05)


def vardy_shear_decay_coefficient(
    reynolds: float | np.ndarray, *, laminar_c_star: float = 0.00476
) -> float | np.ndarray:
    r"""Compute Vardy's shear-decay coefficient for scalar or array input.

    Parameters
    ----------
    reynolds : float or numpy.ndarray
        Non-negative Reynolds number(s).
    laminar_c_star : float, optional
        Positive laminar value of C-star, defaulting to 0.00476.

    Returns
    -------
    float or numpy.ndarray
        Shear-decay coefficient(s), with the same shape as the input; scalar
        input returns a scalar.

    Raises
    ------
    ValueError
        If Reynolds number is non-finite or negative, or if laminar_c_star
        is not finite and positive.

    Notes
    -----
    .. math::

       C^* =
       \begin{cases}
       C^*_{\mathrm{lam}}, & Re \le 2000,\\
       \displaystyle\frac{7.41}
       {Re^{\log_{10}(14.3/Re^{0.05})}}, & Re > 2000.
       \end{cases}

    The laminar flow regime includes zero Reynolds number. PTSNet defaults to
    C-star-lam=0.00476; Jensen et al. (2018) print 0.000476 in the
    article's main-text equation but use 0.00476 in their appendix
    implementation. The alternate value can be selected explicitly for
    sensitivity analysis.

    References
    ----------
    * Vardy, A. E., and Brown, J. M. B. (1995). “Transient, Turbulent,
       Smooth Pipe Friction.” *Journal of Hydraulic Research*, 33(4),
       435–456. https://doi.org/10.1080/00221689509498654
    * Jensen, R. K., et al. (2018). “Implementation and Validation of a
       Free Open Source 1D Water Hammer Code.” *Fluids*, 3(3), 64.
       https://doi.org/10.3390/fluids3030064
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
