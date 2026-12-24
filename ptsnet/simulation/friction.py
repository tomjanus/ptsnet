"""Darcy--Weisbach and IAB friction calculations."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from ptsnet.simulation.constants import G

KINEMATIC_VISCOSITY = 1.004e-6  # m²/s; water near 20 °C
_MAX_FLOAT = np.finfo(np.float64).max

FRICTION_MODELS = ('steady', 'quasi-steady', 'unsteady')
IAB_COEFFICIENT_METHODS = ('vardy_brown', 'constant')
IAB_NORMALIZATIONS = ('friction-factor', 'momentum-source')
IAB_SPATIAL_SCHEMES = ('point-centered', 'characteristic-segment')

# Settings keys removed by the friction-config simplification: the static
# friction component is EPANET's and is not configurable. The names are
# retained only so that old inputs fail with an informative migration error
# instead of being silently stored or ignored.
REMOVED_FRICTION_SETTINGS = (
    'friction_factor_method',
    'roughness_source',
    'relative_roughness',
)

# Dynamic-component parameters, by applicability. Supplying any of these
# for a model they do not apply to is an error, never silently ignored.
_QUASI_STEADY_FRICTION_KEYS = ('kinematic_viscosity',)
_UNSTEADY_FRICTION_KEYS = (
    'iab_coefficient_method',
    'iab_normalization',
    'iab_k',
    'iab_laminar_c_star',
    'iab_spatial_scheme',
)
DYNAMIC_FRICTION_KEYS = _QUASI_STEADY_FRICTION_KEYS + _UNSTEADY_FRICTION_KEYS


def removed_friction_setting_error(key: str) -> ValueError:
    """Informative error for a removed friction settings key."""
    return ValueError(
        f"{key!r} was removed from the friction configuration: the static "
        "friction component is EPANET's initial Darcy factor and cannot be "
        "configured (only the dynamic component in 'quasi-steady'/'unsteady' "
        "mode is configurable, via 'kinematic_viscosity' and the IAB "
        "parameters). Remove the setting from your input"
    )


def check_removed_friction_settings(keys) -> None:
    """Raise for any removed friction settings key present in ``keys``."""
    for key in keys:
        if key in REMOVED_FRICTION_SETTINGS:
            raise removed_friction_setting_error(key)


def validate_friction_applicability(model, explicit_keys) -> None:
    """Reject explicitly supplied parameters inapplicable to ``model``.

    ``explicit_keys`` holds flat settings keys that were actually supplied
    by the caller (config object fields set to a non-``None`` value, or
    legacy settings keys present in the input mapping), as opposed to
    defaults filled in by ``PTSNETSettings``.
    """
    if model is None:
        model = 'steady'
    if model not in FRICTION_MODELS:
        raise ValueError(f"friction_model must be one of {FRICTION_MODELS}, not {model!r}")
    explicit = set(explicit_keys) & set(DYNAMIC_FRICTION_KEYS)
    if model == 'steady' and explicit:
        raise ValueError(
            "friction parameters "
            + ", ".join(repr(k) for k in sorted(explicit))
            + " are not applicable to friction_model='steady': steady "
            "friction is EPANET's fixed initial Darcy factor and takes no "
            "friction configuration beyond model selection. Use "
            "friction_model='quasi-steady' (kinematic_viscosity) or "
            "'unsteady' (kinematic_viscosity and IAB parameters) instead"
        )
    if model == 'quasi-steady':
        inapplicable = explicit & set(_UNSTEADY_FRICTION_KEYS)
        if inapplicable:
            raise ValueError(
                "IAB friction parameters "
                + ", ".join(repr(k) for k in sorted(inapplicable))
                + " are only applicable to friction_model='unsteady', "
                "not 'quasi-steady'"
            )


@dataclass(frozen=True)
class IABConfig:
    """Unsteady (IAB) friction options; ``None`` means "not set here".

    Unset fields fall back to the legacy flat ``settings`` keys and then
    to the ``PTSNETSettings`` defaults. ``k`` is the Brunone coefficient
    itself (not C-star); ``laminar_c_star`` is the laminar C-star value.
    ``spatial_scheme`` selects the point-centred default or the explicit
    characteristic-segment alternative.
    """

    coefficient_method: str | None = None
    normalization: str | None = None
    k: float | None = None
    laminar_c_star: float | None = None
    spatial_scheme: str | None = None

    def __post_init__(self):
        if self.coefficient_method is not None and self.coefficient_method not in IAB_COEFFICIENT_METHODS:
            raise ValueError(f"iab coefficient_method must be one of {IAB_COEFFICIENT_METHODS}, not {self.coefficient_method!r}")
        if self.normalization is not None and self.normalization not in IAB_NORMALIZATIONS:
            raise ValueError(f"iab normalization must be one of {IAB_NORMALIZATIONS}, not {self.normalization!r}")
        if self.spatial_scheme is not None and self.spatial_scheme not in IAB_SPATIAL_SCHEMES:
            raise ValueError(
                f"iab_spatial_scheme must be one of {IAB_SPATIAL_SCHEMES}, "
                f"not {self.spatial_scheme!r}"
            )
        if self.k is not None:
            object.__setattr__(self, 'k', _validate_iab_scalar(self.k, 'iab_k', allow_zero=True))
        if self.laminar_c_star is not None:
            object.__setattr__(self, 'laminar_c_star', _validate_iab_scalar(self.laminar_c_star, 'iab_laminar_c_star', allow_zero=False))

    def to_flat_dict(self) -> dict:
        flat = {}
        if self.coefficient_method is not None:
            flat['iab_coefficient_method'] = self.coefficient_method
        if self.normalization is not None:
            flat['iab_normalization'] = self.normalization
        if self.k is not None:
            flat['iab_k'] = self.k
        if self.laminar_c_star is not None:
            flat['iab_laminar_c_star'] = self.laminar_c_star
        if self.spatial_scheme is not None:
            flat['iab_spatial_scheme'] = self.spatial_scheme
        return flat

    def to_dict(self) -> dict:
        out = {}
        if self.coefficient_method is not None:
            out['coefficient_method'] = self.coefficient_method
        if self.normalization is not None:
            out['normalization'] = self.normalization
        if self.k is not None:
            out['k'] = self.k
        if self.laminar_c_star is not None:
            out['laminar_c_star'] = self.laminar_c_star
        if self.spatial_scheme is not None:
            out['spatial_scheme'] = self.spatial_scheme
        return out

    @classmethod
    def from_dict(cls, data: dict) -> 'IABConfig':
        return cls(
            coefficient_method=data.get('coefficient_method'),
            normalization=data.get('normalization'),
            k=data.get('k'),
            laminar_c_star=data.get('laminar_c_star'),
            spatial_scheme=data.get('spatial_scheme'),
        )


@dataclass(frozen=True, init=False)
class FrictionConfig:
    """Friction options accepted as ``PTSNETSimulation(..., friction=...)``.

    ``None`` fields are unset and defer to the flat ``settings`` keys,
    then to ``PTSNETSettings`` defaults. ``model`` selects 'steady',
    'quasi-steady' or 'unsteady'. Only dynamic-component parameters are
    configurable: ``kinematic_viscosity`` for quasi-steady/unsteady modes
    and the nested ``iab`` options for unsteady mode. The static (steady)
    friction component is EPANET's initial Darcy factor and cannot be
    configured; supplying dynamic parameters for ``model='steady'``
    raises ``ValueError``.
    """

    model: str | None = None
    kinematic_viscosity: float | None = None
    iab: IABConfig | None = None

    def __init__(self, model=None, kinematic_viscosity=None, iab=None, **kwargs):
        check_removed_friction_settings(kwargs)
        if kwargs:
            unexpected = ", ".join(repr(k) for k in sorted(kwargs))
            raise TypeError(f"FrictionConfig got unexpected keyword argument(s): {unexpected}")
        if model is not None and model not in FRICTION_MODELS:
            raise ValueError(f"friction model must be one of {FRICTION_MODELS}, not {model!r}")
        if kinematic_viscosity is not None:
            kinematic_viscosity = _validate_iab_scalar(kinematic_viscosity, 'kinematic_viscosity', allow_zero=False)
        if iab is not None and not isinstance(iab, IABConfig):
            raise ValueError("friction iab must be an IABConfig or None")
        object.__setattr__(self, 'model', model)
        object.__setattr__(self, 'kinematic_viscosity', kinematic_viscosity)
        object.__setattr__(self, 'iab', iab)
        if model is not None:
            explicit = set()
            if kinematic_viscosity is not None:
                explicit.add('kinematic_viscosity')
            if iab is not None:
                explicit.update(iab.to_flat_dict())
            validate_friction_applicability(model, explicit)

    def to_flat_dict(self) -> dict:
        flat = {}
        if self.model is not None:
            flat['friction_model'] = self.model
        if self.kinematic_viscosity is not None:
            flat['kinematic_viscosity'] = self.kinematic_viscosity
        if self.iab is not None:
            flat.update(self.iab.to_flat_dict())
        return flat

    def to_dict(self) -> dict:
        out = {}
        if self.model is not None:
            out['model'] = self.model
        if self.kinematic_viscosity is not None:
            out['kinematic_viscosity'] = self.kinematic_viscosity
        if self.iab is not None:
            out['iab'] = self.iab.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: dict) -> 'FrictionConfig':
        check_removed_friction_settings(data)
        iab = data.get('iab')
        return cls(
            model=data.get('model'),
            kinematic_viscosity=data.get('kinematic_viscosity'),
            iab=None if iab is None else IABConfig.from_dict(iab),
        )


def flatten_friction_config(settings: dict, friction: FrictionConfig | None) -> dict:
    """Merge a ``FrictionConfig`` into a settings dict (config wins when set).

    A key present in both layers with different values is a ``ValueError``;
    identical values are accepted. The input dict is not mutated.
    """
    check_removed_friction_settings(settings)
    merged = dict(settings)
    if friction is None:
        validate_friction_applicability(
            merged.get('friction_model'),
            [k for k, v in merged.items() if v is not None],
        )
        return merged
    if not isinstance(friction, FrictionConfig):
        raise ValueError("friction must be a FrictionConfig or None")
    for key, value in friction.to_flat_dict().items():
        if key in merged and merged[key] != value:
            raise ValueError(
                f"Conflicting friction values for {key!r}: settings={merged[key]!r}, friction={value!r}; set it in only one place"
            )
        merged[key] = value
    validate_friction_applicability(
        merged.get('friction_model'),
        [k for k, v in merged.items() if v is not None],
    )
    return merged


@dataclass(frozen=True, eq=False)
class FrictionDiagnostics:
    """Resolved friction snapshot exposed as ``PTSNETSimulation.friction``.

    Only parameters applicable to the selected model are reported as
    active: ``kinematic_viscosity`` is ``None`` in steady mode, and the
    IAB fields, including ``iab_spatial_scheme``, are ``None`` unless the
    model is ``'unsteady'``.
    Per-pipe arrays are copies from the initialised steady state when
    available (dynamic modes); the relative-roughness arrays are ``None``
    in steady mode, where those columns do not exist.
    ``initial_friction_factor`` is the frozen EPANET-derived Darcy factor
    ``f0`` per pipe (reported in every mode: it is the static component).
    ``calibration_anchored``/``achieved_initial_friction_factor`` report,
    per pipe, whether the calibrated epsilon/D reproduces ``f0`` at the
    initial Reynolds number and the factor it actually achieves there.
    """

    model: str
    kinematic_viscosity: float | None
    iab_coefficient_method: str | None
    iab_normalization: str | None
    iab_k: float | None
    iab_laminar_c_star: float | None
    iab_spatial_scheme: str | None
    pipe_labels: tuple = ()
    relative_roughness: np.ndarray | None = field(default=None, compare=False)
    input_roughness: np.ndarray | None = field(default=None, compare=False)
    initial_friction_factor: np.ndarray | None = field(default=None, compare=False)
    calibration_anchored: np.ndarray | None = field(default=None, compare=False)
    achieved_initial_friction_factor: np.ndarray | None = field(default=None, compare=False)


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
        # For fully turbulent flow we use the Swamee and Jain approximation (Bhave, 1991)
        return 0.25 / np.log10(relative_roughness / 3.7 + 5.74 / reynolds**0.9) ** 2

    # For transitional flow f is computed using a cubic interpolation formula derived from the Moody Diagram 
    # by Dunlop (1991) - copied from https://usepa.github.io/EPANET2.2/12_analysis_algorithms.html
    aa = -1.5634601348517065795
    ab = 3.28895476345399058690e-03
    r = reynolds / 2000.0
    y2 = relative_roughness / 3.7 + ab
    y3 = -2 * np.log10(y2)
    fa = 1.0 / y3**2
    # EPANET source (hydcoeffs.c): fb = (2 + AC/(y2*y3))*fa, AC = aa*ab < 0.
    # The EPANET 2.2 manual prints the opposite sign; the source form is
    # the one verified against the EPANET oracle values in the tests.
    fb = fa * (2 + (aa*ab)/(y2*y3))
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
        fb = fa * (2 + (aa*ab)/(y2*y3))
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
    numerically. In the laminar regime the supplied absolute roughness
    divided by diameter is returned (roughness is not identifiable from a
    laminar factor); without input roughness the fallback is a smooth
    pipe. When no admissible roughness in ``[0, 1]`` reproduces the initial
    factor in the transitional/turbulent regimes, the closest attainable
    endpoint (``0.0`` or ``1.0``) is returned — the static component is
    then as close to EPANET's factor as the correlation allows at this
    Reynolds number, and ``sim.friction`` reports it as not anchored. The
    solver preserves the initial steady factor separately for its first
    step.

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
        if relative_roughness < 0.0:
            return 0.0
        if relative_roughness > 1.0:
            return 1.0
        return float(relative_roughness)

    relative_roughness = _calibrate_transition_roughness(
        initial_friction_factor,
        reynolds,
    )
    if relative_roughness < 0.0:
        # Closest attainable endpoint of the Dunlop interpolation range.
        smooth_factor = _darcy_friction_factor_scalar(float(reynolds), 0.0)
        return 0.0 if initial_friction_factor <= smooth_factor else 1.0
    return float(relative_roughness)


@njit(cache=True)
def quasi_steady_resistance(
    flowrate: np.ndarray,
    diameter: np.ndarray,
    area: np.ndarray,
    dx: np.ndarray,
    relative_roughness: np.ndarray,
    kinematic_viscosity: float = KINEMATIC_VISCOSITY,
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
        reynolds = abs(velocity) * diameter[point] / kinematic_viscosity
        if reynolds <= 2000.0:
            damping = (
                32.0
                * kinematic_viscosity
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
    kinematic_viscosity: float = KINEMATIC_VISCOSITY,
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
        reynolds = velocity * diameter[point] / kinematic_viscosity
        if reynolds <= 2000.0:
            damping[point] = (
                32.0
                * kinematic_viscosity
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
def _spatial_velocity_gradient_kernel(
    velocity: np.ndarray,
    dx: np.ndarray,
    spatial_coordinates: np.ndarray,
    point_indices: np.ndarray,
    pipe_indices: np.ndarray,
    use_spatial_coordinates: bool,
) -> np.ndarray:
    r"""Evaluate spatial velocity gradients within pipes in the compiled kernel.

    When ``use_spatial_coordinates`` is true, interior points use the
    second-order three-point non-uniform-grid formula with
    ``h_minus = x_i - x_{i-1}`` and ``h_plus = x_{i+1} - x_i``:

    .. math::

       \left.\frac{\partial V}{\partial x}\right|_i \approx
       -\frac{h_+}{h_-(h_-+h_+)}V_{i-1}
       +\frac{h_+-h_-}{h_-h_+}V_i
       +\frac{h_-}{h_+(h_-+h_+)}V_{i+1}.

    When it is false, the legacy uniform-spacing stencil based on ``dx`` is
    used, which the non-uniform formula reproduces when
    ``h_minus = h_plus``. Pipe-end points use a first-order one-sided
    difference over the actual neighbouring interval (or ``dx`` in legacy
    mode); a single-point pipe has zero gradient. No stencil crosses a pipe
    boundary: neighbours must share the pipe identifier and have consecutive
    point indices.
    """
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
            if use_spatial_coordinates:
                h_minus = spatial_coordinates[point] - spatial_coordinates[point - 1]
                h_plus = spatial_coordinates[point + 1] - spatial_coordinates[point]
                total = h_minus + h_plus
                spatial_gradient[point] = (
                    -(h_plus / (h_minus * total)) * velocity[point - 1]
                    + ((h_plus - h_minus) / (h_minus * h_plus)) * velocity[point]
                    + (h_minus / (h_plus * total)) * velocity[point + 1]
                )
            else:
                spatial_gradient[point] = (
                    velocity[point + 1] - velocity[point - 1]
                ) / (2.0 * dx[point])
        elif has_right:
            if use_spatial_coordinates:
                spacing = spatial_coordinates[point + 1] - spatial_coordinates[point]
            else:
                spacing = dx[point]
            spatial_gradient[point] = (velocity[point + 1] - velocity[point]) / spacing
        elif has_left:
            if use_spatial_coordinates:
                spacing = spatial_coordinates[point] - spatial_coordinates[point - 1]
            else:
                spacing = dx[point]
            spatial_gradient[point] = (velocity[point] - velocity[point - 1]) / spacing
    return spatial_gradient


@njit(cache=True)
def _characteristic_segment_velocity_gradient_kernel(
    velocity: np.ndarray,
    dx: np.ndarray,
    spatial_coordinates: np.ndarray,
    point_indices: np.ndarray,
    pipe_indices: np.ndarray,
    use_spatial_coordinates: bool,
    characteristic_direction: int,
) -> np.ndarray:
    """Evaluate one-sided interval secants in a fixed MOC direction.

    Direction ``1`` selects the interval to the right of each source point;
    direction ``-1`` selects the interval to its left. At a pipe end, use the
    available same-pipe interval. A one-point pipe has zero spatial gradient.
    """
    gradients = np.zeros_like(velocity)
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

        use_right = characteristic_direction == 1
        if (use_right and has_right) or (not use_right and not has_left and has_right):
            if use_spatial_coordinates:
                spacing = spatial_coordinates[point + 1] - spatial_coordinates[point]
            else:
                spacing = dx[point]
            gradients[point] = (
                velocity[point + 1] - velocity[point]
            ) / spacing
        elif has_left:
            if use_spatial_coordinates:
                spacing = spatial_coordinates[point] - spatial_coordinates[point - 1]
            else:
                spacing = dx[point]
            gradients[point] = (
                velocity[point] - velocity[point - 1]
            ) / spacing
    return gradients


def _validate_spatial_coordinates(
    spatial_coordinates: np.ndarray, pipe_indices: np.ndarray
) -> None:
    """Require finite coordinates strictly increasing within each pipe."""
    if np.any(~np.isfinite(spatial_coordinates)):
        raise ValueError("spatial_coordinates must be finite")
    if spatial_coordinates.size > 1:
        same_pipe = pipe_indices[1:] == pipe_indices[:-1]
        if np.any(same_pipe & (np.diff(spatial_coordinates) <= 0.0)):
            raise ValueError(
                "spatial_coordinates must strictly increase within each pipe"
            )


def spatial_velocity_gradient(
    velocity: np.ndarray,
    spatial_coordinates: np.ndarray,
    point_indices: np.ndarray,
    pipe_indices: np.ndarray,
) -> np.ndarray:
    r"""Compute spatial velocity gradients on a possibly non-uniform grid.

    Parameters
    ----------
    velocity : numpy.ndarray
        Signed pipe-point velocities in metres per second.
    spatial_coordinates : numpy.ndarray
        Per-point coordinate along its pipe in metres (for example, distance
        from the pipe start). Coordinates must be finite and strictly
        increasing within each pipe; they may reset at a pipe boundary.
    point_indices, pipe_indices : numpy.ndarray
        Global point indices and corresponding pipe identifiers. Neighbours
        must share a pipe identifier and have consecutive point indices for a
        stencil to cross between them.

    Returns
    -------
    numpy.ndarray
        Spatial velocity gradients in 1/s, with the same shape as
        ``velocity``. Interior points use the second-order non-uniform
        three-point formula; pipe ends use a first-order one-sided
        difference over the actual neighbouring interval.
    """
    velocity = np.asarray(velocity, dtype=float)
    spatial_coordinates = np.asarray(spatial_coordinates, dtype=float)
    point_indices = np.asarray(point_indices, dtype=np.int64)
    pipe_indices = np.asarray(pipe_indices, dtype=np.int64)
    arrays = (velocity, spatial_coordinates, point_indices, pipe_indices)
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("spatial gradient inputs must be one-dimensional arrays")
    if any(array.shape != velocity.shape for array in arrays[1:]):
        raise ValueError("spatial gradient inputs must have matching shapes")
    if np.any(np.diff(point_indices) <= 0):
        raise ValueError("point_indices must be strictly increasing")
    _validate_spatial_coordinates(spatial_coordinates, pipe_indices)
    return _spatial_velocity_gradient_kernel(
        velocity,
        spatial_coordinates,
        spatial_coordinates,
        point_indices,
        pipe_indices,
        True,
    )


@njit(cache=True)
def _iab_friction_gradient_kernel(
    velocity: np.ndarray,
    previous_velocity: np.ndarray,
    diameter: np.ndarray,
    wave_speed: np.ndarray,
    dx: np.ndarray,
    spatial_coordinates: np.ndarray,
    use_spatial_coordinates: bool,
    use_characteristic_segments: bool,
    characteristic_direction: int,
    time_step: float,
    point_indices: np.ndarray,
    pipe_indices: np.ndarray,
    first_step: bool,
    iab_k: float,
    use_iab_k: bool,
    laminar_c_star: float,
    momentum_source_normalization: bool = True,
    kinematic_viscosity: float = KINEMATIC_VISCOSITY,
) -> np.ndarray:
    r"""Evaluate local IAB head-loss gradients in the compiled point kernel.

    Parameters
    ----------
    velocity, previous_velocity : numpy.ndarray
        Current and previous signed pipe-point velocities in metres per
        second.
    diameter, dx : numpy.ndarray
        Pipe diameters and local point spacings in metres. ``dx`` is used
        only when ``use_spatial_coordinates`` is false.
    spatial_coordinates : numpy.ndarray
        Per-point along-pipe coordinates in metres, used when
        ``use_spatial_coordinates`` is true; they must strictly increase
        within each pipe.
    use_spatial_coordinates : bool
        Select the non-uniform-grid spatial stencil based on
        ``spatial_coordinates`` instead of the legacy ``dx`` stencil.
    wave_speed : numpy.ndarray
        Local wave speeds in metres per second.
    time_step : float
        Time increment in seconds.
    point_indices, pipe_indices : numpy.ndarray
        Global point and pipe identifiers used to keep spatial stencils
        within a contiguous pipe.
    first_step : bool
        If true, set temporal acceleration to zero.
    iab_k : float
        Constant coefficient used when use_iab_k is true.
    use_iab_k : bool
        Select the constant coefficient instead of the Reynolds-dependent
        value.
    laminar_c_star : float
        Value of C-star used in the laminar branch.
    momentum_source_normalization : bool
        Select the k/g prefactor when true; otherwise use k/(2g).

    Returns
    -------
    numpy.ndarray
        Dimensionless IAB friction-gradient array.

    Notes
    -----
    Temporal acceleration is a backward difference. With the default
    ``point-centered`` scheme, spatial acceleration is centered where both
    same-pipe neighbors exist and one-sided otherwise. The
    ``characteristic-segment`` scheme selects the right interval secant for
    the plus branch and the left interval secant for the minus branch, with
    the available same-pipe interval used at an end.
    No stencil crosses pipe boundaries:

    .. math::

       V_{t,i} \approx
       \begin{cases}
       0, & \text{first step},\\
       (V_i^n-V_i^{n-1})/\Delta t, & \text{otherwise},
       \end{cases}
       \qquad
       V_{x,i} \approx
       \begin{cases}
       \text{non-uniform three-point formula}, & \text{two neighbors},\\
       (V_{i+1}-V_i)/(x_{i+1}-x_i), & \text{right neighbor only},\\
       (V_i-V_{i-1})/(x_i-x_{i-1}), & \text{left neighbor only},\\
       0, & \text{no neighbor},
       \end{cases}

       where the interior formula is the second-order three-point
       approximation documented in ``_spatial_velocity_gradient_kernel``.
       In legacy mode (``use_spatial_coordinates`` false) the familiar
       uniform expressions ``(V_{i+1}-V_{i-1})/(2\Delta x_i)`` and the
       corresponding one-sided differences over ``\Delta x_i`` are used
       instead; the non-uniform formula reduces to them when neighbouring
       spacings are equal.

       J_i = \frac{\eta k_i}{2g}
       \left(V_{t,i}-a_i\,\operatorname{sign}(V_i)|V_{x,i}|\right),
       \qquad
       \eta =
       \begin{cases}
       2, & \text{momentum-source normalization},\\
       1, & \text{friction-factor normalization}.
       \end{cases}

    Unless a constant iab_k is selected, the coefficient follows

    .. math::

       k_i=\sqrt{C^*(Re_i)}/2, \qquad Re_i=|V_i|D_i/\nu.

    This is the Vítkovský sign-corrected IAB operator (Brunone et al., 2000;
    Vítkovský et al., 2006; Abdeldayem et al., 2021). The alternative
    normalization changes only the prefactor in this implementation. It is
    not a complete reproduction of every equation, stencil, and sign
    convention in Jensen et al. (2018).

    References
    ----------
    * Brunone, B., Karney, B. W., Mecarelli, M., and Ferrante, M. (2000).
       “Velocity Profiles and Unsteady Pipe Friction in Transient Flow.”
       *Journal of Water Resources Planning and Management*, 126(4), 236–244.
       https://doi.org/10.1061/(ASCE)0733-9496(2000)126:4(236)
    * Bergant, A., Simpson, A. R., and Vítkovský, J. P. (2001).
       “Developments in Unsteady Pipe Flow Friction Modelling.”
       *Journal of Hydraulic Research*, 39(3), 249–257.
       https://doi.org/10.1080/00221680109499828
    * Vítkovský, J. P., Bergant, A., Simpson, A. R., and Lambert, M. F.
       (2006). “Systematic Evaluation of One-Dimensional Unsteady Friction
       Models in Simple Pipelines.” *Journal of Hydraulic Engineering*,
       132(7), 696–708.
       https://doi.org/10.1061/(ASCE)0733-9429(2006)132:7(696)
    * Abdeldayem, O. M., Ferràs, D., van der Zwan, S., and Kennedy, M.
       (2021). “Analysis of Unsteady Friction Models Used in Engineering
       Software for Water Hammer Analysis: Implementation Case in WANDA.”
       *Water*, 13(4), 495. https://doi.org/10.3390/w13040495
    * Jensen, R. K., et al. (2018). “Implementation and Validation of a
       Free Open Source 1D Water Hammer Code.” *Fluids*, 3(3), 64.
       https://doi.org/10.3390/fluids3030064
    * Vardy, A. E., and Brown, J. M. B. (1995). “Transient, Turbulent,
       Smooth Pipe Friction.” *Journal of Hydraulic Research*, 33(4),
       435–456. https://doi.org/10.1080/00221689509498654
    """
    if use_characteristic_segments:
        spatial_gradient = _characteristic_segment_velocity_gradient_kernel(
            velocity,
            dx,
            spatial_coordinates,
            point_indices,
            pipe_indices,
            use_spatial_coordinates,
            characteristic_direction,
        )
    else:
        spatial_gradient = _spatial_velocity_gradient_kernel(
            velocity,
            dx,
            spatial_coordinates,
            point_indices,
            pipe_indices,
            use_spatial_coordinates,
        )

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
            reynolds = abs(velocity[point]) * diameter[point] / kinematic_viscosity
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
    spatial_coordinates: np.ndarray | None = None,
    kinematic_viscosity: float = KINEMATIC_VISCOSITY,
    spatial_scheme: str = "point-centered",
    characteristic_direction: str | None = None,
) -> np.ndarray:
    r"""Compute the Vítkovský-modified Brunone IAB friction gradient.

    Parameters
    ----------
    velocity, previous_velocity : numpy.ndarray
        Current and previous signed pipe-point velocities in metres per
        second.
    diameter, wave_speed, dx : numpy.ndarray
        Pipe diameters in metres, wave speeds in metres per second, and local
        point spacings in metres. ``dx`` supplies the spatial stencil only
        when ``spatial_coordinates`` is not supplied.
    time_step : float
        Positive time increment in seconds.
    point_indices, pipe_indices : numpy.ndarray
        Global point indices and corresponding pipe identifiers. The point
        indices must be strictly increasing; arrays must be one-dimensional
        and have matching shapes. Same-pipe neighbors are used for spatial
        differences.
    first_step : bool, optional
        If true, temporal acceleration is set to zero for the initial
        steady-state step. Defaults to false.
    iab_normalization : {"friction-factor", "momentum-source"}, optional
        Choose the k/(2g) default or the k/g alternative. Defaults to
        "friction-factor".
    iab_k : float or None, optional
        Finite non-negative constant k applied at every point. If None,
        calculate k from local Reynolds number. Zero removes the IAB source.
    iab_laminar_c_star : float, optional
        Positive laminar value of C-star, defaulting to 0.00476. Used only
        when iab_k is None.
    spatial_coordinates : numpy.ndarray or None, optional
        Per-point along-pipe coordinates in metres (for example, distance
        from the pipe start). When supplied, the spatial derivative uses
        the actual neighbouring coordinate differences and supports
        non-uniform grids; coordinates must be finite and strictly
        increasing within each pipe and may reset at a pipe boundary. When
        None (default), the legacy uniform-spacing stencil based on ``dx``
        is used, preserving previous behaviour and call patterns.
    spatial_scheme : {"point-centered", "characteristic-segment"}, optional
        Spatial IAB derivative convention. ``point-centered`` retains the
        centered interior and one-sided pipe-end stencil. For
        ``characteristic-segment``, ``characteristic_direction`` selects a
        same-pipe interval secant for one characteristic branch.
    characteristic_direction : {"plus", "minus"} or None, optional
        Required when ``spatial_scheme="characteristic-segment"``. ``plus``
        selects the interval to the right of a source point, and ``minus``
        selects the interval to its left; at a pipe end the available
        same-pipe interval is used.

    Returns
    -------
    numpy.ndarray
        Dimensionless local head-loss gradient J_IAB (metres of head loss
        per metre of pipe), with the same shape as velocity.

    Raises
    ------
    ValueError
        If normalization is unsupported, an IAB scalar is invalid, an input
        array is not one-dimensional or does not have the matching shape,
        the time step is non-finite or non-positive, diameter or spacing is
        non-positive, point indices are not strictly increasing, or supplied
        spatial coordinates are non-finite, misshapen, or not strictly
        increasing within a pipe.

    Notes
    -----
    Temporal acceleration is a backward difference. The default
    ``point-centered`` scheme uses a centered difference in the interior and
    a one-sided difference at a pipe end. With ``spatial_coordinates`` the
    interior stencil is the second-order three-point non-uniform formula
    documented in ``spatial_velocity_gradient``; without it, the legacy
    ``dx`` stencil is used unchanged. The ``characteristic-segment`` scheme
    instead uses the branch's adjacent interval secant and actual coordinates
    when provided. The first step has zero temporal acceleration.
    Following the Vítkovský-modified Brunone formulation (Brunone et al.,
    2000; Vítkovský et al., 2006; Abdeldayem et al., 2021), the default
    friction-factor normalization is

    .. math::

       J_{\mathrm{IAB}} =
       \frac{k}{2g}
       \left(
       \frac{\partial V}{\partial t}
       -a\,\operatorname{sign}(V)
       \left|\frac{\partial V}{\partial x}\right|
       \right),
       \qquad
       k = \frac{\sqrt{C^*}}{2}.

    The selectable momentum-source normalization doubles only the
    prefactor. With the same spatial operator, its equation is

    .. math::

       J_{\mathrm{IAB}} = \frac{k}{g}
       \left(\frac{\partial V}{\partial t}
       -a\operatorname{sign}(V)\left|\frac{\partial V}{\partial x}\right|\right).

    This is a normalization sensitivity, not an exact reproduction of the
    equation and appendix implementation described by Jensen et al. (2018).
    Unless iab_k is supplied, the coefficient uses

    .. math::

       C^* =
       \begin{cases}
       C^*_{\mathrm{lam}}, & Re \le 2000,\\
       \displaystyle\frac{7.41}
       {Re^{\log_{10}(14.3/Re^{0.05})}}, & Re > 2000,
       \end{cases}
       \qquad Re=\frac{|V|D}{\nu}.

    PTSNet defaults to C-star-lam=0.00476. Jensen et al. (2018) print
    0.000476 in the main-text equation but use 0.00476 in their appendix
    implementation; PTSNet adopts the latter. The gradient is a source
    term, not a velocity increment. Its characteristic velocity-scale
    contribution is

    .. math::

       \Delta V_{\mathrm{IAB}}=g\Delta t J_{\mathrm{IAB}}.

    References
    ----------
    * Brunone, B., Karney, B. W., Mecarelli, M., and Ferrante, M. (2000).
       “Velocity Profiles and Unsteady Pipe Friction in Transient Flow.”
       *Journal of Water Resources Planning and Management*, 126(4), 236–244.
       https://doi.org/10.1061/(ASCE)0733-9496(2000)126:4(236)
    * Bergant, A., Simpson, A. R., and Vítkovský, J. P. (2001).
       “Developments in Unsteady Pipe Flow Friction Modelling.”
       *Journal of Hydraulic Research*, 39(3), 249–257.
       https://doi.org/10.1080/00221680109499828
    * Vítkovský, J. P., Bergant, A., Simpson, A. R., and Lambert, M. F.
       (2006). “Systematic Evaluation of One-Dimensional Unsteady Friction
       Models in Simple Pipelines.” *Journal of Hydraulic Engineering*,
       132(7), 696–708.
       https://doi.org/10.1061/(ASCE)0733-9429(2006)132:7(696)
    * Abdeldayem, O. M., Ferràs, D., van der Zwan, S., and Kennedy, M.
       (2021). “Analysis of Unsteady Friction Models Used in Engineering
       Software for Water Hammer Analysis: Implementation Case in WANDA.”
       *Water*, 13(4), 495. https://doi.org/10.3390/w13040495
    * Jensen, R. K., et al. (2018). “Implementation and Validation of a
       Free Open Source 1D Water Hammer Code.” *Fluids*, 3(3), 64.
       https://doi.org/10.3390/fluids3030064
    * Vardy, A. E., and Brown, J. M. B. (1995). “Transient, Turbulent,
       Smooth Pipe Friction.” *Journal of Hydraulic Research*, 33(4),
       435–456. https://doi.org/10.1080/00221689509498654
    """
    if not isinstance(iab_normalization, str) or iab_normalization not in (
        "friction-factor",
        "momentum-source",
    ):
        raise ValueError(
            "iab_normalization must be 'friction-factor' or 'momentum-source'"
        )
    if not isinstance(spatial_scheme, str) or spatial_scheme not in IAB_SPATIAL_SCHEMES:
        raise ValueError(
            "iab_spatial_scheme must be 'point-centered' or "
            "'characteristic-segment'"
        )
    if spatial_scheme == "characteristic-segment":
        if characteristic_direction not in ("plus", "minus"):
            raise ValueError(
                "characteristic_direction must be 'plus' or 'minus' "
                "for the characteristic-segment IAB scheme"
            )
    elif characteristic_direction is not None:
        raise ValueError(
            "characteristic_direction is only valid with "
            "spatial_scheme='characteristic-segment'"
        )
    if iab_k is not None:
        iab_k = _validate_iab_scalar(iab_k, "iab_k", allow_zero=True)
    iab_laminar_c_star = _validate_iab_scalar(
        iab_laminar_c_star, "iab_laminar_c_star", allow_zero=False
    )
    kinematic_viscosity = _validate_iab_scalar(
        kinematic_viscosity, "kinematic_viscosity", allow_zero=False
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
    if spatial_coordinates is not None:
        spatial_coordinates = np.asarray(spatial_coordinates, dtype=float)
        if spatial_coordinates.ndim != 1:
            raise ValueError("IAB point inputs must be one-dimensional arrays")
        if spatial_coordinates.shape != velocity.shape:
            raise ValueError("IAB point inputs must have matching shapes")
        _validate_spatial_coordinates(spatial_coordinates, pipe_indices)

    return _iab_friction_gradient_kernel(
        velocity,
        previous_velocity,
        diameter,
        wave_speed,
        dx,
        dx if spatial_coordinates is None else spatial_coordinates,
        spatial_coordinates is not None,
        spatial_scheme == "characteristic-segment",
        1 if characteristic_direction == "plus" else -1,
        time_step,
        point_indices,
        pipe_indices,
        first_step,
        0.0 if iab_k is None else iab_k,
        iab_k is not None,
        iab_laminar_c_star,
        iab_normalization == "momentum-source",
        kinematic_viscosity,
    )
