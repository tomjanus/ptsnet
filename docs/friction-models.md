# Friction models

PTSNet retains its existing fixed steady Darcy–Weisbach friction by default.
The optional quasi-steady mode updates the Darcy friction factor from each
computational point's local Reynolds number. The corrected unsteady mode
retains that Darcy contribution and adds the Vítkovský-modified
Brunone instantaneous-acceleration (IAB) term. This page documents the
equations, units, implementation assumptions, and limitations; solver
comparisons are code-to-code checks, not experimental validation. For
sensor-placement and wave-detection studies — where friction-model choice
controls how much of the first wavefront survives propagation to a distant
sensor — see [Wave detection, sensor placement, and friction-model
choice](wave-detection.md).

## Pre-change performance baseline

The following baseline was captured before modifying friction kernels. It uses
the then-default steady model.

| Setting | Value |
| --- | --- |
| Network | `ptsnet/examples/TNET3.inp` |
| Time step / duration | 0.01 s / 0.25 s (25 steps) |
| Wave speed | 1000 m/s default |
| Transient | `VALVE-179`, setting 1 to 0 from 0.10 to 0.20 s |
| Execution | Serial, one rank, results not saved |
| Python / NumPy / SciPy / WNTR / Numba | 3.13.5 / 2.5.5 / 1.18.1 / 1.5.0 / 0.68.1 |
| Warm-up runtime | 0.3566 s |
| Measured runtimes (3 runs) | 0.0466 s, 0.0471 s, 0.0511 s |
| Median measured runtime | 0.0471 s |

This short-run measurement is sensitive to machine load and is recorded as a
local comparison baseline, not a general performance claim. Reproduce the case
from the repository root with:

```sh
python benchmarks/benchmark_friction.py --repeats 3
```

The benchmark copies the INP into its temporary working directory so EPANET
report files do not appear beside the repository example. It warms up Numba,
then reports full simulation initialization and run time for each measured
repetition. The script accepts
`--friction-model steady`, `--friction-model quasi-steady`, or
`--friction-model unsteady` for measurements of the active models.

The following measurements were recorded for the then-current
compiled/vectorized friction kernels, before the run-level IAB parameterization
and effective-grid reporting were added. They are historical local results,
not timings for the current code. Three measured runs were taken per mode:

| Model | Warm-up runtime | Measured runtimes (3 runs) | Median |
| --- | ---: | --- | ---: |
| `steady` | 0.3460 s | 0.0482 s, 0.0473 s, 0.0486 s | 0.0482 s |
| `quasi-steady` | 0.7298 s | 0.0495 s, 0.0487 s, 0.0526 s | 0.0495 s |
| `unsteady` | 0.7645 s | 0.0616 s, 0.0559 s, 0.0563 s | 0.0563 s |

Re-run the benchmark procedure (not these historical measurements) with:

```sh
python benchmarks/benchmark_friction.py --friction-model steady --repeats 3
python benchmarks/benchmark_friction.py --friction-model quasi-steady --repeats 3
python benchmarks/benchmark_friction.py --friction-model unsteady --repeats 3
```

The current host was Linux 7.0.0-44-generic (x86_64), with an 11th Gen Intel
Core i9-11950H CPU. These timings are local observations from this short case,
not general performance estimates; machine load and runtime environment can
affect them. No speedup or general performance claim is inferred from this
comparison. Warm-up includes Numba compilation and is reported separately.

## Serial and MPI consistency check

The optional integration check compares the midpoint `head` and `flowrate`
histories at `LINK-1` for the TNET3 valve-closure case across serial and
two-rank runs in all three friction modes. It checks every sampled value with
`rtol=1e-8` and `atol=1e-8`. The test skips when either `mpi4py` or `mpiexec` is
unavailable. Run it from the repository root with:

```sh
python -m pytest -q tests/integration/test_distributed_friction.py
```

The test invokes the serial runner and, for each mode, a two-rank run equivalent
to the following serial and MPI commands (the test also writes the resulting
JSON files in its temporary directory):

```sh
python tests/integration/run_friction_case.py \
  --friction-model unsteady --output /tmp/friction-serial.json
mpiexec -n 2 python tests/integration/run_friction_case.py \
  --friction-model unsteady --output /tmp/friction-mpi.json
```

The runner writes only rank zero's selected histories to JSON. In the
development environment used for this check, Python was 3.13.5, mpi4py was
4.1.2, and the launcher was Open MPI 4.1.6. All three friction modes passed
serial-versus-two-rank comparisons (3 integration tests passed; the full suite
passed 41 tests). The test covers a single small network, two ranks, and one
selected interior location; it does not establish scaling or consistency for
all network partitions and sizes.

## Selecting a model

Pass `friction_model` through the existing `settings` mapping:

```python
sim = PTSNETSimulation(
    workspace_name="valve-closure",
    inpfile="network.inp",
    settings={"friction_model": "quasi-steady"},
)
```

The accepted values are `"steady"`, `"quasi-steady"`, and `"unsteady"`.
Omitting the option selects `"steady"`. Other values raise `ValueError` during
settings construction. The steady mode continues to use the fixed initial
Darcy factor. Unsteady mode combines the quasi-steady Darcy resistance with
the IAB source documented below.

The static friction component — EPANET's initial Darcy factor `f0` from the
initial hydraulic solve — is **not configurable in any mode**. Dynamic modes
are extensions of that static state: their parameters affect only how the
factor responds away from the initial state (and, for unsteady mode, the
additional IAB source), never the static component itself. A parameter that
does not apply to the selected model (any dynamic parameter for `"steady"`;
any IAB parameter for `"quasi-steady"`) raises `ValueError` at construction
instead of being silently ignored.

### Friction configuration objects

As an alternative input syntax, pass a `FrictionConfig` (with an optional
nested `IABConfig`) to the simulation constructor:

```python
from ptsnet.simulation.friction import FrictionConfig, IABConfig

sim = PTSNETSimulation(
    workspace_name="valve-closure",
    inpfile="network.inp",
    settings={"time_step": 0.005, "duration": 10.0},
    friction=FrictionConfig(
        model="unsteady",
        kinematic_viscosity=1.004e-6,
        iab=IABConfig(
            coefficient_method="vardy_brown",  # or "constant" (requires k)
            normalization="friction-factor",   # or "momentum-source"
            spatial_scheme="point-centered",   # or "characteristic-segment"
            k=None,
            laminar_c_star=0.00476,
        ),
    ),
)
```

The config object is flattened into the existing `PTSNETSettings` at
construction; `PTSNETSettings` remains the single validated, serialised
store. Precedence: a field set on the config object wins over an unset
setting; if the same parameter is set in both places to *different*
values, construction raises `ValueError`. Legacy flat `settings` keys
(`friction_model`, `kinematic_viscosity`, `iab_k`, `iab_normalization`,
`iab_laminar_c_star`, `iab_coefficient_method`) remain supported.
Config objects serialise with
`FrictionConfig.to_dict()` / `FrictionConfig.from_dict()`.

Applicability is enforced at construction on both paths: `steady` takes
no friction configuration beyond model selection, and the IAB parameters
apply only to `unsteady`. Supplying an inapplicable parameter — including
a value equal to the default, when explicitly supplied — raises
`ValueError`. (For the legacy path, `PTSNETSettings` distinguishes
explicitly supplied keys from defaults internally; `iab_k=None` counts
as unset.)

**Breaking change / migration:** the settings keys
`friction_factor_method`, `roughness_source`, and `relative_roughness`
were
removed. They purported to configure the static component, which is
EPANET's and cannot be configured. Supplying any of them — in a config
object, in `settings`, in `FrictionConfig.from_dict()` payloads, or in
previously serialized settings loaded with `load()` — now raises an
informative `ValueError` naming the removal. Delete those keys; there is
no replacement, by design.

Resolved friction state is inspectable after construction via
`sim.friction`, a snapshot with the resolved model and the parameters
applicable to it (`kinematic_viscosity` is `None` in steady mode; the IAB
fields are `None` unless the model is `unsteady`), plus per-pipe copies
of the calibrated relative roughness, input absolute roughness, the
initial (static) Darcy factor `f0` — reported in every mode, since it is
the shared static component — and, in the dynamic modes, whether the
calibration reproduced `f0` at the initial state
(`calibration_anchored`) and the factor it actually achieves there
(`achieved_initial_friction_factor`). The relative-roughness arrays are
`None` in steady mode, where those columns do not exist. Calibrated
relative roughness is a loss-equivalent value that reproduces the initial
steady factor under the EPANET correlation — not a measured material
property. Per-point friction time series are not currently stored.

The IAB spatial scheme is selected only for `friction_model="unsteady"`:

| `iab_spatial_scheme` | Spatial IAB derivative |
| --- | --- |
| `"point-centered"` | The default and existing behavior: centered differences at interior points and one-sided differences at pipe ends. |
| `"characteristic-segment"` | Branch-specific adjacent-interval secants from the current known-time velocity: the plus characteristic uses the interval to its right, and the minus characteristic uses the interval to its left. |

The setting is available as the flat `settings` key or as
`IABConfig(spatial_scheme=...)`. It is recorded in serialized simulation
settings and in the active unsteady-friction diagnostics. Characteristic
secants use actual neighboring coordinates, stay within each pipe, and use
the available same-pipe interval at an end (a single-point pipe has zero
spatial gradient). Because PTSNet's current MOC update has no
characteristic-foot interpolation convention, this scheme is supported only
when every pipe is point-aligned: the characteristic travel distance
`a * time_step` must match that pipe's grid spacing `dx` within relative
tolerance `1e-12`. Initialization raises `ValueError` if this condition is
not met. This matters for `wave_speed_method="dt"`, which can leave a
non-unit Courant number after segment counts are rounded. Aligned `dt` grids
are accepted; `point-centered` retains its existing behavior on non-aligned
grids. The two branches can supply different IAB values to the characteristic
update. The option changes only the spatial IAB stencil, not its sign
correction, temporal difference, coefficient, or normalization. The default
remains `point-centered` for backwards compatibility.

As a practical starting point:

| Model | Use when | Important limitation |
| --- | --- | --- |
| `steady` | Keep the existing fixed Darcy factor and default behavior. | Does not update friction with transient local Reynolds number. |
| `quasi-steady` | Follow local Reynolds number and flow regime. | Does not model acceleration-dependent wall shear. |
| `unsteady` | Test the active IAB addition for a transient. | IAB is approximate; assess parameters and numerical resolution for the case. |

These are model-selection distinctions, not accuracy rankings. Compare models
under matched initial conditions, forcing, wave speeds, and effective grids.
Neither another implementation nor a numerically finer run is physical ground
truth.

### Why these three models? Evidence from Abdeldayem et al. (2021)

Abdeldayem et al. (2021, reference 5) compared steady, quasi-steady, Hino,
Daily, Brunone, Vítkovský, and convolution-based Vardy–Brown friction in a
Python method-of-characteristics prototype against measurements from a copper
reservoir–pipe–valve rig (15.49 m pipe, 0.020 m diameter, initial wave celerity
1239 m/s, 0.003 s valve closure), then implemented the selected model in the
WANDA engineering code. Their weighted assessment (user-input requirement and
stability weighted 1, computational effort and accuracy weighted 3) supports
PTSNet's three modes as an engineering progression — fixed baseline,
Reynolds-updated baseline, then sign-corrected unsteady addition — rather than
as three equally accurate options:

- **`steady`** is retained as the unchanged default and static anchor. In the
  paper's experiment it estimated the first pressure peak reasonably but
  overestimated later oscillation peaks because it cannot represent the
  frequency-dependent attenuation that grows in importance over the later
  transient history. It is the right choice for backward compatibility and
  short, first-peak-dominated checks, not for long-duration damping.
- **`quasi-steady`** updates the factor with local Reynolds number, as in
  PTSNet. Abdeldayem et al. note Jensen et al.'s finding that moving from
  steady to quasi-steady friction alone improved accuracy almost negligibly,
  with the useful gain coming from the unsteady term. PTSNet therefore retains
  quasi-steady friction mainly as a selectable intermediate mode and as the
  indispensable quasi-steady component beneath the unsteady source (the
  paper's \(f=f_q+f_u\) decomposition; PTSNet's `unsteady` mode likewise keeps
  the quasi-steady Darcy resistance and adds the IAB source). Do not expect
  the standalone quasi-steady mode to correct later-peak damping.
- **`unsteady`** uses the Vítkovský sign-corrected Brunone operator that
  Abdeldayem et al. selected: it had the highest weighted total in their
  matrix (69.5, ahead of uncorrected Brunone at 68), combining near-best
  accuracy (8.5/10) with moderate, linear-order (\(O(N)\)) cost, no required
  user input, and no observed numerical instability. It was also the only
  unsteady-friction model found in the engineering codes they surveyed in
  2021 — 18 of 21 codes used (quasi-)steady friction, while HAMMER, HYTRAN,
  and TSNet used Vítkovský friction — and WANDA then adopted it, with the
  authors reporting verification against the copper-rig measurements and
  improved wave damping, shape, and timing over quasi-steady friction across
  networks of varying pipe materials. PTSNet implements the same
  sign-corrected convective bracket (see "Corrected unsteady friction"),
  written here as a head-loss-gradient source rather than the paper's
  additive friction-factor bookkeeping, with the normalization made explicit.

Two practical consequences follow. First, the friction model has only a minor
effect at the first pressure peak; differences emerge from about the third
peak onward, so models should be judged on later peaks and full-trace error
(the paper uses a sum-of-squared-error over the measured head history), not
on the first peak alone. This matters most for the long, accurate pressure
histories the paper identifies — for example inverse-transient leakage
detection — where it concludes (quasi-)steady friction is inadequate. Second,
their cross-code comparison attributes part of the post-fifth-peak divergence
between TSNet, WANDA, and HAMMER to differing wave-speed adjustment schemes
and discretizations, reinforcing the matched-effective-wave-speed and
matched-effective-grid requirement stated above. Abdeldayem et al.'s scores
come from one copper rig and their own weighting choices, so they justify the
model *set* and the choice of the Vítkovský operator; they do not validate
PTSNet's implementation against experiment.

The models PTSNet does not offer are omitted on the same evidence: Hino's
velocity-only model improved later oscillations only slightly and remained
weak overall, Daily's acceleration model required a case-dependent empirical
constant and developed spurious peak instabilities, and uncorrected Brunone
friction is superseded by Vítkovský's sign correction.

## Quasi-steady friction

At each pipe point, quasi-steady mode computes

\[
Re = \frac{|V|D}{\nu}, \qquad
\nu = 1.004\times 10^{-6}\ \mathrm{m^2/s},
\]

using local velocity \(V=Q/A\), diameter \(D\), area \(A\), and the fixed
kinematic-viscosity default for water near 20 °C. All solver quantities are SI.
The Darcy factor is:

- \(f=64/Re\) for \(0<Re\le 2000\);
- the EPANET 2.2 cubic Moody-diagram interpolation for \(2000<Re<4000\);
- the Swamee–Jain approximation for \(Re\ge4000\):

\[
f = \frac{0.25}{
  \left[\log_{10}\left(\frac{\epsilon/D}{3.7}
  + \frac{5.74}{Re^{0.9}}\right)\right]^2}.
\]

Here \(\epsilon/D\) is the dimensionless relative roughness. The transition
interpolation is the Dunlop polynomial used by EPANET 2.2, not a linear blend
of laminar and turbulent factors. Note that the EPANET 2.2 manual prints the
\(f_b\) term below with the opposite sign to the EPANET source code
(`hydcoeffs.c`: \(f_b=(2+AC/(Y_2Y_3))f_a\) with \(AC=AA\cdot AB<0\)); PTSNet
follows the source-code form, which reproduces EPANET's computed factors.
For \(e=\epsilon/D\), its interpolation is

\[
\begin{aligned}
y_2 &= e/3.7 + 0.00328895476345,\\
y_3 &= -0.868588963807\ln(y_2),\\
f_a &= 1/y_3^2,\qquad
f_b = \left(2-\frac{0.00514214965799}{y_2y_3}\right)f_a,\\
r &= Re/2000,\\
X_1 &= 7f_a-f_b,\quad
X_2 = 0.128-17f_a+2.5f_b,\\
X_3 &= -0.128+13f_a-2f_b,\quad
X_4 = 0.032-3f_a+0.5f_b,\\
f &= X_1+r\left(X_2+r(X_3+rX_4)\right).
\end{aligned}
\]

At \(Re=2000\) the laminar expression is used; at \(Re=4000\) the turbulent
expression is used. At zero velocity the factor and drag are zero, avoiding
division by zero. The regime equations and interpolation follow the EPANET 2.2
User Manual and analysis algorithms (Rossman et al., 2020, reference 3; [EPA
EPANET algorithm notes](https://usepa.github.io/EPANET2.2/12_analysis_algorithms.html)).

The pointwise resistance coefficient supplied to the existing MOC
characteristic kernel is

\[
R = \frac{f\,\Delta x}{2gDA^2},
\]

so the solver's existing signed characteristic equations retain the
\(fV|V|\) Darcy resistance. The selected factor is computed from each worker's
local point arrays; the quasi-steady kernel uses the factor at the point
supplying each neighboring characteristic flow, keeping the factor and
\(|Q|\) in the same friction term. This adds no full-network flow history or
additional inter-worker communication.

### Initial roughness and fallbacks

PTSNet first obtains the initial factor \(f_0\) from its existing steady
hydraulic initialization — the shared static component, identical in all
three modes. For nonzero initial flow above the laminar range, the code
always calibrates a dimensionless equivalent roughness \(\epsilon/D\) to
reproduce \(f_0\) under the EPANET factor equation, at the initial Reynolds
number computed with the configured \(\nu\). There is no roughness-source
option and no \(\epsilon/D\) override: both would redefine the static
component. WNTR converts an INP's Darcy–Weisbach roughness to metres from
EPANET's flow-unit convention; that value is used only by the
laminar/zero-flow fallback below. Calibration searches
\(0\le\epsilon/D\le1\); this is an implementation bound, not a physical
limit on roughness. This hybrid calibration and local Reynolds update
follows the documented quasi-steady friction approach in Bentley HAMMER
(reference 4).

Roughness cannot be inferred from a laminar initial factor. In that case the
input Darcy roughness (when the INP uses Darcy–Weisbach and supplies it) or
smooth pipe (\(\epsilon/D=0\)) is assumed for subsequent changes in Reynolds
regime. For an initially zero-flow pipe, input Darcy roughness is used when
available. Without it, PTSNet retains its existing fixed-factor fallback
\(f=0.035\) for the initial steady condition and uses the smooth-pipe
assumption when flow subsequently changes. The original initial factor is
retained for the first MOC update; later updates use the pointwise local
Reynolds number.

This is quasi-steady friction: it follows the instantaneous local flow and
does not model transient wall shear, convolution history, or
acceleration-dependent unsteady friction. Agreement with another
implementation is a software comparison, not experimental validation.

### Quasi-steady parameters

One setting (also available on `FrictionConfig`) controls the dynamic
component of this mode:

| Setting | Default | Meaning |
|---|---|---|
| `kinematic_viscosity` [m²/s] | 1.004e-6 | ν in \(Re=\|V\|D/\nu\), for roughness calibration, quasi-steady resistance and the IAB coefficient. Must be finite and positive. Note: EPANET's own steady-state solve uses the INP `Viscosity` option; PTSNet's ν governs the transient Reynolds numbers and calibration, so keep the two consistent when comparing initial factors. |

The 2000/4000 Reynolds boundaries and the Dunlop and Vardy–Brown constants
are part of the named correlations above and are not exposed as parameters.
The EPANET regime structure above (laminar \(64/Re\), Dunlop transition,
Swamee–Jain turbulent) is the only friction-factor correlation; there is
no method selection. The settings keys that previously selected a method,
a roughness source, or a uniform ε/D override were removed (see the
migration note under "Friction configuration objects").

Calibration anchoring: changing ν re-inverts ε/D so the factor at the
*initial* Reynolds number still reproduces \(f_0\) — the static component
is unchanged, and ν shapes only the response away from the initial state.
If no \(\epsilon/D\in[0,1]\) can do so — for example when the smooth-pipe
factor at the chosen ν already exceeds \(f_0\) — the closest attainable
endpoint (0 or 1) is used, and the pipe is reported as not anchored:
`sim.friction.calibration_anchored` is `False` there and
`sim.friction.achieved_initial_friction_factor` records the factor
actually achieved at the initial state. Laminar and zero-flow initial
states are likewise reported as not anchored (roughness is not
identifiable there; see "Initial roughness and fallbacks"). The notebook
`examples/tsnetplus_tnet0_friction_parameters.ipynb` demonstrates the
per-model parameter effects under this contract, including the anchoring
diagnostics and the rejection of dynamically inapplicable parameters in
steady mode.

## Corrected unsteady friction

The `"unsteady"` selector uses the Vítkovský sign-corrected, instantaneous
acceleration form of the Brunone model (Brunone et al., 2000; Bergant et al.,
2001; Vítkovský et al., 2006; Abdeldayem et al., 2021; references 5, 7, 9,
and 10). Its total source
contains the same quasi-steady Darcy contribution described above and the
IAB gradient

\[
J_{\mathrm{IAB}} = \frac{k}{2g}
\left(
\frac{\partial V}{\partial t}
-a\,\operatorname{sign}(V)
\left|\frac{\partial V}{\partial x}\right|
\right),
\qquad k=\frac{\sqrt{C^*}}{2}.
\]

Here \(V=Q/A\) is signed velocity in m/s, \(a\) is wave speed in m/s, \(g\)
is gravitational acceleration in m/s², and \(J_{\mathrm{IAB}}\) is a
dimensionless head-loss gradient (m/m), not a head loss in metres. The
temporal acceleration uses adjacent time levels,
\((V^n-V^{n-1})/\Delta t\). It is set to zero for the first MOC update, which
starts from steady initial conditions. Spatial acceleration uses local
neighboring points: a centered difference inside a pipe and a one-sided
difference at its endpoints. No stencil crosses a pipe boundary. The
simulation supplies each point's along-pipe coordinate, derived from its
per-pipe uniform mesh, so the interior stencil is the second-order
three-point formula for possibly unequal neighbouring spacings
\(h_-=x_i-x_{i-1}\) and \(h_+=x_{i+1}-x_i\); it reduces to the usual centered
difference when \(h_-=h_+\). Pipe ends use a first-order one-sided difference
over the actual neighbouring interval. PTSNet's grid generation still
creates a uniform mesh within each pipe (spacing may differ between pipes);
the coordinate-based stencil additionally supports non-uniform point
coordinates when `spatial_coordinates` is supplied to
`iab_friction_gradient`, while omitting it retains the legacy
uniform-spacing (`dx`) stencil.

The Vardy shear-decay coefficient is

\[
C^* =
\begin{cases}
0.00476, & Re \le 2000,\\[2pt]
\displaystyle\frac{7.41}{Re^{\log_{10}(14.3/Re^{0.05})}}, & Re > 2000,
\end{cases}
\qquad Re=\frac{|V|D}{\nu}.
\]

PTSNet adopts the laminar value \(0.00476\). Jensen et al. (2018, reference 6)
print \(0.000476\) in the paper's main-text equation but use \(0.00476\) in their
appendix implementation; this is an apparent factor-of-ten discrepancy. The
adopted value is the agreed implementation choice, consistent with the value
in Jensen et al.'s appendix code, and is explicitly covered by the formula tests.

### IAB normalization and parameter choices

The default coefficient normalization is the friction-factor form shown above:

\[
J_{\mathrm{IAB}} = \frac{k}{2g}
\left(
\frac{\partial V}{\partial t}
-a\,\operatorname{sign}(V)\left|\frac{\partial V}{\partial x}\right|
\right).
\]

Set `iab_normalization="momentum-source"` in `settings` to use the alternative
prefactor \(k/g\), twice the default. This option changes the prefactor only; it
does not reproduce every sign and spatial-stencil detail in Jensen et al.'s
printed momentum-source equation or appendix implementation (reference 6).
The default `"friction-factor"` normalization is unchanged.

The run-level settings are:

```python
settings = {
    "friction_model": "unsteady",
    "iab_normalization": "friction-factor",  # or "momentum-source"
    "iab_k": None,                            # or a finite non-negative scalar
    "iab_laminar_c_star": 0.00476,           # 0.000476 is available for sensitivity
}
```

With `iab_k=None`, PTSNet computes \(k=\sqrt{C^*}/2\) locally from Reynolds
number. The following \(k\) values are derived from that formula, not measured
or fitted calibration values:

| Branch / Reynolds number | \(C^*\) used | Derived \(k\) |
| --- | ---: | ---: |
| Laminar, default | 0.00476 | approximately 0.0345 |
| Laminar sensitivity | 0.000476 | approximately 0.0109 |
| Turbulent, \(Re=10^4\) | Vardy relation | approximately 0.0167 |
| Turbulent, \(Re=10^5\) | Vardy relation | approximately 0.00742 |
| Turbulent, \(Re=10^6\) | Vardy relation | approximately 0.00370 |

A finite, non-negative `iab_k` supplies the same constant \(k\) at every pipe
point and time step, taking precedence over the Reynolds-dependent value.
`iab_k=0` removes the IAB contribution, so `unsteady` reduces to `quasi-steady`
under otherwise identical settings. `iab_laminar_c_star` must be finite and
positive; it affects only the laminar \(C^*\) branch and is still validated
when a constant `iab_k` is supplied.

The named coefficient calculation is selected with
`iab_coefficient_method` (default `"vardy_brown"`, the \(C^*\) relation
above). `"constant"` requires `iab_k` to be set and makes the constant-\(k\)
precedence explicit; supplying `iab_k` under `"vardy_brown"` keeps the
legacy behaviour. The empirical constants of the Vardy–Brown relation are
part of that named correlation and are not exposed individually. Note the
piecewise \(C^*\) definition is discontinuous at Re = 2000: the turbulent
branch evaluates to about 0.003989 there against the laminar 0.00476 (about
8.5% in \(k=\sqrt{C^*}/2\)), so points crossing the cutoff see a small abrupt
coefficient change. This is retained as documented rather than smoothed.
`J_IAB` is a signed source term in the solver's internal along-pipe
coordinate (pipe endpoints may be reordered during initialisation), not a
sign-definite dissipation.

Constant coefficients reported in the literature are case- and
convention-dependent. For example, Zhou et al. (2019, reference 13) tested
\(k=0,\ 0.005,\ 0.015,\ 0.03\) and suggested approximately \(0.015\) for their
rapid-filling vertical-pipe case with trapped air. Their equation uses a
different normalization/sign convention, so these constants are not directly
transferable to PTSNet's default equation. This is a conference case study, not
a recommended universal value or a TNET3 calibration. Do not override the
Reynolds-dependent default without data from a comparable event and an explicit
conversion to the same equation convention; record the calibration data and
uncertainty. The proceedings full text was not independently retrieved for
this guide, so verify the reported values and equation convention against the
original source before attempting any conversion. Duan et al. (2017, reference
12) discuss evaluating whether unsteady friction is relevant for the transient
being modelled.

The IAB gradient is integrated along each MOC characteristic over its
time-step travel distance. Its velocity-scale contribution is
\(g\Delta t J_{\mathrm{IAB}}\); equivalently, its characteristic head
increment is \(a\Delta t J_{\mathrm{IAB}}\) metres. PTSNet subtracts this
increment from the plus-characteristic compatibility constant and adds it to
the minus-characteristic constant. The same modified compatibility constants
are used by interior points and the existing node, reservoir, tank, valve,
pump, and dead-end boundary solvers. The Darcy component continues to use the
existing local quasi-steady MOC resistance, so the steady and quasi-steady
selectors are unchanged.

Only current and previous local flow state is needed for the temporal
difference; the solver's two-column state buffer already holds these adjacent
levels. Spatial stencils use neighboring points supplied by the existing point
partition/dependency mechanism. The model adds no duration-sized per-point
history, global flow gather, or additional inter-worker communication.
This is consistent with the local vectorized and distributed MOC design
described for PTSNet (references 1 and 2).

This instantaneous model is an approximation, not a convolution-based
frequency-dependent wall-shear model. It does not represent fluid-structure
interaction, cavitation, two-phase flow, or temperature-dependent viscosity.
The laminar coefficient discrepancy above is retained transparently rather
than treated as experimentally resolved. Neither formula tests nor agreement
between software implementations establish experimental accuracy.

### Remaining modelling gaps identified by Abdeldayem et al. (2021)

The paper also identifies capability PTSNet does not yet have. These are
documented here as future-work requirements, not implemented features:

1. **Convolution-based frequency-dependent friction** (Zielke, 1968,
   reference 11; Vardy and Brown weighting functions, reference 8). In
   Abdeldayem et al.'s comparison the convolution model was the most accurate
   (10/10, with the best damping and wave attenuation), ahead of Vítkovský
   friction, but it ranked last on computational effort (2/10): their direct
   convolution cost grew polynomially (\(O(N^2)\) in simulation length) and
   required the discharge history from the start of the event, becoming heavy
   after a few seconds. That conflicts with the local, history-free design
   above, which needs only the current and previous flow levels. A future
   optional convolution mode would need its own specification — weighting
   function per flow regime, an efficient recursive or truncated evaluation
   rather than direct convolution, per-point history/state storage and its
   MPI memory scaling, and a validated normalization conversion — before it
   could be offered as PTSNet's high-accuracy mode for long transient traces.
2. **Viscoelastic pipe-wall behaviour for plastic pipes.** In the paper's
   WANDA material sweep (a synthetic study, not a plastic-pipe experiment),
   the PVC case was judged unrealistic precisely because viscoelastic effects
   are the major damping mechanism in later oscillations when unsteady
   friction is the only damping addition, and the authors conclude that
   implementing pipe-wall rheological behaviour is crucial as PVC and HDPE
   enter distribution networks. PTSNet's per-pipe wave speed is an elastic
   parameter only; it carries no creep or retardation state. For plastic-pipe
   networks, therefore, `unsteady` friction must not be interpreted as a
   substitute for viscoelastic wall damping, and adding that physics needs a
   separate specification with measured plastic-pipe validation data.
3. **A machine-readable experimental benchmark.** The copper-rig measurements
   behind the paper's model comparison are a candidate validation case, but
   the article publishes the traces as figures and states that extended data
   are available on request. PTSNet holds no machine-readable copy, so the
   TNET3 and TSNet Plus comparisons in this guide remain numerical-sensitivity
   and code-to-code evidence only; obtaining the underlying measured traces
   would be the prerequisite for any experimental-validation claim about the
   `unsteady` mode.

## Choosing a time step and effective grid

PTSNet's `time_step` is a requested value, not always the value used by the
solver. The default `wave_speed_method="optimal"` can change the effective time
step and pipe wave speeds while choosing integer segment counts to align
characteristics across the network. With `wave_speed_method="user"`, the
requested time step is retained, but each pipe's segment count is derived from
its length and desired wave speed, and its wave speed can be adjusted to align
the characteristic grid. Thus time and space resolution are coupled: there is
no independent segment-count control. In either method, CFL alignment is a
numerical scheme condition, not evidence that the solution is accurate or
physically validated.

For a refinement comparison where each requested time step must be held fixed,
use `"user"` and record the actual settings after constructing the simulation.
For example:

```python
from ptsnet.simulation.sim import PTSNETSimulation
from ptsnet.utils.io import get_example_path

requested_time_step = 0.005
sim = PTSNETSimulation(
    workspace_name="grid-check",
    inpfile=get_example_path("TNET3"),
    settings={
        "time_step": requested_time_step,
        "duration": 10.0,
        "default_wave_speed": 1000.0,
        "wave_speed_method": "user",
        "friction_model": "unsteady",
        "iab_normalization": "friction-factor",
        "iab_k": None,
        "iab_laminar_c_star": 0.00476,
        "save_results": False,
        "parallel": False,
    },
)

print("requested time step [s]:", requested_time_step)
print("effective time step [s]:", sim.time_step)
print("time samples:", sim.settings.time_steps)
print("last sampled time [s]:", sim.time_stamps[-1])
print("total pipe segments:", sim.num_segments)

pipes = sim.ss["pipe"]
for i, name in enumerate(pipes.labels):
    courant = pipes.wave_speed[i] * sim.time_step / pipes.dx[i]
    print(
        name,
        "segments:", int(pipes.segments[i]),
        "dx [m]:", pipes.dx[i],
        "desired a [m/s]:", pipes.desired_wave_speed[i],
        "effective a [m/s]:", pipes.wave_speed[i],
        "adjustment [%]:", pipes.wave_speed_adjustment[i],
        "CFL:", courant,
    )
```

The `sim.ss["pipe"]` values are the initialized mesh and wave-speed values used
by the solver. Compare these effective values, not just the input settings.
`duration` determines the number of stored time samples; because the initial
state is included at \(t=0\), the last sample is one time step before
`time_steps * sim.time_step`. For example, a 10 s configured duration with
`time_step=0.005` s gives 2,000 samples and a last sample at 9.995 s.

The Courant number for a pipe is \(a\Delta t/\Delta x\), using its effective
wave speed and spacing. Under `"user"` PTSNet adjusts wave speed so this ratio
is approximately one after segment counts are rounded. Refining `time_step`
therefore also changes segment counts, spacing, and sometimes adjusted wave
speeds. Treat a time-step study as a coupled time/space refinement and check
waveform changes; CFL alignment alone is not a convergence test.

## Reproduce the TNET3 study

The [study script](../publication/friction_model_study.py) and
[notebook](../publication/friction_model_study.ipynb) use the same reusable
Python functions. From the repository root, run the full deterministic study
with:

```sh
python publication/friction_model_study.py --output-dir /tmp/ptsnet-friction-study
```

The default run compares all three friction models on TNET3 with `VALVE-179`
closing linearly from setting 1 to 0 over 0.1–0.2 s, and records head at
`408-A`, `JUNCTION-23`, and `JUNCTION-13`. It uses a configured duration of
10 s, desired wave speed of 1000 m/s, `wave_speed_method="user"`, and requested
time steps of 0.01, 0.005, 0.0025, and 0.00125 s. Four additional cases test
the alternate laminar \(C^*\), the `"momentum-source"` normalization,
`iab_k=0`, and the literature example `iab_k=0.015`. The last is a
convention-sensitive literature sensitivity, not a TNET3 calibration.

The script writes CSV/JSON metadata and figures to the selected output
directory. Metadata records the requested and effective time step, sample
count, simulated interval, per-pipe segment count and spacing, desired and
effective wave speeds, CFL values, IAB parameters, and runtime conditions.
Use `--smoke` for a shorter end-to-end check; it is not a replacement for the
full refinement study.

In the recorded full run, the user-wave-speed method held the requested time
steps and produced the following coupled grids:

| Requested \(\Delta t\) [s] | Samples | Total segments | Pipe spacing range [m] | Largest absolute wave-speed adjustment |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | 1,000 | 3,755 | 7.620–11.582 | 23.8% |
| 0.005 | 2,000 | 7,512 | 4.572–5.791 | 15.8% |
| 0.0025 | 4,000 | 15,021 | 2.438–2.629 | 5.16% |
| 0.00125 | 8,000 | 30,052 | 1.219–1.295 | 3.63% |

All reported CFL values were approximately one by construction. The sampled
interval is shorter than the configured duration because the initial state is
sample zero.

The finest tested grid is only a numerical reference, not a demonstrated
converged solution. For the unsteady model, waveform RMSE against the
0.00125 s reference (linear interpolation to each coarser time grid) was:

| Observation node | 0.01 s | 0.005 s | 0.0025 s |
| --- | ---: | ---: | ---: |
| `408-A` | 14.09 m | 5.93 m | 5.74 m |
| `JUNCTION-23` | 4.53 m | 3.74 m | 1.17 m |
| `JUNCTION-13` | 4.95 m | 1.64 m | 1.26 m |

These differences remain material, particularly near the valve; the study does
not establish numerical convergence. The refinement CSV also reports peak-head
and arrival-time differences. TNET3 has no measured transient trace in the
repository, so these results do not establish physical accuracy or validate
the IAB coefficients.

At 0.005 s (1,999 integration intervals), the recorded serial runtime medians
over three repetitions were 0.598 s for `steady`, 1.083 s for `quasi-steady`,
and 1.957 s for `unsteady`. These measurements used results-saving disabled;
the script records warm-up, spread, software versions, and hardware separately.
They are local timings for this case and host, not general performance
estimates. They are not directly comparable to the much shorter pre-change
benchmark near the top of this page.

## Optional TSNet Plus comparison

PTSNet includes an optional integration regression that runs the same
reservoir–pipe–valve closure in PTSNet and TSNet Plus for `steady`,
`quasi-steady`, and `unsteady` friction. It compares head and flow histories at
an interior pipeline station and at the reservoir, valve-side junctions, and
outlet. The shared INP uses SI-converted Darcy roughness of 0.0001 m, a
1000 m/s wave speed, a 0.01 s time step, the common
`1.004e-6 m²/s` kinematic-viscosity default, and a linear six-sample valve
closure.

The recorded comparison used the `affinity` Python environment and corrected
TSNet Plus integration checkout at commit `5feeaca`. It passed for steady,
quasi-steady, and unsteady friction (three integration cases passed). To
reproduce it, make that checkout available on `PYTHONPATH` and run the command
below. Any agreement is code-to-code regression evidence only, not experimental
validation.

The test allows a one-time-step phase alignment because PTSNet refreshes valve
coefficients before applying a scheduled setting, while TSNet Plus applies its
valve operation rule at the current update index. Value tolerances are stated
in the test in metres and cubic metres per second. TSNet Plus remains a
test-only dependency and is not added to PTSNet's runtime requirements. If its
source checkout is unavailable, pytest reports this test as skipped.

From the PTSNet repository root, run the comparison in the Python environment
used for PTSNet, with `TSNETPLUS_SOURCE_DIR` set to the corrected checkout at
commit `5feeaca`:

```sh
PYTHONPATH="${TSNETPLUS_SOURCE_DIR}:${PYTHONPATH}" \
  python -m pytest -q tests/integration/test_tsnetplus_agreement.py
```

`TSNETPLUS_SOURCE_DIR` should point to the TSNet Plus repository root containing
the `tsnetplus` package.

Run the local formula and solver regressions with:

```sh
python -m pytest -q tests/test_friction.py
```

The PTSNet test suite can be run with `python -m pytest -q`. These are
code-verification checks, not physical validation.

## References / evidence

1. Riaño-Briceño, G., Sela, L., and Hodges, B. R. (2022). “PTSNet: A Parallel
   Transient Simulator for Water Transport Networks based on vectorization and
   distributed computing.” *Environmental Modelling & Software*, 158, 105554.
   [doi:10.1016/j.envsoft.2022.105554](https://doi.org/10.1016/j.envsoft.2022.105554).
2. Riaño-Briceño, G., Sela, L., and Hodges, B. R. (2022). “Distributed and
   vectorized method of characteristics for fast transient simulations in
   water distribution systems.” *Computer-Aided Civil and Infrastructure
   Engineering*, 37, 163–184.
   [doi:10.1111/mice.12709](https://doi.org/10.1111/mice.12709).
3. Rossman, L. A., Woo, H., Tryby, M., Shang, F., Janke, R., and Haxton, T.
   (2020). *EPANET 2.2 User Manual*. EPA/600/R-20/133, §§3.3 and 13.1.
   [Manual PDF](https://19january2021snapshot.epa.gov/sites/static/files/2020-05/documents/epanet_userss_manual_2.2.0.pdf).
4. Bentley Systems. *HAMMER CONNECT Edition Help*: “Quasi-Steady Friction,”
   “Selecting the Transient Friction Method,” and “Unsteady or Transient
   Friction.”
   [Quasi-steady friction](https://docs.bentley.com/LiveContent/web/Bentley%20HAMMER%20SS6-v1/en/GUID-47F20F66-BB49-4D69-95F4-EE4BFE33FFB1.html);
   [model selection](https://docs.bentley.com/LiveContent/web/Bentley%20HAMMER%20SS6-v1/en/GUID-ED359106-8917-491F-A42C-38CB1AD0C117.html);
   [unsteady friction](https://docs.bentley.com/LiveContent/web/Bentley%20HAMMER%20SS6-v1/en/GUID-B1F7871E-736C-48C6-93AE-81560FB462EE.html).
5. Abdeldayem, O. M., Ferràs, D., van der Zwan, S., and Kennedy, M. (2021).
   “Analysis of Unsteady Friction Models Used in Engineering Software for
   Water Hammer Analysis: Implementation Case in WANDA.” *Water*, 13(4), 495.
   [doi:10.3390/w13040495](https://doi.org/10.3390/w13040495).
6. Jensen, R. K., Larsen, J. K., Lassen, K. L., Mandø, M., and Andreasen, A.
   (2018). “Implementation and Validation of a Free Open Source 1D Water
   Hammer Code.” *Fluids*, 3(3), 64.
   [doi:10.3390/fluids3030064](https://doi.org/10.3390/fluids3030064).
7. Brunone, B., Karney, B. W., Mecarelli, M., and Ferrante, M. (2000).
   “Velocity Profiles and Unsteady Pipe Friction in Transient Flow.” *Journal
   of Water Resources Planning and Management*, 126(4), 236–244.
   [doi:10.1061/(ASCE)0733-9496(2000)126:4(236)](https://doi.org/10.1061/(ASCE)0733-9496(2000)126:4(236)).
8. Vardy, A. E., and Brown, J. M. B. (1995). “Transient, Turbulent, Smooth Pipe
   Friction.” *Journal of Hydraulic Research*, 33(4), 435–456.
   [doi:10.1080/00221689509498654](https://doi.org/10.1080/00221689509498654).
9. Bergant, A., Simpson, A. R., and Vítkovský, J. P. (2001). “Developments in
   Unsteady Pipe Flow Friction Modelling.” *Journal of Hydraulic Research*,
   39(3), 249–257.
   [doi:10.1080/00221680109499828](https://doi.org/10.1080/00221680109499828).
10. Vítkovský, J. P., Bergant, A., Simpson, A. R., and Lambert, M. F. (2006).
    “Systematic Evaluation of One-Dimensional Unsteady Friction Models in
    Simple Pipelines.” *Journal of Hydraulic Engineering*, 132(7), 696–708.
    [doi:10.1061/(ASCE)0733-9429(2006)132:7(696)](https://doi.org/10.1061/(ASCE)0733-9429(2006)132:7(696)).
11. Zielke, W. (1968). “Frequency-Dependent Friction in Transient Pipe Flow.”
    *Journal of Basic Engineering*, 90(1), 109–115.
    [doi:10.1115/1.3605049](https://doi.org/10.1115/1.3605049).
12. Duan, H. F., Meniconi, S., Lee, P. J., Brunone, B., and Ghidaoui, M. S.
    (2017). “Local and integral energy-based evaluation for the unsteady
    friction relevance in transient pipe flows.” *Journal of Hydraulic
    Engineering*, 143(7), 04017015.
    [doi:10.1061/(ASCE)HY.1943-7900.0001304](https://doi.org/10.1061/(ASCE)HY.1943-7900.0001304).
13. Zhou, L., Elong, A. J., and Karney, B. W. (2019). “Unsteady Friction in a
    Rapid Filling Pipeline with Trapped Air.” *Proceedings of the 38th IAHR
    World Congress*, 3386–3393.
    [doi:10.3850/38WC092019-1818](https://doi.org/10.3850/38WC092019-1818).

PTSNet's comparisons and regression tests provide software implementation
evidence only; they do not independently validate the model against
experimental measurements.
