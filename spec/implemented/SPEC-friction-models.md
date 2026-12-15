# Spec: Quasi-Steady and Unsteady Friction for PTSNet — V1

**Status:** Obsolete — superseded by `SPEC-iab-friction-contract.md`,
`SPEC-tnet3-friction-study.md`, and `SPEC-friction-guidance.md`.
**Scope:** PTSNet and TSNet Plus

> This is a historical proposal for an earlier implementation effort. It is
> retained for context, but is no longer an active specification or source of
> requirements. Use the capability map and the three linked approved
> specifications for the current friction-model evaluation.

## Objective

Add regime-aware quasi-steady and instantaneous-acceleration-based unsteady
friction to PTSNet while preserving its existing steady-friction default,
distributed execution, and vectorized point computation. Correct the
corresponding TSNet Plus reference implementations so comparisons are
mathematically meaningful, while retaining the former TSNet Plus unsteady
implementation as an explicit legacy mode.

Success means the friction equations pass independent formula-level tests,
the PTSNet implementation agrees with corrected TSNet Plus on a matched
transient case for all three active friction models, and the documentation in
both packages explains the models, assumptions, limits, and evidence.

## Agreed decisions and assumptions

- PTSNet's current steady friction remains the default and retains its current
  behavior.
- PTSNet selects the friction model through its existing `settings` mapping,
  using a new `friction_model` setting. TSNet Plus retains its existing
  `friction` argument.
- The active unsteady model is the corrected Vítkovský-modified
  Brunone/IAB formulation. It uses local time and space differences, not a
  convolution over the full velocity history.
- TSNet Plus exposes its prior unsteady behavior only through
  `friction="unsteady_legacy"`; `friction="unsteady"` selects the corrected
  model. The legacy behavior is retained for reproducibility and documented
  as scientifically superseded.
- Quasi-steady friction in both packages uses the HAMMER/EPANET-style hybrid
  agreed with the user: calibrate an equivalent relative roughness to the
  initial steady factor when possible, then update the factor from local
  Reynolds number. Use input Darcy–Weisbach roughness for zero-flow pipes when
  available; otherwise retain PTSNet's existing `0.035` fixed-factor fallback.
- Use a common kinematic-viscosity default of \(1.004\times10^{-6}\,\mathrm{m^2/s}\)
  for water, matching TSNet Plus's current default. Temperature-dependent fluid
  properties are outside this version.
- The comparison case is a small, deterministic reservoir–pipe–valve closure.
  Solver-to-solver agreement is code-to-code verification, not experimental
  validation.
- Cross-solver tests are integration tests. TSNet Plus is a test-only
  dependency of PTSNet and is not added to PTSNet's runtime dependencies.

## Numerical behavior

### Steady friction

The existing fixed initial Darcy–Weisbach factor and its application remain
unchanged when `friction_model="steady"` (or when the option is omitted).

### Quasi-steady friction

At each pipe point, compute

\[
Re = \frac{|V|D}{\nu}.
\]

Use the Darcy friction-factor regimes documented in the EPANET 2.2 User
Manual:

- \(f=64/Re\) for \(Re<2000\);
- the Swamee–Jain approximation to Colebrook–White for \(Re>4000\);
- EPANET's cubic interpolation from the Moody diagram for
  \(2000<Re<4000\). At the boundaries, use the laminar and turbulent
  formulas, respectively.

The signed Darcy resistance remains proportional to \(fV|V|\). The
implementation must avoid division by zero and return zero drag at zero
velocity. Convert the input's Darcy roughness to a dimensionless relative
roughness before evaluating the turbulent correlation.

For nonzero initial flow, derive an equivalent roughness that reproduces the
existing initial factor under the selected regime-aware correlation where
identifiable. If roughness is not identifiable in the laminar regime, use
input Darcy roughness when available; otherwise use a deterministic smooth-pipe
assumption for subsequent regime changes while preserving the original initial
factor at time zero. For initially zero-flow pipes, use input Darcy roughness
when available; otherwise use the existing fixed `0.035` factor. Document
these fallbacks and test them explicitly.

### Unsteady friction

Use the Vítkovský sign-corrected instantaneous-acceleration model in the
pipe's declared coordinate direction. In unsteady mode, the total friction
source is the quasi-steady Darcy term plus this IAB contribution:

\[
J_u = \frac{k}{2g}
\left(
\frac{\partial V}{\partial t}
-a\,\operatorname{sign}(V)
\left|\frac{\partial V}{\partial x}\right|
\right),
\qquad
k=\frac{\sqrt{C^*}}{2}.
\]

Here \(J_u\) is a friction head-loss gradient (dimensionless), not a head loss
in metres. The MOC characteristic update must integrate this source term; its
velocity contribution is \(g\Delta t J_u\), with the compatibility-equation
sign applied for each characteristic. Do not add the gradient directly to a
velocity increment.

Use \(C^*=0.00476\) for \(Re\le2000\) and

\[
C^* = \frac{7.41}{Re^{\log_{10}(14.3/Re^{0.05})}}
\]

for turbulent flow, following the Vardy shear-decay coefficient used by
HAMMER and the TSNet Plus appendix implementation. The Jensen et al. (2018)
paper prints \(0.000476\) in its main-text equation but \(0.00476\) in its
appendix code; the documentation must disclose this apparent factor-of-ten
source discrepancy and identify the value adopted.

Estimate temporal acceleration from adjacent time levels and spatial
acceleration with an MOC-consistent local stencil. The first step starts from
steady conditions with zero temporal acceleration. Handle zero and reversed
flow without undefined signs or divisions. Apply the same selected friction
increment consistently in characteristic head and velocity updates, including
dead-end boundaries.

The IAB model requires only local point state and neighboring spatial values.
It must not introduce full-duration per-point history storage or global
gathers. Any additional neighboring values needed at partition boundaries must
use PTSNet's existing dependency/communication model.

## Public interface and compatibility

PTSNet adds `friction_model="steady"` to `PTSNETSettings` and accepts:

- `"steady"`
- `"quasi-steady"`
- `"unsteady"`

The default remains `"steady"`. Invalid values fail early with a clear error.
For example:

```python
sim = PTSNETSimulation(
    workspace_name="valve-closure",
    inpfile="network.inp",
    settings={"friction_model": "quasi-steady"},
)
```

TSNet Plus keeps its public `friction` argument and the same three active model
names. The old unsteady equations remain available only as
`friction="unsteady_legacy"` and produce a deprecation warning. Python, Numba,
and original/reference kernels must agree on each active model within stated
floating-point tolerances.

No new runtime dependency is introduced.

## Parallel and performance requirements

- Keep friction calculations local to each worker's point arrays and compatible
  with the existing compiled/vectorized kernels.
- Do not gather full-network flow histories or add cross-worker synchronization
  beyond existing point dependencies.
- Include a serial-versus-multi-rank consistency check for the test case where
  MPI is available.
- Measure a representative PTSNet run before and after the change. Report
  measurements; do not claim a speedup without evidence.

## Testing strategy

### Formula and edge-case tests

In both repositories, test:

- steady friction's unchanged default behavior;
- laminar, transitional, and turbulent quasi-steady factors against independent
  EPANET-based reference calculations;
- initial-factor calibration and zero-flow roughness/fallback behavior;
- zero velocity, both flow directions, and flow reversal;
- the IAB coefficient, acceleration terms, MOC time integration, and expected
  \(\Delta t\) scaling;
- consistency between the IAB friction contribution used in head and velocity
  compatibility updates, including dead-end boundaries;
- the retained `unsteady_legacy` behavior and warning in TSNet Plus.

Regression tests must cover all maintained TSNet Plus kernels and PTSNet's
compiled and non-compiled interior implementations where applicable.

### Cross-solver and parallel tests

Add optional PTSNet integration tests that run the same reservoir–pipe–valve
closure through PTSNet and TSNet Plus for steady, quasi-steady, and unsteady
friction. Match initial conditions, wave speed, roughness policy, viscosity,
time step, valve operation, and observation locations. Compare head and flow
histories at an interior pipe point and relevant boundary nodes using explicit
numerical tolerances. The test must clearly skip when the test-only TSNet Plus
dependency is unavailable and be run explicitly in the dual-repository
development environment.

Check that PTSNet produces consistent results in serial and multi-rank runs
when MPI is available. The integration case is a regression comparison, not
proof of experimental accuracy.

### Commands

Run each package's test suite from its repository root:

```sh
python -m pytest -q
```

Run PTSNet's optional cross-solver test with TSNet Plus installed or importable
through `PYTHONPATH`:

```sh
PYTHONPATH="${TSNETPLUS_SOURCE_DIR}:${PYTHONPATH}" \
  python -m pytest -q tests/integration/test_tsnetplus_agreement.py
```

Run an MPI consistency case with the MPI-enabled environment and the project's
existing launcher, for example:

```sh
mpiexec -n 2 python tests/integration/run_friction_case.py
```

The active development environment currently lacks Numba: TSNet Plus baseline
tests produced 9 passes and 1 failure during Numba import. Verification must be
rerun in an environment satisfying each package's declared dependencies.

## Documentation requirements

Document the implemented equations, units, defaults, roughness calibration,
regime handling, fallbacks, model limitations, legacy option, and reproducible
comparison-test command in both packages. Include a References/Evidence section
in both package documentation with the sources below; cite sources inline where
they support equations or claims.

- PTSNet: add a friction-model guide under `docs/` and link it from
  `README.md`. Explain how local friction state fits the DV-MOC vectorized and
  distributed execution.
- TSNet Plus: update `docs/transient.rst` and `docs/reference.rst`; document
  the corrected active model, its API selector, and `unsteady_legacy`.
- Clearly distinguish published equations, software-specific numerical
  choices, assumptions, and code-to-code comparisons. Do not claim experimental
  validation from solver agreement alone.

## Evidence and references to include in both packages

1. Riaño-Briceño, G., Sela, L., and Hodges, B. R. (2022). “PTSNet: A Parallel
   Transient Simulator for Water Transport Networks based on vectorization and
   distributed computing.” *Environmental Modelling & Software*, 158, 105554.
   https://doi.org/10.1016/j.envsoft.2022.105554
2. Riaño-Briceño, G., Sela, L., and Hodges, B. R. (2022). “Distributed and
   vectorized method of characteristics for fast transient simulations in
   water distribution systems.” *Computer-Aided Civil and Infrastructure
   Engineering*, 37, 163–184. https://doi.org/10.1111/mice.12709
3. Rossman, L. A., Woo, H., Tryby, M., Shang, F., Janke, R., and Haxton, T.
   (2020). *EPANET 2.2 User Manual*. EPA/600/R-20/133, especially §§3.3 and
   13.1. https://19january2021snapshot.epa.gov/sites/static/files/2020-05/documents/epanet_userss_manual_2.2.0.pdf
4. Bentley Systems. *HAMMER CONNECT Edition Help*: “Quasi-Steady Friction,”
   “Selecting the Transient Friction Method,” and “Unsteady or Transient
   Friction.”
   - Quasi-steady: https://docs.bentley.com/LiveContent/web/Bentley%20HAMMER%20SS6-v1/en/GUID-47F20F66-BB49-4D69-95F4-EE4BFE33FFB1.html
   - Model selection: https://docs.bentley.com/LiveContent/web/Bentley%20HAMMER%20SS6-v1/en/GUID-ED359106-8917-491F-A42C-38CB1AD0C117.html
   - Unsteady: https://docs.bentley.com/LiveContent/web/Bentley%20HAMMER%20SS6-v1/en/GUID-B1F7871E-736C-48C6-93AE-81560FB462EE.html
5. Abdeldayem, O. M., Ferràs, D., van der Zwan, S., and Kennedy, M. (2021).
   “Analysis of Unsteady Friction Models Used in Engineering Software for
   Water Hammer Analysis: Implementation Case in WANDA.” *Water*, 13(4), 495.
   https://doi.org/10.3390/w13040495
6. Jensen, R. K., Larsen, J. K., Lassen, K. L., Mandø, M., and Andreasen, A.
   (2018). “Implementation and Validation of a Free Open Source 1D Water
   Hammer Code.” *Fluids*, 3(3), 64.
   https://doi.org/10.3390/fluids3030064
7. Brunone, B., Karney, B. W., Mecarelli, M., and Ferrante, M. (2000).
   “Velocity Profiles and Unsteady Pipe Friction in Transient Flow.” *Journal
   of Water Resources Planning and Management*, 126(4), 236–244.
   https://doi.org/10.1061/(ASCE)0733-9496(2000)126:4(236)
8. Vardy, A. E., and Brown, J. M. B. (1995). “Transient, Turbulent, Smooth Pipe
   Friction.” *Journal of Hydraulic Research*, 33(4), 435–456.
   https://doi.org/10.1080/00221689509498654
9. Bergant, A., Simpson, A. R., and Vítkovský, J. P. (2001). “Developments in
   Unsteady Pipe Flow Friction Modelling.” *Journal of Hydraulic Research*,
   39(3), 249–257. https://doi.org/10.1080/00221680109499828
10. Vítkovský, J. P., Bergant, A., Simpson, A. R., and Lambert, M. F. (2006).
    “Systematic Evaluation of One-Dimensional Unsteady Friction Models in
    Simple Pipelines.” *Journal of Hydraulic Engineering*, 132(7), 696–708.
    https://doi.org/10.1061/(ASCE)0733-9429(2006)132:7(696)
11. Zielke, W. (1968). “Frequency-Dependent Friction in Transient Pipe Flow.”
    *Journal of Basic Engineering*, 90(1), 109–115.
    https://doi.org/10.1115/1.3605049

## Code style

Keep the numerical formula separate from orchestration and document units at
the friction-kernel interface. Follow existing PTSNet array conventions, for
example:

```python
reynolds = np.abs(velocity) * diameter / kinematic_viscosity
friction_factor = darcy_friction_factor(reynolds, relative_roughness)
```

The implementation must use the solver's existing compiled/vectorized boundary
and preserve the signed \(V|V|\) resistance term.

## Boundaries

- **Always:** Keep steady friction the default; preserve PTSNet's distributed
  point ownership; use SI units internally; test zero flow and reversals; cite
  sources in both packages; report actual verification and limitations.
- **Ask first:** Add runtime dependencies, change default friction behavior,
  change CI configuration, or expand V1 to a convolution-based model or
  experimental calibration.
- **Never:** Treat TSNet Plus output as independent physical validation, silently
  discard its old unsteady implementation, or claim improved accuracy or
  performance without evidence.

## Success criteria

1. Existing steady-mode regression tests pass in both repositories.
2. Regime-aware quasi-steady factor tests pass for laminar, transition,
   turbulent, zero-flow, and roughness-calibration cases.
3. IAB formula tests verify sign, units, time integration, flow reversal,
   boundary consistency, and initial conditions.
4. PTSNet integration tests compare all three active friction models against
   TSNet Plus on the same small closure case within declared tolerances.
5. PTSNet serial/multi-rank consistency is verified where MPI is available.
6. Both package documentations describe the final behavior and cite all
   evidence sources above.
7. No new runtime dependency is added, and measured performance results are
   reported without overstated claims.

## Out of scope

- Convolution-based Zielke or Vardy–Brown unsteady friction in V1.
- Pipe-wall viscoelasticity, fluid–structure interaction, cavitation, or
  two-phase transients.
- Experimental calibration or a claim that the selected IAB model is accurate
  for every network, Reynolds number, pipe material, or transient.
- Changing PTSNet's default from steady friction.

## Open questions

None block the scope. The `friction_model` settings name, shared default
viscosity, and deterministic roughness fallbacks above are proposed interface
and numerical choices for review with this specification.
