# Spec Delta: Friction Implementation Integrity and Sensitivity Benchmark

**Status:** Implemented (uncommitted)
**Scope:** PTSNet implementation and a second diagnostic case study
**Does not supersede:** SPEC-iab-friction-contract.md, SPEC-tnet3-friction-study.md, or SPEC-friction-guidance.md

This follow-up spec uses those approved specs as the behavioral contract. It does
not replace the existing TNET3 study or re-open its documented IAB convention.

## Objective

Verify and, where a regression test confirms a defect, correct two implementation
edge cases in PTSNet's friction-model configuration and quasi-steady MOC
resistance. Then add a reproducible second hydraulic case that tests whether
steady, quasi-steady, and unsteady friction produce distinguishable responses
under a more controlled and physically interpretable transient.

The second case is a diagnostic sensitivity study, not a requirement to obtain
a predetermined or “large” difference. Literature results are case-dependent.

## Current behavior and evidence

- Constructor-selected friction_model is validated and passed through
  initialization to the worker. The worker uses separate steady,
  quasi-steady, and unsteady paths. The current TNET3 notebook therefore does
  not provide evidence that selection is being ignored.
- Focused tests in a clean archive of PTSNet commit 9c9843b passed:
  tests/test_friction.py and tests/test_friction_study.py (25 passed).
  The optional PTSNet–TSNet Plus integration test passed against the clean
  TSNet Plus checkout at commit c4a3864 (7 passed). These establish code and
  formula regression evidence, not physical validation.
- TNET3 uses Hazen–Williams initial head loss and has no measured transient
  trace. PTSNet derives an initial Darcy factor and, for the dynamic modes,
  calibrates an equivalent roughness where identifiable. This setup can make
  steady and quasi-steady results close.
- A diagnostic run reported pressure head below vapour pressure during the
  TNET3 closure. Since the current solver case is single-phase, that part of
  the trace must not be interpreted as a physically credible pressure
  prediction. Reproduce and record the pressure minimum in the new study.
- The local literature PDFs named in PROMPT.md are absent from this checkout;
  use accessible, verified sources for benchmark selection and record data-access
  limitations.
- Current tests check formula-level IAB behavior, quasi-steady resistance
  updates, and the iab_k=0 unsteady-to-quasi-steady limit. They do not fully
  cover the exact-zero-flow limit of the MOC coefficient or a valid
  post-construction change to friction_model.

## Scope

### 1. Preserve and verify the approved friction contract

Keep the existing public constructor settings and the approved equations:

- steady retains the initialized fixed resistance.
- quasi-steady updates Darcy resistance using local Reynolds number and the
  documented EPANET-style regime correlations.
- unsteady uses the quasi-steady contribution plus the approved IAB source
  and normalization.
- iab_k=0 makes unsteady equivalent to quasi-steady under otherwise
  identical settings.

Do not change the default model, IAB normalization, viscosity, roughness policy,
or public API without a separate approval.

### 2. Preserve the laminar zero-flow limit in the MOC update

PTSNet's quasi-steady MOC kernel uses a coefficient proportional to
\(R|Q|\), with

\[
R = \frac{f\,\Delta x}{2gDA^2},
\qquad Re=\frac{|Q|D}{A\nu}.
\]

For laminar flow \(f=64/Re\), the effective coefficient has the finite limit

\[
\lim_{|Q|\to0^+}R|Q|
= \frac{32\nu\,\Delta x}{gD^2A}.
\]

The current factor/resistance helpers return zero at exactly \(Re=0\), which
makes this MOC coefficient zero at exactly zero flow while it approaches the
nonzero laminar limit for arbitrarily small nonzero flow. The implementation
must preserve the physical zero-drag value at \(Q=0\) while keeping the
effective coefficient used by the MOC update continuous with its laminar
limit. It need not represent the infinite Darcy factor at zero as a stored
number; a stable coefficient-level formulation is acceptable.

### 3. Make friction-model setting lifecycle explicit

friction_model is used during initial-condition construction and later by the
worker. A valid mutation of sim.settings.friction_model after construction
can therefore leave initializer state and worker behavior inconsistent.

Treat this as a construction-time setting. The proposed minimal behavior is to
reject post-construction changes with a clear ValueError instructing callers
to construct a new simulation with the desired model. If the project instead
intends to support live switching, that requires explicit full reinitialization
and separate approval.

### 4. Add a second, controlled hydraulic case

Keep examples/tnet3_friction_transient.ipynb as the TNET3 network example.
Add a separate notebook under examples/ for a different hydraulic system,
interpreting “different model” as a different network/physical case, not a
fourth friction formulation.

Prefer a published reservoir–pipe–valve benchmark when its geometry,
operating conditions, valve schedule, and measured pressure histories are
available and reproducible. Select a non-cavitating single-phase experiment
for direct physical comparisons. If accessible measured data cannot be
obtained, use a small documented synthetic reservoir–pipe–valve system only
for numerical sensitivity; label it clearly and make no experimental
validation claim.

For the selected case:

- Run all three friction models with matched initial conditions, valve
  operation, duration, fluid properties, wave speed, observation locations,
  and effective mesh at each requested time step.
- Include observations at multiple locations along the pipe/network, such as
  the reservoir-side boundary, an interior station, and the valve-side
  response.
- Use wave_speed_method="user" when preserving the requested time step is
  required. Record effective time step, sample count, pipe segmentation,
  spacing, adjusted wave speeds, and CFL values. Interpret a time-step sweep
  as coupled time/space refinement.
- Choose event duration and resolution based on the selected case's travel
  times and source data. Keep closure endpoints aligned to each requested
  grid; do not tune the event merely to force a desired model separation.
- Compute absolute pressure head H-z and check it against vapour pressure.
  If the single-phase model crosses the vapour-pressure limit, flag the
  affected interval as outside the physical model rather than interpreting it
  as a valid attenuation prediction.
- Report quantitative diagnostics alongside plots: peak head and timing,
  per-location waveform RMS error/difference against the steady reference,
  and the minimum pressure head. Define all normalizations and units. Do not
  set a minimum required friction-model difference.
- Show model waveforms on comparable scales and include residual plots where
  useful. Explain how each figure supports comparison of models and locations.

## TSNet Plus relationship

PTSNet is the implementation target for this spec. Use TSNet Plus as an
optional code-to-code comparison at a recorded commit; agreement is not
physical ground truth. Do not edit TSNet Plus unless review finds a separate,
reproducible defect and the user approves that scope.

## Testing strategy

Add or update behavior-focused tests for:

1. The laminar effective MOC coefficient at exactly zero, at small positive
   flow, at small negative flow, and across flow reversal. Verify both the
   coefficient limit and that the physical friction contribution tends to
   zero.
2. Constructor-selected models and post-construction mutation. Verify that
   each supported mode initializes the correct data. Verify that changing a
   valid model after construction is rejected clearly (or, if the contract is
   deliberately changed, that initializer and worker state are both rebuilt).
   Invalid model names must still be rejected.
3. Quasi-steady resistance changes with local Reynolds number while preserving
   the initial steady state as required by the approved contract.
4. A positive IAB source changes the controlled transient relative to
   iab_k=0; retain the exact zero-k equivalence test and the
   factor-of-two normalization test. Do not require a large effect in an
   arbitrary network case.
5. The second case runs all three modes, returns finite histories with
   expected time vectors, records its effective grid and settings, and reports
   whether it remains above vapour pressure.

Run PTSNet's focused friction tests and study tests. Run the optional
cross-solver test with the selected TSNet Plus checkout and the distributed
friction integration test when MPI is available. Execute the new notebook from a
clean kernel. Report warnings, skipped checks, exact source commits, and
limitations honestly. Do not treat TSNet Plus agreement as independent physical
validation.

Typical commands from the PTSNet repository root:

    python -m pytest -q tests/test_friction.py tests/test_friction_study.py

    PYTHONPATH="$TSNETPLUS_SOURCE_DIR:$PYTHONPATH" \
      python -m pytest -q tests/integration/test_tsnetplus_agreement.py

    python -m pytest -q tests/integration/test_distributed_friction.py

    python -m nbconvert --to notebook --execute \
      examples/friction_models_reservoir_pipe_valve.ipynb

The cross-solver and MPI checks are optional when their dependencies are
unavailable.

## Success criteria

- The effective quasi-steady MOC coefficient has the correct continuous
  laminar limit through zero flow, with regression coverage for both flow
  directions and reversal.
- friction_model cannot silently desynchronize initialized state from worker
  behavior.
- All three constructor-selected modes and supported IAB parameters are shown
  by tests to reach their intended computational paths.
- The second case is reproducible and compares modes under matched conditions;
  its plots and quantitative metrics are interpretable without relying on a
  visually “large” difference.
- Any physical comparison uses accessible measured data and remains within the
  assumptions of the solver. Otherwise the result is labelled numerical
  sensitivity only.
- Existing steady defaults, approved IAB convention, and the TNET3 example
  remain unchanged.

## Boundaries

- **Always:** Preserve SI units; distinguish implementation verification,
  numerical refinement, physical plausibility, and experimental validation;
  record effective settings and source versions.
- **Ask first:** Change the approved IAB convention/default, alter the public
  API, add dependencies, modify TSNet Plus, or add cavitation/viscoelastic
  physics.

## Out of scope

- Replacing or rewriting the existing TNET3 notebook.
- A fourth friction formulation or convolution-based wall-shear model.
- Implementing cavitation, column separation, pipe-wall viscoelasticity, or
  fluid–structure interaction.
- Updating the already-approved capability map, task plan, or published
  tickets unless the user separately requests it.
- Pushing changes, opening a pull request, or creating a commit.

## Benchmark selection and implementation note

No suitable open, machine-readable measured pressure history was identified.
The reservoir–pipe–valve case in Abdeldayem et al. (2021, *Water*, 13(4), 495;
DOI: 10.3390/w13040495) provides pressure traces as article figures and says
extended data are available on request, so it is not used as a reproducible
measurement benchmark.

The sensitivity case is adapted from the TSNet Plus Tnet0 valve-closure example
at commit `c4a3864` (`examples/networks/Tnet0.inp` and
`examples/Tnet0_valve_closure.py`). It is explicitly synthetic and has no
measured transient trace. The PTSNet input changes the zero-loss PRV to an open
TCV with minor-loss coefficient 10 because PTSNet rejects a flowing valve with
zero initial head loss. The notebook uses a finite, grid-aligned 0.10 s closure
with PTSNet's butterfly-valve curve; it is a numerical-sensitivity adaptation,
not an exact cross-solver reproduction. No physical-validation claim is made.
