# Spec: Reproducible TNET3 Friction Study — V1

**Status:** Approved; refinement grid updated after initial results<br>
**Capability:** `tnet3-friction-study`<br>
**Depends on:** `iab-friction-contract`

## Problem Statement

PTSNet has a short TNET3 benchmark and friction-model documentation, but it does
not provide a reproducible, multi-node comparison of the three friction
models, effective time-step and mesh settings, parameter sensitivity, and
runtime. The existing benchmark metadata also reports the requested time step
and nominal step count even when the default `optimal` method changes the
effective values.

TNET3 is an EPANET network with a `VALVE-179` control valve and a
Hazen–Williams initial head-loss model. The repository has no measured
transient trace for this network. The study is therefore a numerical case
study, not experimental validation.

## Solution

Add a deterministic TNET3 valve-closure study with a runnable Python script
and a Jupyter notebook. Compare `steady`, `quasi-steady`, and `unsteady` under
matched operating, wave-speed, mesh, and observation conditions. Treat mesh
and time-step refinements as coupled PTSNet settings and record their effective
values.

## User Stories

1. As a researcher, I want to run the same TNET3 valve closure with all three
   friction models, so that model effects can be compared under matched
   conditions.
2. As a researcher, I want head histories at multiple locations with different
   distances from the valve, so that arrival time, peak head, and attenuation
   are visible beyond one node.
3. As a researcher, I want to compare several requested time steps, so that I
   can assess numerical sensitivity and convergence.
4. As a PTSNet user, I want the effective time step, segment counts, spacing,
   Courant numbers, and adjusted wave speeds recorded, so that I can interpret
   what the solver actually ran.
5. As a researcher, I want default and literature-supported IAB
   parameterizations to be compared, so that the coefficient sensitivity is
   explicit and reproducible.
6. As a software developer, I want runtime measured after warm-up with
   repeated matched runs, so that compilation and host conditions are not
   mistaken for steady-state runtime.
7. As a reader, I want figures and a notebook that rerun the same functions as
   the script, so that results are inspectable without duplicating solver
   logic.

## Implementation Decisions

- Use the checked-in TNET3 network and a deterministic `VALVE-179` closure. The
  closure schedule, duration, initial setting, valve curve, wave speed,
  requested time steps, friction parameters, and observation locations must be
  explicit in the experiment configuration.
- Run all three models with identical initial conditions, valve forcing,
  observation locations, duration, PTSNet wave-speed method, and effective
  mesh settings for each comparison.
- For the time/space refinement matrix, use PTSNet's existing
  `wave_speed_method="user"` so the requested time step remains fixed. Vary a
  documented set of requested time steps (0.01, 0.005, 0.0025, and
  0.00125 s). The first full run showed non-negligible waveform differences
  between 0.005 and 0.0025 s, so 0.0025 s is not to be presented as a
  converged reference. Record the resulting segment counts and adjusted
  speeds for every pipe. Do not claim that \(\Delta t\) and \(\Delta x\) are
  independent controls.
- Explain and report the `optimal` method separately where useful: it may
  change the requested time step while optimizing characteristic alignment.
  Always report `simulation.time_step`, `settings.time_steps`, effective
  duration, mesh, and wave-speed adjustment—not just constructor inputs.
- Observe at least three nodes: locations bracketing the operated valve and
  locations at different network distances. Plot head (m) versus actual
  simulation time. Select locations from the network and record their labels.
- Compare waveform changes against the finest tested grid as a **numerical
  refinement reference**, not as a physical truth. Report peak-head
  differences, arrival-time changes, and a waveform error metric with explicit
  units/tolerances.
- Parameter sensitivity is one factor at a time and includes:
  - the default Reynolds-dependent IAB coefficient;
  - the alternate laminar \(C^*=0.000476\) value against the default
    \(0.00476\);
  - the `momentum-source` normalization as a factor-of-two sensitivity;
  - \(k=0\) and at least one source-supported constant-\(k\) example, explicitly
    labelled as case-specific rather than a TNET3 calibration.
- Runtime runs use the same model duration, mesh, serial process count,
  result-saving setting, and software version for all models. Warm up each
  compiled path; use repeated timings and report median and spread, total
  runtime and per-step runtime, hardware, Python and package versions.
- The notebook calls reusable functions from the script; it does not duplicate
  numerical setup. Generated figures and tables are written to a
  user-configurable output directory and are not committed as experiment
  results.
- Use `publication/` for the runnable script and notebook, consistent with the
  repository's existing research notebooks.

## Testing Decisions

- Add a short deterministic integration test for the case configuration and
  metadata, including the actual time step and spatial discretization.
- Assert finite outputs and correct time-vector lengths for all friction
  models; test model equivalence limits in the friction-contract module.
- Do not add a long runtime benchmark to the normal test suite. Keep performance
  runs reproducible and manually runnable.
- Verify the Python script from the repository root and execute the notebook
  in a clean kernel as a delivery check.
- Existing TSNet Plus comparisons remain software regressions; the TNET3
  study does not use TSNet Plus as ground truth.

## Out of Scope

- Experimental calibration or validation on TNET3.
- Digitizing figures as a substitute for unavailable raw transient data.
- Adding a new independent segment-count control to PTSNet.
- Comparing MPI scaling or claiming general performance improvements.
- Including generated simulation outputs in the repository.

## Further Notes

### Success Criteria

- The script and notebook run from the documented environment and reproduce
  their figures/tables.
- All three friction models use matched conditions at each tested resolution.
- The results report requested and effective numerical settings and runtime
  conditions.
- Model and parameter sensitivities are presented without conflating numerical
  convergence, code agreement, and physical validation.
- Runtime figures use measured repeated runs and make no unmeasured speedup
  claims.

### Reproducibility

Record a case identifier, TNET3 input path/version, closure schedule, friction
parameters, requested and effective time step, duration/step count, mesh,
adjusted wave speeds, observation labels, runtime repetition count, hardware,
and package versions in machine-readable output.

## Commands

```sh
python publication/friction_model_study.py --help
python publication/friction_model_study.py
```

## Boundaries

- **Always:** Distinguish inputs from simulated outputs and derived metrics;
  record the effective solver configuration; keep the run deterministic.
- **Ask first:** Add dependencies or a new spatial-grid API.
- **Never:** Claim physical validation from TNET3 or code-to-code agreement.
