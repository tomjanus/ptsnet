# Spec: Extensible Friction Configuration API — V1 (Stage 1 investigation + Stage 2 plan)

**Status:** Implemented (hybrid config object, Colebrook in V1, uniform-float
roughness override, snapshot-only diagnostics). Tickets 0–6 complete;
review findings addressed (friction settings freeze after construction /
initialisation, quasi-steady ν and roughness propagation tests).
**Capability:** `friction-config-api` (delta on the implemented `iab-friction-contract`)
**Scope:** PTSNet only. No source files were modified to produce this document.

## 1. Stage 1 findings

### 1.1 Current architecture and public API

- There is no public friction module: `ptsnet/__init__.py` and
  `ptsnet/simulation/__init__.py` are empty. Users import
  `PTSNETSimulation` from `ptsnet.simulation.sim` and select friction via the
  `settings` dict (`sim.py:283,356`). Friction kernels live in
  `ptsnet/simulation/friction.py` (Numba `@njit(cache=True)`).
- `PTSNETSettings` (`sim.py:31-190`) is a hand-rolled validated settings
  object. Friction keys already present: `friction_model='steady'`
  (`sim.py:67`), `iab_normalization='friction-factor'`, `iab_k=None`,
  `iab_laminar_c_star=0.00476` (`sim.py:68-70`), validated in
  `__setattr__` (`sim.py:108-155`); `friction_model` is immutable once a
  simulation exists (`sim.py:116-124`). Settings serialise via
  `to_dict()` into a pickle (`sim.py:184-190,830`) and restore key-by-key
  in `load()` (`sim.py:925-931`).
- Approved contract (`WORKFLOW_GUIDELINES.md` §3, `SPEC-iab-friction-contract`,
  `docs/friction-models.md`): steady is the default; dynamic modes are
  selected through `PTSNETSettings`; the `k/(2g)` default and the
  momentum-source alternative are fixed conventions. This spec is the
  separate spec that §3 requires before changing that contract.

### 1.2 Parameter propagation map

Flow: `settings` → `Initializer(friction_model)` (`sim.py:380-387`) →
EPANET initialisation + roughness calibration (`init.py:464-475`) →
`Worker(**friction kwargs)` (`sim.py:613-628`) → per-step kernels
(`worker.py:435-486`) → interior kernels (`funcs.py`, production;
`_sfuncs.py` is the test-only mirror). MPI ranks each reconstruct the
simulation in-process; friction parameters are not pickled/broadcast —
only per-step flow/head neighbour values move (`worker.py:423-433`).

| Parameter | Defined / default | Configurable via settings? | Consumed by | Propagated fully? | Hard-coded residue |
|---|---|---|---|---|---|
| `friction_model` | `sim.py:67`, `'steady'` | ✓ | `init.py:309`, `worker.py:48-52,490-526` | ✓ | — |
| `iab_normalization` | `sim.py:68` | ✓ | `worker.py:49,479`; kernel `friction.py:992` | ✓ | — |
| `iab_k` | `sim.py:69`, `None`=Re-dependent | ✓ | `worker.py:50,480`; `friction.py:984-985` | ✓ | takes precedence over C\* |
| `iab_laminar_c_star` | `sim.py:70`, `0.00476` | ✓ | `worker.py:51,481`; `friction.py:620-622` | ✓ | duplicated default in `friction.py:626,1019`, `worker.py:51` |
| `kinematic_viscosity` ν | `friction.py:10`, `1.004e-6` | ✗ | `init.py:468`, quasi kernels `friction.py:414,511`, IAB kernel `:987` | ✗ never leaves the kernel | single module constant |
| Relative roughness ε/D | calibrated `init.py:470-475`; stored `constants.py:64-67` | ✗ | quasi kernels via per-point array (`worker.py:364,453,460`) | n/a (derived state) | silent calibration; fallback ε (input) or smooth 0 |
| Absolute roughness ε | INP (Darcy–Weisbach only, `init.py:414-416`) | ✗ (INP) | fallback in `calibrate_relative_roughness` (`friction.py:315-324`) | partial — dropped for Hazen–Williams/Chezy nets | `roughness>0 else None` (`init.py:474`) |
| Friction-factor method | EPANET structure baked in (`friction.py:15-83,139-243`) | ✗ | scalar kernel + duplicated vectorised copy | ✗ | Swamee–Jain turbulent; Dunlop transition; no Colebrook solver |
| Re thresholds 2000/4000 | `friction.py:62-68,213-223,415,512,620` | ✗ | Darcy, calibration, quasi-steady, Vardy C\* | ✗ | part of named correlations (EPANET/Dunlop; Vardy–Brown) |
| Vardy–Brown constants 7.41/14.3/0.05 | `friction.py:622,686-688` | ✗ | scalar + duplicated vectorised C\* | ✗ | named correlation — correctly internal |
| Spatial derivative | `friction.py:695-762` | ✗ (internal bool) | IAB kernel; worker always passes coordinates (`worker.py:482`) | function-level only | central interior / one-sided ends, never crosses pipe boundary |
| Temporal derivative | `friction.py:977-982` | ✗ | IAB kernel | ✗ | backward difference, hard-coded |
| First-step acceleration | `worker.py:478` `first_step=(t==1)` | ✗ | IAB kernel `friction.py:977-978` | ✗ | zeroed; buffer `Q1` uninitialised at t=1 |
| Spatial grid | `init.py:198-235` | ✗ | mesh + MOC | ✗ | uniform per pipe, `dx=L/segments`, Cr≈1 enforced |

### 1.3 Pre-existing defect (must precede all API work) — Ticket 0

`python -m pytest -q tests/test_friction.py` on clean HEAD: **2 failed,
31 passed** (`test_darcy_factor_matches_epanet_reference_across_regimes`,
`test_transitional_calibration_matches_epanet_oracle_and_fallbacks`).
Commit `95c5bae` rewrote the Dunlop term as
`fb = fa*(2 - (aa*ab)/(y2*y3))`. EPANET source (`hydcoeffs.c`,
`frictionFactor`) is `fb = (2.0 + AC/(y2*y3))*fa` with
`AC = AA*AB = -5.142…e-3`; the EPANET 2.2 *manual* prints the opposite
sign. The current code follows the manual and breaks against the EPANET
oracle; the pre-`95c5bae` form reproduces the oracle values exactly
(verified numerically). `docs/friction-models.md:162` already prints the
source-correct form. Fix: restore `2 + aa*ab/(y2*y3)` in both copies
(`friction.py:78,234`) and document the manual-vs-source discrepancy.
Consequence: results in 2000<Re<4000 move back to EPANET-source values;
this is a bug fix toward the documented oracle, not a default change —
and it must be called out in the changelog/docs because HEAD results in
that band are wrong.

### 1.4 Scientific review findings (independent, static)

- Laminar `64/Re` (Re≤2000) and Swamee–Jain turbulent branches are as
  documented; there is **no implicit Colebrook solve**. Transition is
  Dunlop cubic on 2000<Re<4000 (not a linear blend, not 2300-based).
- "Calibration" is an automatic equivalent-ε/D inversion to reproduce
  the EPANET-derived initial factor — not a physical roughness estimate.
  It silently overrides input ε when inversion succeeds, falls back to
  input ε/D or smooth pipe otherwise, is bounded to ε/D∈[0,1]
  (numerical bound, 64 bisection iterations), and cannot identify
  roughness from laminar initial flow. The initial factor is preserved
  for the first MOC update (`worker.py:443-461`).
- IAB: `k=√C*/2` unless constant `iab_k`; default prefactor `k/(2g)`,
  `momentum-source` doubles it and claims no more than that. The C\*
  piecewise definition has a small jump at Re=2000 (0.00476 vs ≈0.003989
  from the turbulent branch; ≈8.5% in k) — document, do not smooth.
- Jensen et al. (2018) laminar discrepancy (0.000476 main text vs
  0.00476 appendix) is documented in-repo; the original paper was not
  independently re-verified in this review — retain PTSNet's wording
  ("implementation parameter; PTSNet defaults to 0.00476") and do not
  attribute the laminar value to Vardy & Brown (1995).
- Sign convention: internal pipe orientation may be reversed at init
  (`init.py:388-399`), so `J_IAB` is a signed source in internal
  coordinates — state this wherever diagnostics are exposed.
  `J_IAB` is not sign-definite; "source term" is more precise than
  "head-loss gradient" in diagnostics.

### 1.5 Discretisation / non-uniform grid reality

Mesh generation is uniform **within** each pipe (scalar `dx` per pipe;
`init.py:233`); all `wave_speed_method`s enforce Cr≈1; MOC feet are
index neighbours; output interpolation is in index space
(`interior.py:109-130,191-196`); IAB source integration assumes
`a·dt` travel (`worker.py:486`). Only the IAB spatial-derivative kernel
is coordinate-aware (`friction.py:737-745`), and production coordinates
are exactly `0, dx, 2dx, …` (`worker.py:362-363`), so it reduces to the
central difference. **Verdict:** a non-uniform-grid *simulation* option
cannot be exposed from the friction kernel alone; it is a solver-wide
feature (characteristic interpolation) requiring its own spec. Do not
ship an inert `spatial_grid` parameter.

### 1.6 Backwards-compatibility inventory

Defaults to preserve bit-for-bit (after Ticket 0): `steady` model;
EPANET Darcy structure; ν=1.004e-6; calibrated ε/D policy and fallbacks;
`k/(2g)` default; C\*lam=0.00476; backward temporal / central-or-one-sided
spatial IAB stencil; first-step zero acceleration. Existing users:
`tests/test_friction.py`, `tests/test_friction_tnet0_case.py`
(3 models + `iab_k` sensitivity on `examples/tsnetplus_tnet0.inp`),
`tests/test_friction_study.py`, `publication/friction_model_study.py`,
notebooks in `examples/` and `publication/`, MPI/TSNet-Plus integration
tests. All use flat settings keys — they must keep working unchanged.

## 2. Proposed API architecture (recommendation)

**Hybrid, settings-canonical.** `PTSNETSettings` remains the single
validated, serialisable source of truth (it already drives persistence,
`load()`, script generation, and MPI-by-reconstruction). A typed config
object is accepted as an alternative *input syntax* and flattened into
settings at construction:

```python
from ptsnet.simulation.sim import PTSNETSimulation
from ptsnet.simulation.friction import FrictionConfig, IABConfig

sim = PTSNETSimulation(
    workspace_name="tnet0",
    inpfile="examples/tsnetplus_tnet0.inp",
    settings={"time_step": 0.005, "duration": 10.0, "default_wave_speed": 1200.0},
    friction=FrictionConfig(
        model="unsteady",
        kinematic_viscosity=1.004e-6,
        iab=IABConfig(coefficient_method="vardy_brown",
                      normalization="friction-factor"),
    ),
)
```

Rationale: a config-object-only API would fork validation/serialisation
into a second system, break `to_dict`/pickle/`load()` round-trips, the
generated-script template (`constants.py:14-17`), and every existing
notebook/test; a settings-only API is simpler but flat keys already
accumulate (`time_step`, `wave_speed_method`, …). Nested dataclasses
(`FrictionConfig{model, kinematic_viscosity, friction_factor_method,
relative_roughness, roughness_source, iab}` / `IABConfig{...}`) give the
grouping and autocomplete the task asks for, while flattening keeps one
canonical store. No `ptsnet/friction.py` shim in V1: the existing import
convention is `ptsnet.simulation.*` (`ptsnet/__init__.py` is empty;
adding top-level re-exports is a separate, repo-wide decision).

**Precedence (validated, no silent merge):**
1. Explicit `friction=` object fields that are set (non-`None`);
2. Legacy flat `settings` keys (`friction_model`, `iab_*`, new
   `kinematic_viscosity`, …);
3. Defaults (current behaviour).
If both layers set the same parameter to *different* values →
`ValueError`. Legacy keys remain fully supported in V1 with no
deprecation warning (they are the canonical storage; the object is
sugar). `friction_model` immutability after construction is retained.

**Serialisation:** new flat keys join `simplified_settings` and
`to_dict()` automatically; `load()` restores them through the generic
validated path (`sim.py:925-931`). The dataclasses get
`to_dict()`/`from_dict()` for reproducibility records (JSON-able).

### 2.1 Parameter-by-parameter exposure decisions

| Parameter | Decision | Rationale |
|---|---|---|
| `friction_model` | keep (existing) | canonical selector |
| `kinematic_viscosity` (m²/s, >0, default 1.004e-6) | **expose** (settings + config) | real physics (temperature); thread to `init.py:468`, both quasi-steady kernels, IAB kernel. Caveat documented: EPANET steady init uses the INP `Viscosity` option for its own solve; PTSNet ν governs transient Re/calibration |
| `relative_roughness` | **expose as override**: `float` (uniform ε/D, ≥0) or `None` | per-pipe values cannot be one float; None = current calibration |
| `roughness_source` | **expose**: `"calibrated"` (default, current) \| `"input"` (ε/D from INP absolute ε, no inversion) \| `"smooth"` (0) | makes today's silent policy explicit; calibration becomes inspectable (already in `ss['pipe'].relative_roughness` when enabled) |
| `friction_factor_method` | **expose**: `"epanet"` (default, current: laminar + Dunlop + Swamee–Jain) \| `"colebrook"` (laminar + Dunlop + iterative Colebrook–White ≥4000) | named formulations; isolates turbulent branch where methods differ. Colebrook calibration: generic bisection inverse (analytic inverse exists only for Swamee–Jain) |
| `transition_model`, `transition_reynolds` | **do not expose (V1)** | 2000/4000 are definitions of the named EPANET/Dunlop and Vardy–Brown correlations, not free parameters; a selectable transition is new numerics → separate spec |
| `iab_laminar_c_star` | keep (existing) | default 0.00476 retained; Jensen discrepancy already documented |
| `iab_k` | keep (existing) | constant-k override; `None` = Re-dependent |
| `iab_coefficient_method` | **expose**: `"vardy_brown"` (default) \| `"constant"` (requires `iab_k`) | names the correlation instead of exposing 7.41/14.3/0.05; `"constant"` formalises existing precedence. `"custom"` callable deferred: Numba kernels + MPI reconstruction cannot accept arbitrary callables reproducibly |
| `iab_normalization` | keep (existing) | `k/(2g)` vs `k/g`, documented non-interchangeable |
| `iab_turbulent_correlation`, `iab_transition_reynolds` | **do not expose** | inseparable from the named Vardy–Brown method; add a method name if a second correlation is ever implemented |
| `iab_sign_convention` | **do not expose** | one implemented operator (Vitkovský sign-corrected); an option with one value is an inert parameter. Document internal-coordinate convention instead |
| `spatial/temporal/boundary_gradient_method`, `first_step_acceleration`, `spatial_grid` | **do not expose (V1)** | see §1.5: production stencil behaviour is structural (Cr=1 mesh, ping-pong buffers, boundary solvers). Exposing names without solver-wide support would mislead. Revisit only with a discretisation spec |

### 2.2 Diagnostics (results interface)

V1 (snapshot, no new storage/MPI traffic):
`sim.friction` → read-only snapshot dataclass: resolved model, ν,
method, normalization, coefficient method, `iab_k`, `iab_laminar_c_star`,
and per-pipe copies of `relative_roughness` (ε/D), input ε where
available, and initial `ffactor` — sourced from `ss` (populated only in
dynamic modes today; snapshot states N/A cleanly in steady mode).
Per-point time series (`Re`, `f`, `C*`, `k`, `J_IAB`) are deferred to a
follow-up ticket: they need a storage/gather design (rank-local kernels
today expose nothing) and must not slow the default path.

## 3. Stage 2 tickets (implementation sequence, Stage 3)

Conventions: red-green-refactor per `WORKFLOW_GUIDELINES.md` §3; keep
`_sfuncs.py`/`funcs.py` parity; verify with
`python -m pytest -q tests/test_friction.py tests/test_friction_tnet0_case.py`
after each ticket, full suite at checkpoints. Branch
`feature/friction-config-api` off `development`.

### Ticket 0 — Dunlop sign fix (prerequisite, independent)
- **Files:** `ptsnet/simulation/friction.py` (scalar `:78`, vector `:234`, docstring note), `docs/friction-models.md` (discrepancy note).
- **Acceptance:** the 2 failing tests pass; rest of `test_friction.py` green; no other numeric change.
- **Tests:** existing oracle tests (already red — confirmed).

### Ticket 1 — Config dataclasses + flattening/precedence
- **Files:** `ptsnet/simulation/friction.py` (or new `ptsnet/simulation/friction_config.py` to keep kernels clean — implementer's choice, ≤5 files), `ptsnet/simulation/sim.py` (`PTSNETSimulation.__init__(..., friction=None)`, flatten + conflict errors), `PTSNETSettings` validation for new keys.
- **Acceptance:** valid/invalid/conflicting constructions tested; `to_dict`/`from_dict` round-trip; legacy-only construction bit-identical settings; both-layers-different → `ValueError`; unknown `friction=` + legacy key combos defined.
- **Tests:** new `tests/test_friction_config.py` (config unit tests); existing suite unchanged.

### Ticket 2 — Thread `kinematic_viscosity`
- **Files:** `friction.py` (ν argument on `quasi_steady_resistance`, `quasi_steady_damping_coefficient`, `_iab_friction_gradient_kernel`/`iab_friction_gradient`; keep module import compat), `ptsnet/simulation/init.py:468`, `ptsnet/parallel/worker.py` (kwargs, remove duplicated defaults `:48-51` in favour of required-with-defaults-synced), `sim.py` (`_distribute_work`), `ptsnet/utils/analytics.py:160` (pass friction keys through `simplified_settings`).
- **Acceptance:** default ν reproduces current Tnet0 histories (regression tol); ν=2e-6 changes quasi-steady and unsteady Tnet0 results, steady unchanged; invalid ν rejected at settings.
- **Tests:** kernel-level ν tests + Tnet0 integration sensitivity (proof parameter reaches kernel).

### Ticket 3 — `friction_factor_method="colebrook"`
- **Files:** `friction.py` (iterative Colebrook in scalar + vector kernels; generic bisection calibration inverse for Re≥4000 under colebrook), `init.py`, `worker.py`, `sim.py` plumbing; docs.
- **Acceptance:** default `"epanet"` bit-identical to pre-ticket (post-Ticket-0) oracle values; colebrook matches an independent `scipy.optimize.brentq` Colebrook solve in tests (test-only dependency) to tight tol; calibration round-trips f0 under both methods; laminar/transition branches unchanged.
- **Tests:** formula tests per method; Tnet0 quasi-steady epanet-vs-colebrook differ, both finite.

### Ticket 4 — Roughness source/override + diagnostics snapshot
- **Files:** `init.py:464-475` (branch calibrated/input/smooth/uniform-override), `friction.py` (pure helper), `sim.py` (`sim.friction` snapshot property), `constants.py` (no new columns needed), docs.
- **Acceptance:** default reproduces current ε/D exactly; `"input"`/`"smooth"`/uniform float propagate to kernels (Tnet0 quasi-steady changes accordingly, steady unchanged); snapshot exposes per-pipe ε/D + f0 and resolves N/A in steady mode; docstring/docs state calibrated ε/D is loss-equivalent, not a material property.
- **Tests:** calibration-branch unit tests incl. laminar/zero-flow fallbacks; integration propagation test.

### Ticket 5 — IAB `coefficient_method` validation layer
- **Files:** `sim.py` (settings validation + precedence vs `iab_k`), `friction.py` config dataclasses, `worker.py` (pass-through only; kernels unchanged).
- **Acceptance:** `"constant"` without `iab_k` → error; `"vardy_brown"` with legacy `iab_k` → documented precedence (legacy value wins, no silent drop — error if both layers conflict); existing Tnet0 zero-k/positive-k tests still pass.
- **Tests:** config + integration (reuse `test_friction_tnet0_case` patterns).

### Ticket 6 — Docs + sensitivity example
- **Files:** `docs/friction-models.md` (API reference: every exposed parameter, units, defaults, precedence, ν-vs-INP-viscosity caveat, C\* jump, internal-coordinate sign note, non-uniform-grid limitation as-is), `README.md` link check, new `examples/friction_sensitivity_tnet0.py` (Tnet0: ν ×, ε/D ×, k × one-at-a-time, head histories + peak table; literature/empirical/numerical/sensitivity labelling per task §7).
- **Acceptance:** example runs end-to-end in CI-xfail-free smoke mode (`--smoke` short duration); docs match code defaults exactly.
- **Tests:** smoke run in `tests/test_friction_tnet0_case.py` style.

### Checkpoint A (after Tickets 0–2)
Full `python -m pytest -q` green except pre-existing optional skips
(MPI/TSNet Plus when unavailable); Tnet0 default histories unchanged
vs post-Ticket-0 baseline (recorded in Ticket 0 PR).

### Checkpoint B (after Tickets 3–5)
Solution-level evidence: each new parameter shown to change a real
Tnet0 transient (or proven inert-by-design in steady mode); serial/MPI
runner (`tests/integration/run_friction_case.py`) extended with ν/method
flags and compared if MPI available (else reported skipped).

### Checkpoint C (after Ticket 6)
Docs/example verified against code; `no-mistakes` pipeline per
`AGENTS.md` if configured by then (currently not — report honestly).

## 4. Risks and open questions

| Risk | Mitigation |
|---|---|
| Ticket 0 changes transition-band results vs HEAD | Explicit changelog/docs note; oracle tests are the arbiter |
| Config-object/settings divergence | Flatten into settings only; one canonical store; conflict = error |
| Colebrook iteration cost/robustness in njit kernels | Haaland-style explicit initial guess + fixed Newton steps; benchmark vs Swamee–Jain branch (docs perf baseline exists) |
| Exposing ν while EPANET init uses INP viscosity | Document; snapshot reports both (INP value via `wn.options` if accessible, else "not read") |
| Scope creep to non-uniform grids / custom correlations | Explicitly deferred (§5); no inert parameters |

**Open questions for approval:**
1. API shape: hybrid config-object + settings-canonical (recommended) vs settings-only flat keys?
2. Colebrook in V1 (Ticket 3) or defer to V2 and ship ν/roughness/IAB-method first?
3. Uniform-float `relative_roughness` override acceptable, or is per-pipe mapping required now?
4. Diagnostics: snapshot-only in V1 (recommended) or per-point time series now?

## 5. Out of scope (deferred)

Non-uniform spatial mesh generation and Cr≠1 characteristic
interpolation (solver-wide spec); per-point friction time-series
diagnostics; custom/callable C\* correlations; selectable transition
models/Reynolds thresholds; alternative spatial/temporal stencils;
temperature-dependent viscosity; TSNet Plus parity (separate repo/spec).

## 6. Success criteria (Stage 4)

`test_friction.py` fully green including Ticket-0 oracle; new config
tests pass; each exposed parameter demonstrably reaches its kernel in
an integration test (or is proven inert by design); default
configurations reproduce pre-change (post-Ticket-0) Tnet0 histories
within tolerance; docs + sensitivity example delivered; full suite
result reported with skips named. Code-to-code agreement is never
presented as experimental validation.
