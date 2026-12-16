# PTSNet Development Workflow

This guide records the project's working agreements. It keeps PTSNet-specific
policy here and delegates detailed procedures to the installed skills and to
`AGENTS.md`. Confirm that a command, file, or gate exists before describing it
as active.

## 1. Project context and current setup

PTSNet is research software for pressure-transient simulation in water
distribution networks, built on EPANET/WNTR steady-state initialization and a
method-of-characteristics transient solver.

- The Python package is under `ptsnet/`. `PTSNETSimulation` in
  `ptsnet/simulation/sim.py` is the simulation API/orchestrator; it wires
  network initialization (`ptsnet/simulation/init.py`), workers in
  `ptsnet/parallel/`, and compiled/Python kernels in `ptsnet/simulation/`.
- Bundled EPANET native libraries are under `ptsnet/epanet/`; example networks
  are in `ptsnet/examples/` (`.inp` files) and runnable notebooks in
  `examples/`.
- Tests use pytest (`pytest.ini` sets `testpaths = tests`). Focused friction
  tests are in `tests/test_friction.py` and `tests/test_friction_study.py`;
  optional MPI and TSNet Plus checks live in `tests/integration/`.
- Active specifications live in `spec/`; completed or superseded ones are
  archived in `spec/implemented/`. User-facing friction documentation is in
  `docs/friction-models.md`.
- GitHub Issues is the issue tracker. See `docs/agents/issue-tracker.md` for
  the `gh` conventions and `docs/agents/domain.md` for how to consume domain
  documentation. There is currently no `GLOSSARY.md` or `docs/adr/`; per
  `docs/agents/domain.md`, proceed silently and create them lazily only when
  terms or decisions are actually resolved.

### Setup and verification status

The package supports Python >= 3.10 (`setup.py`). Recommended setup is the
project environment, which pins Python 3.12 and MPI-enabled dependencies:

```sh
conda env create -f environment.yml
conda activate ptsnet
python -m pip install -e ".[test]"
```

Run the suite from the repository root with `python -m pytest -q`. Focused
checks include `python -m pytest -q tests/test_friction.py`. MPI simulations
are launched with `mpiexec -n <N> python <script.py>` on Linux/macOS; running
the script directly is the serial path. The TSNet Plus agreement test is
optional: put a TSNet Plus checkout on `PYTHONPATH` to enable it; it skips
when unavailable.

CI is Travis CI (`.travis.yml`): Python 3.10–3.12, installing with
`MPICC=mpicc python -m pip install --no-binary=mpi4py -e ".[test]"` and running
`python -m pytest -q`. There is currently no GitHub Actions workflow,
lint/type-check configuration, Sphinx configuration, or repository-level
no-mistakes configuration. Do not claim those gates exist or pass; recheck
this section when setup changes. Use commands verified for this repository;
do not copy commands from unrelated skill examples.

## 2. Start and scope the work

Before changing files:

1. Check `git status` and relevant diffs. Preserve unrelated work.
2. Read `AGENTS.md`, the relevant parts of this guide, and any applicable
   spec in `spec/` (checking `spec/implemented/` before treating a document
   as active), plus `docs/friction-models.md` for friction work.
3. Confirm the request, expected behavior, and boundaries with the user when
   they are unclear.
4. Use GitHub Issues for tracked work; follow `docs/agents/issue-tracker.md`.

Use a formal spec for new capabilities, ambiguous requirements, work spanning
multiple modules, or changes with meaningful architectural trade-offs. Use
spec-driven-development to write it and planning-and-task-breakdown to turn
substantial work into ordered tasks. Small, well-bounded fixes do not need a
formal spec or plan. When a spec is completed or superseded, move it to
`spec/implemented/` rather than deleting it or leaving it among active specs.

Keep tasks small and independently verifiable. Prefer a complete vertical
slice that delivers demonstrable behavior over separate tickets for individual
technical layers. A useful issue states the user-facing outcome, acceptance
criteria, blockers, and expected verification. Split work if it will take more
than one focused session, spans independent subsystems, needs more than about
five files, or lacks clear acceptance criteria.

## 3. Implement and verify

For behavior changes, use the red-green-refactor cycle:

1. Write a focused test for observable behavior and confirm it fails for the
   expected reason.
2. Implement the smallest change that makes it pass.
3. Refactor only while preserving passing behavior.

Use the tdd or test-driven-development skill for detailed test-first
practices. For bug fixes, add a regression test. Do not weaken tests to make a
change pass. Tests should specify behavior through public interfaces. Prefer
the test pyramid: focused, fast unit tests first, fewer integration tests, and
minimal end-to-end tests. For numerical kernels, keep the Python (`_sfuncs.py`)
and compiled (`funcs.py`, worker) implementations in parity and test both
where the project maintains both.

For new behavior, add suitable tests where practical; otherwise run focused
checks that are available and report the verification gap. Never report a
test, lint, type-check, or build as passing unless it was actually run.

For scientific and numerical work:

- Preserve SI units and check dimensions and physical consistency.
- Consider stability, tolerances, edge cases, and degenerate cases (zero and
  reversed flow, first-step conditions, laminar/turbulent transitions).
- Use deterministic seeds for stochastic behavior where practical.
- Record important experiment configuration, source commits, and effective
  solver settings; distinguish observations, synthetic data, assumptions,
  calibration parameters, and derived results.
- Keep claims proportional to the evidence. Code-to-code agreement (for
  example with TSNet Plus), numerical refinement, or a simulation completing
  does not establish physical validation. Respect single-phase limits (for
  example, flag results that cross vapour pressure) rather than interpreting
  them as physical predictions.

Friction work must follow the approved contract in `spec/` and
`docs/friction-models.md`: steady friction is the default, dynamic modes are
selected at construction through `PTSNETSettings`, and the IAB normalization
and fallbacks documented there are not changed without a separate spec.

## 4. Domain, architecture, and review

Use the vocabulary of the applicable spec and documentation; when a domain
term is resolved, align the relevant glossary/specification through the
domain-modeling skill. Create an ADR under `docs/adr/` only when a decision is
hard to reverse, surprising without context, and the result of a real
trade-off. Do not create ADRs for routine implementation choices.

Use code-review-and-quality for a requested or otherwise warranted independent
review. When no-mistakes is configured and its review phase covers the change,
do not repeat the same review checklist here; a separate review skill remains
available when the user requests one or the risk warrants it. For
water-distribution and hydraulic-modelling questions, route to the
water-scientist role defined in `AGENTS.md`.

## 5. Git and change hygiene

Work on a short-lived branch for changes intended for review, using names such
as `feature/<description>`, `fix/<description>`, or `chore/<description>`.
Base work on the repository's `development` branch unless told otherwise.
Keep commits atomic and use an imperative Conventional Commit subject; add a
short body for context that is not apparent from the diff. Use
commit-message-storyteller when a commit message needs to capture the
rationale.

Before committing:

- Inspect the staged diff and confirm it contains only the intended change.
- Check for credentials, local machine-specific paths, or other sensitive
  material.
- Keep generated outputs, caches, local credentials, and machine-specific
  state out of version control (simulation workspaces, EPANET
  `.rpt`/`.bin` outputs, caches); update `.gitignore` for recurring artifacts.
- Run focused checks appropriate to the change and report anything unavailable.

For substantial work, report what changed, what was intentionally left
untouched, the checks run, assumptions, and remaining concerns.

Do not commit, push, create a PR, merge, or rewrite history unless the user
has authorized that action. Do not use destructive Git commands to discard
unrelated work.

## 6. CI and end-to-end validation

CI setup and per-change validation are separate responsibilities:

- Travis CI (`.travis.yml`) is the configured CI; keep its commands in sync
  with `setup.py` extras when they change.
- Use ci-cd-and-automation when creating or changing the CI pipeline. Base it
  on this project's actual Python package, tests, and documentation; do not
  copy unrelated template commands.
- Once no-mistakes is initialized and configured for this repository, it is
  the preferred end-to-end pre-PR gate. Follow its installed instructions for
  prerequisites, intent, gates, and recovery rather than duplicating that
  procedure here. Until then, use only checks that actually exist: the focused
  and full pytest runs above, plus the optional MPI and TSNet Plus integration
  tests when their dependencies are available. Report skipped checks honestly
  rather than treating an unavailable gate as passed.

## 7. Pull requests, documentation, and releases

When preparing a PR, describe the user impact, evidence, risks, and relevant
limitations. Use the pr skill for its format. If no-mistakes performs the PR
step, do not create a second PR or duplicate its delivery checklist.

Document actual behavior, assumptions, limitations, and reproducibility
details. Keep documentation synchronized with behavior. Public documentation
is GitHub Markdown (`README.md`, `docs/`); do not claim a Sphinx build is
configured unless its configuration exists. Use documentation and sphinx-docs
when creating or maintaining Sphinx documentation.

For a release, follow the release mechanism that is actually configured in
`setup.py`/`README.md`. Confirm the version, release notes, verification
evidence, and authorization before tagging, publishing, or deploying. Do not
assume a PyPI or deployment workflow exists.

## 8. Skill routing

Use the skill that owns the detailed procedure; this guide defines how those
procedures fit the project:

| Work | Skill |
| --- | --- |
| Test-first implementation | tdd or test-driven-development |
| Significant or ambiguous feature | spec-driven-development; planning-and-task-breakdown |
| Domain vocabulary and ADRs | domain-modeling |
| CI pipeline setup or changes | ci-cd-and-automation |
| Integrated post-commit validation and delivery, once configured | no-mistakes |
| Independent code review | code-review-and-quality |
| Hydraulic/water-distribution modelling | water-scientist (role in `AGENTS.md`) |
| PR description | pr |
| Commit-message rationale | commit-message-storyteller |
| Sphinx documentation, if/when introduced | sphinx-docs |
