# Spec: Friction Model and Resolution Guidance — V1

**Status:** Approved<br>
**Capability:** `friction-guidance`<br>
**Depends on:** `iab-friction-contract`, `tnet3-friction-study`

## Problem Statement

Users need one clear explanation of PTSNet's three friction models, the
normalization/sign variants and constant-\(k\) override, practical selection
guidance, and the coupling between time step, pipe discretization, CFL, and
wave-speed adjustment. Current documentation does not make the requested
time-step versus effective time-step distinction prominent enough, and it
does not yet describe the study results.

## Solution

Update the PTSNet friction guide as the primary tutorial and update TSNet Plus
reference documentation for the active equation, normalization choice,
parameter semantics, and legacy behavior. Link the runnable study from the
guide and explain evidence, assumptions, and limitations without claiming
unavailable physical validation.

## User Stories

1. As a PTSNet user, I want to choose among steady, quasi-steady, and unsteady
   friction, so that the model complexity matches my analysis.
2. As a user, I want the equations and units shown for the selected
   normalization, so that I can interpret the friction source correctly.
3. As a user calibrating unsteady friction, I want literature-supported
   coefficient examples and warnings about their case dependence, so that I
   do not transfer a fitted constant without justification.
4. As a user setting time resolution, I want to know when PTSNet adjusts my
   requested time step, how `wave_speed_method` aligns the characteristic
   grid, and how to inspect the effective mesh and wave speeds.
5. As a reader, I want a runnable TNET3 tutorial and notebook, so that I can
   reproduce the three-model comparison and inspect its limitations.
6. As a researcher, I want a clear distinction between code agreement,
   numerical convergence, physical plausibility, and experimental validation,
   so that evidence is not overstated.

## Implementation Decisions

- Update the existing PTSNet friction guide with:
  - steady Darcy–Weisbach, EPANET-style quasi-steady, and IAB equations;
  - units, regimes, initialization/calibration assumptions, zero/reversal
    behavior, and known limitations;
  - both IAB normalization conventions, their source discrepancy, and the
    default selected for PTSNet;
  - the optional constant-\(k\) and laminar \(C^*\) parameters, literature
    examples, uncertainty, and override guidance;
  - a tutorial that shows how to configure `time_step` and
    `wave_speed_method`, inspect effective settings, and run the study.
- Explain that PTSNet's default `optimal` method can alter the effective
  time step and wave speeds to align characteristics; `user` preserves the
  requested time step while segment counts and adjusted speeds are computed
  from the network. The MOC CFL condition is necessary for the explicit
  scheme but does not establish accuracy or physical fidelity.
- Update the PTSNet README link only if needed; it already links to the friction
  guide.
- Update TSNet Plus transient/reference documentation with the active
  parameterization, normalization option, constant-\(k\) semantics, and
  `unsteady_legacy` behavior.
- Cite primary papers and authoritative manuals near the claims they support.
  Distinguish published formulations from implementation choices and from
  study observations.
- Include literature examples for constant \(k\) only with their original
  experimental context. Do not label one universal value or range as
  recommended. For example, values tested in rapid-filling systems with
  entrapped air must not be presented as validated TNET3 settings.
- Document that the TNET3 results are numerical results and that PTSNet/TSNet
  Plus comparison is implementation verification, not physical validation.

## Testing Decisions

- Check equations, notation, units, API names, and defaults against the approved
  friction-contract spec and source code.
- Verify internal links, references/DOIs, runnable commands, and the
  notebook/script relationship.
- Build TSNet Plus Sphinx documentation if its configured build command is
  available; report unavailable checks honestly.
- Prior art is the PTSNet Markdown friction guide, README tutorial, and
  TSNet Plus `transient.rst` / `reference.rst`.

## Out of Scope

- Claiming universal accuracy or physical validity from a synthetic network.
- Adding a Sphinx documentation system to PTSNet.
- Publishing generated results as validated experimental data.
- Recommending a constant \(k\) without case-specific calibration evidence.

## Further Notes

### Success Criteria

- Users can find the tutorial from the README and run the study.
- Time-step and spatial-resolution guidance describes the actual PTSNet
  settings behavior and CFL/wave-speed adjustment.
- Both coefficient normalizations, the Jensen \(C^*\) discrepancy, and
  constant-\(k\) guidance are described consistently across the two packages.
- Every scientific claim is supported by a verified source or explicitly
  labelled as an implementation choice or study observation.

### Evidence

Use the PTSNet and DV-MOC papers for the MOC grid, CFL, and wave-speed
adjustment context; EPANET 2.2 documentation for the friction-factor regimes;
Jensen et al. (2018), Abdeldayem et al. (2021), Bergant et al. (2001), and
Vítkovský et al. (2006) for IAB variants and limitations; and Bentley HAMMER
documentation only as vendor guidance, not independent experimental proof.

## Boundaries

- **Always:** Label model assumptions, source discrepancies, study settings,
  and evidence type.
- **Ask first:** Add dependencies or claim physical validation.
- **Never:** Treat TSNet Plus or an unrefined PTSNet run as physical ground
  truth.
