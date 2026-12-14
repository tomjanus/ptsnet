# Spec: IAB Friction Contract and Parameterization — V1

**Status:** Approved<br>
**Capability:** `iab-friction-contract`<br>
**Scope:** PTSNet and TSNet Plus

## Problem Statement

PTSNet and TSNet Plus implement steady, quasi-steady, and instantaneous
acceleration-based (IAB) friction, but the active IAB coefficient normalization
and spatial-sign convention are not consistent across the cited literature.
Both packages currently use the same active IAB formula, so agreement between
them cannot resolve the scientific convention. The active implementation also
does not provide an explicit, reproducible constant-\(k\) override.

## Solution

Keep the current friction-factor-based IAB normalization as the default,
expose the competing coefficient normalization as an explicit sensitivity
choice, and add an optional constant-\(k\) override. Document the source
discrepancies and keep the TSNet Plus legacy selector available.

## User Stories

1. As a PTSNet user, I want the existing steady model to remain the default, so
   that existing simulations do not change unless I opt into another model.
2. As a transient-model user, I want the IAB equation, units, sign convention,
   and coefficient normalization to be explicit, so that I can interpret and
   reproduce the selected friction model.
3. As a researcher, I want to select the published \(k/(2g)\) friction-factor
   form or the \(k/g\) momentum-source normalization, so that I can quantify
   the effect of this literature convention without silently changing the
   default.
4. As a researcher, I want the default local coefficient to follow the
   Reynolds-dependent Vardy shear-decay relationship, so that no empirical
   \(k\) needs to be guessed for an uncalibrated case.
5. As a researcher, I want to supply a constant \(k\) for a run, so that a
   literature value or value calibrated to a matching experiment can be tested
   reproducibly.
6. As a researcher, I want to test the reported laminar \(C^*\) values
   \(0.00476\) and \(0.000476\), so that the tenfold discrepancy in Jensen et
   al. (2018) is made visible rather than silently resolved.
7. As a TSNet Plus user, I want the historical `unsteady_legacy` selector to
   retain its old results and warning, so that older analyses remain
   reproducible.
8. As a developer, I want formula-level tests across maintained kernels, so
   that code-to-code agreement is not mistaken for independent physical
   validation.

## Implementation Decisions

- Preserve the current active IAB model as the default normalization:

  \[
  J_{\mathrm{IAB}} =
  \frac{k}{2g}
  \left(
  \frac{\partial V}{\partial t}
  -a\,\operatorname{sign}(V)
  \left|\frac{\partial V}{\partial x}\right|
  \right),
  \qquad
  k=\frac{\sqrt{C^*}}{2}.
  \]

  \(J_{\mathrm{IAB}}\) is a dimensionless head-loss gradient, \(V\) is signed
  mean velocity, \(a\) is wave speed, and \(g\) is gravitational acceleration.
  The selected spatial operator is the Vítkovský sign-corrected
  \(\operatorname{sign}(V)|V_x|\) form.

- Provide an explicit `iab_normalization` option:
  - `friction-factor` (default): \(J_{\mathrm{IAB}}=k/(2g)(\cdots)\), matching
    the representation as an increment to the Darcy friction factor.
  - `momentum-source`: \(J_{\mathrm{IAB}}=k/g(\cdots)\), the alternative
    coefficient scale implied by the momentum-source equation printed by
    Jensen et al. (2018).

  The alternative changes the prefactor only; it does not claim to reproduce
  every spatial-stencil and sign detail in Jensen et al.'s printed equation or
  appendix implementation. Documentation must state this limitation.

- Add a run-level `iab_k` override. `None` uses the Reynolds-dependent value
  \(k=\sqrt{C^*(Re)}/2\); a finite non-negative scalar uses the same \(k\) at
  every pipe point and time step. `iab_k=0` removes the IAB source, so
  `unsteady` must reduce to `quasi-steady` under otherwise identical settings.
- Add `iab_laminar_c_star`, defaulting to `0.00476`; accept an explicit
  `0.000476` for sensitivity. It affects the laminar \(C^*\) branch only.
  When `iab_k` is supplied, the constant-\(k\) override takes precedence.
- Keep the turbulent relationship
  \[
  C^* = \frac{7.41}{Re^{\log_{10}(14.3/Re^{0.05})}}
  \]
  and the existing local acceleration stencil unless formula tests identify a
  separate correctness defect.
- PTSNet accepts the parameters through its existing settings mapping;
  TSNet Plus accepts backward-compatible optional keyword arguments while
  retaining its `friction` selector. Existing calls remain valid.
- `steady` and `quasi-steady` behavior and defaults remain unchanged.
  TSNet Plus's `unsteady_legacy` remains a compatibility path and does not
  inherit the new options.
- \(k\) values are convention-dependent. The optional constant value is not a
  universal material property or a calibration result unless fitted to
  measurements. Documentation will give source-specific examples and explain
  that values from different pipe materials, transient types, and coefficient
  normalizations are not directly interchangeable.

Example interface shape:

```python
settings = {
    "friction_model": "unsteady",
    "iab_k": 0.015,
    "iab_normalization": "friction-factor",
}
```

The value above is illustrative, not a recommended universal coefficient.

## Testing Decisions

- Test both normalization equations independently, including units, sign,
  zero/reversed flow, coefficient branches, and expected factor-of-two ratio.
- Test `iab_k=0` equivalence between unsteady and quasi-steady friction.
- Test the default and alternate laminar \(C^*\) values and turbulent
  Reynolds-dependent values.
- Verify that steady and quasi-steady outputs remain unchanged.
- Verify PTSNet Python/compiled implementations and all maintained TSNet Plus
  Python, Numba, and original/reference kernels.
- Preserve and test TSNet Plus `unsteady_legacy` results and warning.
- Retain matched PTSNet/TSNet Plus transient comparisons as code-to-code
  regression checks only; use explicit tolerances and do not call these
  physical validation.
- Prior art includes PTSNet's `tests/test_friction.py`,
  `tests/integration/test_tsnetplus_agreement.py`, and TSNet Plus's
  `tests/test_friction.py` and `tests/test_WMOC.py`.

## Out of Scope

- Convolution-based Zielke or Vardy–Brown implementations.
- Temperature-dependent water properties or a general viscosity API.
- Cavitation, column separation, pipe-wall viscoelasticity, and
  fluid–structure interaction.
- Claiming that one coefficient normalization is physically superior without
  independent experimental evidence.

## Further Notes

### Success Criteria

- Both packages expose the same documented IAB coefficient semantics.
- The default active PTSNet and TSNet Plus behavior remains
  `friction-factor`; the alternative normalization is explicit and tested.
- A fixed \(k\) can be selected and reproduced, while the unconfigured default
  remains Reynolds-dependent.
- The zero-\(k\) limit matches quasi-steady behavior within declared floating
  point tolerances.
- Existing steady/quasi behavior and TSNet Plus legacy behavior pass regression
  tests.

### Evidence to cite

- Jensen, Larsen, Lassen, Mandø, & Andreasen (2018), “Implementation and
  Validation of a Free Open Source 1D Water Hammer Code,” *Fluids*, 3(3), 64.
  https://doi.org/10.3390/fluids3030064. Its printed momentum-source equation,
  appendix characteristic increments, and laminar \(C^*\) value must be
  distinguished.
- Abdeldayem, Ferràs, van der Zwan, & Kennedy (2021), “Analysis of Unsteady
  Friction Models Used in Engineering Software for Water Hammer Analysis:
  Implementation Case in WANDA,” *Water*, 13(4), 495.
  https://doi.org/10.3390/w13040495. Its friction-factor formulation is the
  source for the default normalization and sign-corrected operator.
- Bergant, Simpson, & Vítkovský (2001), “Developments in Unsteady Pipe Flow
  Friction Modelling,” *Journal of Hydraulic Research*, 39(3), 249–257.
  https://doi.org/10.1080/00221680109499828.
- Vítkovský, Bergant, Simpson, & Lambert (2006), “Systematic Evaluation of
  One-Dimensional Unsteady Friction Models in Simple Pipelines,” *Journal of
  Hydraulic Engineering*, 132(7), 696–708.
  https://doi.org/10.1061/(ASCE)0733-9429(2006)132:7(696).

## Commands

```sh
python -m pytest -q tests/test_friction.py
python -m pytest -q tests/integration/test_tsnetplus_agreement.py
```

From the TSNet Plus repository:

```sh
python -m pytest -q tests/test_friction.py tests/test_WMOC.py
```

## Boundaries

- **Always:** Preserve SI units; record the chosen normalization and \(k\)
  parameterization; test limiting and reversed-flow cases; separate
  implementation agreement from physical validation.
- **Ask first:** Change the steady default, add runtime dependencies, or
  introduce convolution-based friction.
- **Never:** Describe TSNet Plus agreement as ground truth or imply that a
  literature \(k\) value is universally calibrated.
