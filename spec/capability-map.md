# Capability Map: Friction Model Evaluation

**Status:** Approved scope and module specifications.

| Module id | Responsibility | Depends on |
| --- | --- | --- |
| `iab-friction-contract` | Define and test the IAB coefficient conventions and optional parameterizations in PTSNet and TSNet Plus, while preserving the steady default and TSNet Plus legacy mode. | — |
| `tnet3-friction-study` | Produce a reproducible TNET3 valve-closure study comparing the three friction models, effective time/space settings, parameterizations, waveforms, and runtime. | `iab-friction-contract` |
| `friction-guidance` | Document model equations, coefficient conventions and evidence, practical model selection, time-step/spatial-grid controls, and the runnable tutorial. | `iab-friction-contract`, `tnet3-friction-study` |

## Build order

1. `iab-friction-contract`: settle the numerical interfaces and formula-level tests first.
2. `tnet3-friction-study`: use the approved implementation and parameter interfaces.
3. `friction-guidance`: document verified behavior and actual study outputs.

The study and documentation are software-evaluation evidence. The TNET3 case has
no measured transient trace in this repository and must not be presented as
experimental validation.
