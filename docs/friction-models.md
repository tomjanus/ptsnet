# Friction models

PTSNet retains its existing fixed steady Darcy–Weisbach friction by default.
The optional quasi-steady mode updates the Darcy friction factor from each
computational point's local Reynolds number while preserving the signed
\(V|V|\) resistance term. This page documents the implementation and its
assumptions; solver comparisons are code-to-code checks, not experimental
validation.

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
`--friction-model steady` or `--friction-model quasi-steady` for later
like-for-like measurements.

The post-change measurements below use the same case and Python environment:

| Model | Warm-up runtime | Measured runtimes (3 runs) | Median |
| --- | ---: | --- | ---: |
| `steady` | 0.3070 s | 0.0409 s, 0.0397 s, 0.0418 s | 0.0409 s |
| `quasi-steady` | 0.3384 s | 0.0466 s, 0.0453 s, 0.0454 s | 0.0454 s |

These are local measurements only. The quasi-steady median was about 11% above
the post-change steady median in this small case; this is not a general
performance estimate. The higher quasi-steady warm-up includes compilation of
the additional local friction kernels.

## Selecting a model

Pass `friction_model` through the existing `settings` mapping:

```python
sim = PTSNETSimulation(
    workspace_name="valve-closure",
    inpfile="network.inp",
    settings={"friction_model": "quasi-steady"},
)
```

The accepted values are `"steady"` and `"quasi-steady"`. Omitting the option
selects `"steady"`. Other values raise `ValueError` during settings
construction. The steady mode continues to use the fixed initial Darcy factor.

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
of laminar and turbulent factors. For \(e=\epsilon/D\), its interpolation is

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
division by zero.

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

PTSNet first obtains the initial factor from its existing steady hydraulic
initialization. For nonzero initial flow above the laminar range, the code
calibrates a dimensionless equivalent roughness to reproduce that factor with
the selected EPANET factor equation when a solution exists. If it cannot be
identified, the input Darcy–Weisbach roughness is retained when the INP uses
Darcy–Weisbach and supplies roughness; otherwise smooth pipe
(\(\epsilon/D=0\)) is assumed for subsequent changes in Reynolds regime.
WNTR converts an INP's Darcy–Weisbach roughness to metres from EPANET's
flow-unit convention; PTSNet forms relative roughness from that SI value.
Calibration searches the EPANET correlations over \(0\le\epsilon/D\le1\);
this is an implementation bound, not a physical limit on roughness.

Roughness cannot be inferred from a laminar initial factor. In that case the
same input-roughness / smooth-pipe fallback applies. For an initially
zero-flow pipe, input Darcy roughness is used when available. Without it,
PTSNet retains its existing fixed-factor fallback \(f=0.035\) for the initial
steady condition and uses the smooth-pipe assumption when flow subsequently
changes. The original initial factor is retained for the first MOC update;
later updates use the pointwise local Reynolds number.

This is quasi-steady friction: it follows the instantaneous local flow and
does not model transient wall shear, convolution history, or
acceleration-dependent unsteady friction. The fixed viscosity is not
temperature-dependent. Agreement with another implementation is a software
comparison, not experimental validation.

## Performance comparison

After recording the pre-change baseline above, compare against the updated
model with the same case and environment:

```sh
python benchmarks/benchmark_friction.py --friction-model steady --repeats 3
python benchmarks/benchmark_friction.py --friction-model quasi-steady --repeats 3
```

The short TNET3 run is intended for reproducible local comparison. Report
measurements with their environment and do not infer a general speedup or
slowdown from this single small case.

## References / evidence

1. Rossman, L. A., Woo, H., Tryby, M., Shang, F., Janke, R., and Haxton, T.
   (2020). *EPANET 2.2 User Manual*, §§3.3 and 13.1. EPA/600/R-20/133.
   [Manual PDF](https://19january2021snapshot.epa.gov/sites/static/files/2020-05/documents/epanet_userss_manual_2.2.0.pdf).
2. U.S. Environmental Protection Agency. *EPANET 2.2 Analysis Algorithms*,
   Darcy–Weisbach friction factor and Dunlop transitional interpolation.
   [Algorithm documentation](https://usepa.github.io/EPANET2.2/12_analysis_algorithms.html);
   [EPANET 2.2 implementation](https://github.com/USEPA/EPANET2.2/blob/master/SRC_engines/src/solver/hydcoeffs.c).
3. Bentley Systems. *HAMMER CONNECT Edition Help*, “Quasi-Steady Friction”
   and “Selecting the Transient Friction Method”.
   [Quasi-steady friction](https://docs.bentley.com/LiveContent/web/Bentley%20HAMMER%20SS6-v1/en/GUID-47F20F66-BB49-4D69-95F4-EE4BFE33FFB1.html);
   [model selection](https://docs.bentley.com/LiveContent/web/Bentley%20HAMMER%20SS6-v1/en/GUID-ED359106-8917-491F-A42C-38CB1AD0C117.html).
4. Riaño-Briceño, G., Sela, L., and Hodges, B. R. (2022). “PTSNet: A Parallel
   Transient Simulator for Water Transport Networks based on vectorization and
   distributed computing.” *Environmental Modelling & Software*, 158, 105554.
   [doi:10.1016/j.envsoft.2022.105554](https://doi.org/10.1016/j.envsoft.2022.105554).
