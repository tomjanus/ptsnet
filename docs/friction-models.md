# Friction models

PTSNet retains its existing fixed steady Darcy–Weisbach friction by default.
The optional quasi-steady mode updates the Darcy friction factor from each
computational point's local Reynolds number. The corrected unsteady mode
retains that Darcy contribution and adds the Vítkovský-modified
Brunone instantaneous-acceleration (IAB) term. This page documents the
equations, units, implementation assumptions, and limitations; solver
comparisons are code-to-code checks, not experimental validation.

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

The following measurements were taken on the current compiled/vectorized
friction kernels using the case and Python/package versions above. Three
measured runs were taken per mode:

| Model | Warm-up runtime | Measured runtimes (3 runs) | Median |
| --- | ---: | --- | ---: |
| `steady` | 0.3460 s | 0.0482 s, 0.0473 s, 0.0486 s | 0.0482 s |
| `quasi-steady` | 0.7298 s | 0.0495 s, 0.0487 s, 0.0526 s | 0.0495 s |
| `unsteady` | 0.7645 s | 0.0616 s, 0.0559 s, 0.0563 s | 0.0563 s |

Reproduce the current measurements with:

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
This hybrid calibration and local Reynolds update follows the documented
quasi-steady friction approach in Bentley HAMMER (reference 4).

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

## Corrected unsteady friction

The `"unsteady"` selector uses the Vítkovský sign-corrected, instantaneous
acceleration form of the Brunone model (Brunone et al., 2000; Bergant et al.,
2001; Vítkovský et al., 2006; references 7, 9, and 10). Its total source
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
difference at its endpoints. No stencil crosses a pipe boundary. PTSNet's
uniform pipe mesh supplies the spatial spacing.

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

## Optional TSNet Plus comparison

PTSNet includes an optional integration regression that runs the same
reservoir–pipe–valve closure in PTSNet and TSNet Plus for `steady`,
`quasi-steady`, and `unsteady` friction. It compares head and flow histories at
an interior pipeline station and at the reservoir, valve-side junctions, and
outlet. The shared INP uses SI-converted Darcy roughness of 0.0001 m, a
1000 m/s wave speed, a 0.01 s time step, the common
`1.004e-6 m²/s` kinematic-viscosity default, and a linear six-sample valve
closure. The latest available run against public TSNet Plus master
(`610ddf977e23bbf6a480dbfb04ac2934ede5bbe5`) passes the steady and
quasi-steady cases but fails unsteady: the phase-aligned interior head differs
by 3.509 m (112.215 m in PTSNet and 108.706 m in TSNet Plus), exceeding the
test's configured tolerance. The corrected TSNet Plus implementation needed
to establish the intended unsteady comparison is not available in that
checkout, so agreement across all three modes has not been established. Any
agreement is code-to-code regression evidence only, not experimental
validation.

The test allows a one-time-step phase alignment because PTSNet refreshes valve
coefficients before applying a scheduled setting, while TSNet Plus applies its
valve operation rule at the current update index. Value tolerances are stated
in the test in metres and cubic metres per second. TSNet Plus remains a
test-only dependency and is not added to PTSNet's runtime requirements. If its
source checkout is unavailable, pytest reports this test as skipped.

From the PTSNet repository root, run the comparison with the TSNet Plus source
checkout available on `PYTHONPATH`:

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

PTSNet's comparisons and regression tests provide software implementation
evidence only; they do not independently validate the model against
experimental measurements.
