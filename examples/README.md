# PTSNet friction-case examples

## Adapted TSNet Plus Tnet0 case

The input file `tsnetplus_tnet0.inp` is adapted from
`examples/networks/Tnet0.inp` in TSNet Plus commit `c4a3864`. Its source
example is `examples/Tnet0_valve_closure.py`, which demonstrates steady,
quasi-steady, and unsteady friction for a valve-closure transient. The
adaptation changes the terminal valve from a zero-loss PRV to an open TCV with
a minor-loss coefficient \(K=10\): PTSNet rejects a flowing valve with zero
initial head loss.

The PTSNet notebook `tsnetplus_tnet0_friction_transient.ipynb` runs the same
two-pipe series network with PTSNet's three friction modes, a finite 0.1 s
valve-closure ramp, several output positions, and matched spatial/time grids.
This is an adaptation for numerical sensitivity, not a byte-for-byte
cross-solver reproduction: PTSNet's butterfly-valve curve and valve boundary
implementation are used for the operation.

The PTSNet notebook `tsnetplus_tnet0_friction_parameters.ipynb` runs the
same valve closure separately under each friction model (steady,
quasi-steady, unsteady) while varying that model's dynamic-component
`FrictionConfig` / `IABConfig` parameters one at a time (supplied through
the config objects). Steady friction is EPANET's fixed initial factor and
takes no friction parameters — the notebook shows the single steady
baseline and demonstrates that supplying dynamic parameters for steady
mode is rejected. For the dynamic modes it summarises which parameters
change the wave and by how much, including the per-pipe calibration
anchoring diagnostics (`sim.friction`). It supersedes the former
`friction_sensitivity_tnet0.py` script.

That notebook uses `tsnetplus_tnet0_long_highloss.inp`, a variant of the
adapted case above with the same topology, demand, valve, wave speed and
roughness, but with the pipes lengthened (1,200 → 2,400 m and 2,400 → 4,800 m)
and narrowed (600 → 200 mm and 1,200 → 250 mm). The initial velocities rise
from 0.18/0.04 m/s to 1.59/1.02 m/s (typical distribution-main range) and the
initial steady friction loss from ≈0.06 m to ≈40 m, so friction-parameter
effects and transient damping are observable; the longer reaches stretch
wave travel times to 2 s and 4 s per pipe (24 s simulations). The original
`tsnetplus_tnet0.inp` remains the case used by
`tsnetplus_tnet0_friction_transient.ipynb` and the regression tests.

**This is a synthetic numerical case, not an experimental benchmark.** The
network has no measured transient data and must not be used to claim physical
validation. The literature reservoir–pipe–valve case in Abdeldayem et al.
(2021, *Water*, 13(4), 495; DOI:
[10.3390/w13040495](https://doi.org/10.3390/w13040495)) publishes measured
histories as article figures and says extended data are available on request;
it does not provide machine-readable raw traces in the article. The TSNet Plus
case is used here as the reproducible fallback.

## Third-party license

The adapted network file is distributed under the MIT license from TSNet Plus.
Copyright and permission notice:

- Copyright (c) 2019, Lu Xing
- Copyright (c) 2024-2026, Tomasz Janus, Hector Duque

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
