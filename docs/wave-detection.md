# Wave detection, sensor placement, and friction-model choice

This page connects transient-wave detection — placing pressure sensors so that
an event (burst, leak onset, valve or pump operation) is detected quickly and
reliably — to the friction models documented in
[friction-models.md](friction-models.md). Its central argument is:

> A sensor-placement study is only as good as its prediction of how much of
> the first wavefront survives the trip from the event to the nearest sensor.
> Friction acts on that first wavefront continuously during propagation, so
> the friction model must be chosen for the *longest* source-to-sensor path
> in the layout being tested — not for the short path behind the
> "first peak is fine with steady friction" result in the literature. For
> final placement decisions use the unsteady (Vítkovský IAB) model, bracket
> the answer with the steady model, and add a safety margin for the physics
> PTSNet does not yet represent (convolution friction, viscoelasticity).

All PTSNet examples below are synthetic numerical studies. They are
sensitivity evidence, not experimental validation (see Limitations).

## 1. How a wave changes between source and sensor

### 1.1 The wave leaves the source with a Joukowsky amplitude

For a sudden velocity change $\Delta V$ at the source, the initial pressure
wave has head amplitude given by the Joukowsky relation

$$
\Delta H_0 = \frac{a}{g}\,|\Delta V|,
$$

where $a$ is the wave speed and $g$ is gravitational acceleration. This is
the amplitude *at the source*. A sensor never sees $\Delta H_0$ directly: it
sees whatever survives propagation to its location.

### 1.2 Friction is integrated along the path, reach by reach

In the method of characteristics, the friction term appears in the
compatibility equation for **every** computational reach $\Delta x$ the wave
front crosses (Bergant et al., 2008, Eqs. 5–6). Summed along a propagation
path of length $L$, the first wavefront therefore accumulates the full
head loss $\int_0^L J\,dx$ *before* any reflection returns to the sensor.
Friction is not a "later peaks only" effect; later peaks are merely where
the accumulated error first becomes large, because each additional cycle
adds another pass along the pipe.

Linearising the Darcy–Weisbach gradient
$J_D = fV|V|/(2gD)$ about a non-zero mean flow $\bar V$ gives a spatial
attenuation coefficient for a wave packet travelling a distance $L$:

$$
\alpha_s \approx \frac{f\,|\bar V|}{2aD}, \qquad
\frac{A(L)}{A(0)} \approx e^{-\alpha_s L},
$$

with $A$ the wave amplitude, $f$ the Darcy factor, and $D$ the pipe
diameter. Two consequences follow immediately:

- Attenuation grows **exponentially with distance** and is stronger in
  small-diameter, high-friction, low-wave-speed pipes. Illustrative numbers:
  $f=0.02$, $|\bar V|=1\ \mathrm{m/s}$, $D=0.3\ \mathrm{m}$, $a=1000\ \mathrm{m/s}$
  give $\alpha_s L \approx 0.13$ over $L=4\ \mathrm{km}$ — about 12 %
  first-peak decay from (quasi-)steady friction alone.
- If $\bar V\approx 0$ the quadratic $V|V|$ law gives amplitude-dependent
  (algebraic, not exponential) decay instead; the exponential form above is
  the small-perturbation limit about a flowing initial state.

Note that the wavefront *onset* time is set by $a$ and is barely affected by
friction. What friction changes en route is the **peak amplitude**, the
**rise shape** (time for the front to climb from threshold to peak), and a
small **phase/timing lag** of the peak.

### 1.3 Unsteady friction disperses the front; quasi-steady friction cannot

Real wall shear lags behind the passing wave (the near-wall velocity profile
has to reorganise; vorticity must diffuse). Convolution models (Zielke;
Vardy–Brown weighting functions) express this as a frequency-dependent
friction: the attenuation coefficient $\alpha(\omega)$ **increases with
frequency**, and the wave speed becomes frequency-dependent too. Over a long
path the sharp, high-frequency features of the front are therefore
preferentially damped and delayed: the front broadens, the peak rounds and
drops, and a tail develops behind it. This dispersion — not just amplitude
decay — is what steady and quasi-steady friction structurally cannot
represent, because both evaluate wall shear from the instantaneous local
flow only.

PTSNet's `unsteady` mode approximates the effect with the sign-corrected
Brunone instantaneous-acceleration (IAB) term (see friction-models.md). For a
right-going front, $\partial V/\partial t \approx -a\,\partial V/\partial x$,
so the IAB bracket is $O(a\,\partial V/\partial x)$ *at the front itself* —
it acts segment by segment on the first arrival, not on reflections. It is
an approximation to the convolution behaviour, not the convolution model
itself (see Limitations).

### 1.4 Networks reshape waves beyond friction
docs/wave-detection.md
In a looped network the signal at a distant sensor is a composite: the wave
splits at every junction (reflection/transmission coefficients set by the
connecting pipes' admittances $A/a$), reaches the sensor along several paths
of different lengths, and superposes with waves reflected en route. Path
length — shortest pipe-path travel time, *not* Euclidean distance — is what
matters, together with the effective (grid-adjusted) wave speeds. Closed-form
decay laws like §1.2 are therefore planning scalings for a single pipe;
layout studies in real networks must be simulated with the friction model
switched per scenario, under matched effective grids (friction-models.md,
"Choosing a time step and effective grid").

### 1.5 Evidence: first peak vs front shape, near and far

Abdeldayem et al. (2021) found on a 15.49 m copper rig (wave reaches the
sensor in ≈ 12 ms) that friction's effect is minor at the first peak and
visible from about the third peak onward. That statement is often quoted as
"steady friction is enough to measure the first peak" — but it conditions on
a near-source sensor. Repeating the check in TNET3 at $\Delta t=0.005$ s
(`wave_speed_method="user"`, target $a=1000$ m/s, `VALVE-179` closing
0.10–0.20 s; the documented study settings in friction-models.md) over
0.56–4.26 km pipe paths gives:

| Node (pipe path) | First peak, steady | First peak, unsteady | Difference | Onset (2 %) delay, unsteady − steady | 10–90 % rise-time ratio, unsteady/steady |
| --- | ---: | ---: | ---: | ---: | ---: |
| JUNCTION-23 (0.56 km) | −94.16 m | −94.39 m | −0.3 % | +1 ms | 1.17 |
| 408-A (0.74 km) | +451.79 m | +453.23 m | +0.3 % | +2 ms | 1.18 |
| JUNCTION-20 (1.93 km) | −54.22 m | −54.00 m | +0.4 % | +6 ms | ≈ 1.0 (composite wave) |
| JUNCTION-13 (4.26 km) | −65.80 m | −67.40 m | −2.4 % | +3 ms | ≈ 1.0 (composite wave) |

Read this table carefully:

- **Peak amplitude** of the first arrival is still fairly robust even
  4 km away (≲ 2–3 % model spread here) — consistent with Abdeldayem et al.
- **Front shape is not robust**: at the near nodes the unsteady front is
  ~17–18 % broader while the peak is unchanged to 0.3 %. Detectors trigger
  on threshold/slope crossings, not on the peak, so this shape error enters
  detection-time predictions long before peak-amplitude errors do.
- Pointwise trace differences during the first-arrival window at the far
  node reach ~3 m (~5 % of the arriving signal) and grow to 12–17 m once
  later passes superpose. In a single long pipe (no en-route junctions) the
  peak-amplitude spread with distance would be cleaner and larger,
  following §1.2–1.3.
- The sign of the far-node peak difference is network-specific (the IAB
  source is signed, not sign-definite dissipation, and waves superpose).
  Do not read "unsteady always lowers the first peak" into one network.

## 2. Detection time, detectability, and the cost of sparse placement

For a candidate layout, define for each possible event location $e$ and
sensor $s$:

$$
\tau(e \to s) = \sum_{i \in \text{path}(e \to s)} \frac{L_i}{a_i}
\qquad\text{(travel time along pipes, } L_i, a_i \text{ per pipe),}
$$

$$
t_{\mathrm{det}}(e) = \min_s \Big[\tau(e \to s) + t_{\mathrm{thr}}(e \to s)\Big]
+ \Delta t_{\mathrm{sample}},
$$

where $t_{\mathrm{thr}}$ is the time for the arriving front at $s$ to cross
the detection threshold (a function of the attenuated, dispersed amplitude
$A(L)$ and rise shape — i.e. of the friction model, §1) and
$\Delta t_{\mathrm{sample}}$ is the sensor sampling/processing delay,
typically up to one sampling interval. An event is **detectable** in the
layout if

$$
A_{\mathrm{arr}}(e \to s^{*}) \;\ge\; A_{\min}
\quad\text{at the nearest sensor } s^{*},
$$

with $A_{\min}$ set by sensor noise/resolution plus normal operational
fluctuations (pump switches, demand variation), ideally with a safety
factor above it. The design quantities are then the **worst-case**
detection time $\max_e t_{\mathrm{det}}(e)$ and the **worst-case margin**
$\min_e A_{\mathrm{arr}}(e)$ — both attained, typically, when the event sits
at the location hydraulically furthest from every sensor.

The trade-off is structural:

- **Sparser layout** (fewer sensors): lower capital cost (devices,
  installation) and lower operating cost (telemetry, power, maintenance) —
  but larger worst-case $\tau$, hence later detection, and smaller
  $A_{\mathrm{arr}}$ through the $\exp(-\alpha L)$ and dispersion losses of
  §1, hence lower detectability exactly for the hardest events.
- **Denser layout**: worst-case path and attenuation shrink; detection
  approaches the floor set by threshold crossing plus sampling interval.
  Returns diminish once $\alpha_s L_{\mathrm{worst}} \ll 1$ *and* the front
  has little distance over which to disperse — extra sensors then buy
  mainly localisation redundancy, not detectability.
- **Wave-speed caveat:** $\tau$ uses effective wave speeds. In plastic or
  aerated pipes $a$ can be far below the elastic value, lengthening
  $\tau$; layout optimisation on an assumed $a$ should be sensitivity-tested.

## 3. Which friction model for a placement study?

The placement question is scored at the worst case — maximum path length,
detection-threshold crossing on the rising front — which is precisely where
the friction models diverge (§1.5). A model that agrees near the source
(the Abdeldayem first-peak regime) can still mislead at the layout's worst
point. By model:

- **`steady`** ($f=f_0$ fixed): captures the mean-flow attenuation
  $\alpha_s$ at the initial factor and the correct onset timing from $a$,
  at least cost. But it misses (i) extra unsteady attenuation/dispersion
  of sharp fronts over long paths, and (ii) factor changes when the wave
  drives local flow far from its initial state. In Abdeldayem et al.'s
  experiments it overestimates later peaks — for detection it predicts
  arriving fronts that are too sharp and too large, i.e. **optimistic**
  threshold crossings, biased toward layouts that are too sparse. Defensible
  only as a screening model when $\alpha_s L_{\mathrm{worst}} \ll 1$ and
  fronts are broad (slow manoeuvres), so dispersion has little to act on.
- **`quasi-steady`** ($f$ from local $Re$): follows the wave through
  acceleration/deceleration/reversal and regime changes along the path, so
  its path-integrated attenuation tracks the transient better than `steady`
  where local flow departs strongly from the initial state. It still has no
  wall-shear memory and cannot broaden a front. Abdeldayem et al. (via
  Jensen et al.) found the standalone steady→quasi-steady accuracy gain
  small; the TNET3 first peaks above differ from `steady` by ≲ 1.4 % even
  4 km out. Treat it as an intermediate sensitivity case, not a design basis.
- **`unsteady`** (quasi-steady + Vítkovský IAB): adds the
  acceleration-dependent wall shear along the path, including on the first
  front; it broadens fronts (§1.5), delays threshold crossings, and was
  Abdeldayem et al.'s selected engineering model — near-best accuracy at
  linear $O(N)$ cost, no user calibration input, and the only unsteady model
  in the commercial codes they surveyed. It is PTSNet's best available
  predictor of attenuation/dispersion over distance and is the recommended
  basis for final placement scoring and detection-accuracy estimates. Its
  IAB term is nonetheless an instantaneous approximation to convolution
  friction (normalization conventions matter; see friction-models.md), and
  as §1.5 shows its far-field effect in a network is not a monotone
  "extra damping" — use it together with bracketing, not alone.

## 4. Practical rule

> **Design the layout with `unsteady`; bracket with `steady`; margin for
> what is missing.**
>
> 1. Compute, for every candidate event location, the nearest-sensor
>    first-arrival amplitude and threshold-crossing time under `unsteady`.
>    Require $A_{\mathrm{arr}} \ge K\,A_{\min}$ at the worst location, with
>    safety factor $K$ chosen from the sensor noise floor and the cost of a
>    missed event (start from $K\approx1.5$–$2$; raise it for plastic pipes,
>    §5, and wherever events are safety-critical).
> 2. Quick screen: if $\alpha_s L_{\mathrm{worst}} \lesssim 0.05$–$0.1$
>    **and** manoeuvre/front timescales are slow compared with travel
>    times, `steady` screening is acceptable; otherwise the layout decision
>    must be made with `unsteady`.
> 3. Re-score the layout under `steady`. If any event flips between
>    detected/not-detected, or crosses the detection-time budget, between
>    the two models, the layout is friction-model-sensitive: densify near
>    that worst-case region (or accept it explicitly) rather than trusting
>    the optimistic model.
> 4. Report worst-case detection time as travel time **plus** threshold
>    crossing on the simulated (dispersed) front **plus** sampling delay —
>    not travel time alone.

## 5. Limitations that act directly on detectability

These are the gaps documented in friction-models.md ("Remaining modelling
gaps identified by Abdeldayem et al. (2021)"); each biases a placement study
in the same, non-conservative direction:

- **Viscoelastic pipe walls (PVC/HDPE/PE).** Abdeldayem et al. conclude
  that pipe-wall rheology is crucial for plastic networks: viscoelastic
  creep is a major damping/dispersion mechanism, dominant in later
  oscillations. PTSNet's wave speed is elastic-only. In plastic districts
  every friction mode here will overpredict far-field amplitude and
  underpredict front broadening — sparse-layout conclusions drawn from
  elastic models are unsafe without a large margin or a viscoelastic model.
- **No convolution friction mode.** Zielke/Vardy–Brown convolution was the
  most accurate model in Abdeldayem et al. but $O(N^2)$ with full history;
  PTSNet offers only the IAB approximation. Expect residual shape error on
  long paths and long traces (exactly the sensor-placement regime).
- **No experimental validation of attenuation over distance.** The
  copper-rig data behind the literature comparison exist only as article
  figures (extended data on request); PTSNet comparisons are code-to-code
  and synthetic-network evidence. Calibrate $A_{\min}$ and $K$ against
  field background noise and any known-event records before trusting
  absolute detectability numbers.
- **Unrepresented phenomena.** Cavitation/column separation, entrained or
  released air, fluid–structure interaction, and temperature-dependent
  viscosity can dominate a real signal's shape and timing; none is in the
  validated scope of these models.
- **Sensors are not in the simulator.** Sampling rate, noise, drift,
  threshold logic, telemetry latency, and false alarms from routine
  operations must be layered onto $t_{\mathrm{det}}$ externally (§2).

## 6. Worked check (reproducibility sketch)

The §1.5 table was produced with a single TNET3 valve closure
(`VALVE-179`, setting 1→0 over 0.10–0.20 s, duration 10 s,
`default_wave_speed=1000`, `wave_speed_method="user"`,
`time_step=0.005`, results not saved), run under `steady`, `quasi-steady`,
and `unsteady`, reading `sim["node"].head` at the four nodes and extracting,
within a window around the nominal arrival $\tau=\text{path}/a$: the first
extremum, the 2 % onset crossing, and the 10–90 % rise width. Re-run at a
finer time step before using any such numbers quantitatively: the
friction-models study shows coupled time/space refinement still moves
waveforms materially in TNET3, and numerical dispersion can masquerade as
friction dispersion. Match effective wave speeds and grids across the
models being compared.

## References

1. Abdeldayem, O. M., Ferràs, D., van der Zwan, S., and Kennedy, M. (2021).
   "Analysis of Unsteady Friction Models Used in Engineering Software for
   Water Hammer Analysis: Implementation Case in WANDA." *Water*, 13(4), 495.
   [doi:10.3390/w13040495](https://doi.org/10.3390/w13040495).
2. Bergant, A., Tijsseling, A. S., Vítkovský, J. P., Covas, D., Simpson,
   A. R., and Lambert, M. F. (2008). "Parameters affecting water-hammer
   wave attenuation, shape and timing—Part 1: Mathematical tools."
   *Journal of Hydraulic Research*, 46(3), 373–381.
   [doi:10.3826/jhr.2008.2848](https://doi.org/10.3826/jhr.2008.2848).
3. Brunone, B., Karney, B. W., Mecarelli, M., and Ferrante, M. (2000).
   "Velocity Profiles and Unsteady Pipe Friction in Transient Flow."
   *Journal of Water Resources Planning and Management*, 126(4), 236–244.
   [doi:10.1061/(ASCE)0733-9496(2000)126:4(236)](https://doi.org/10.1061/(ASCE)0733-9496(2000)126:4(236)).
4. Riaño-Briceño, G., Sela, L., and Hodges, B. R. (2022). "Distributed and
   vectorized method of characteristics for fast transient simulations in
   water distribution systems." *Computer-Aided Civil and Infrastructure
   Engineering*, 37, 163–184.
   [doi:10.1111/mice.12709](https://doi.org/10.1111/mice.12709).
5. Rossman, L. A., Woo, H., Tryby, M., Shang, F., Janke, R., and Haxton, T.
   (2020). *EPANET 2.2 User Manual*. EPA/600/R-20/133.
   [Manual PDF](https://19january2021snapshot.epa.gov/sites/static/files/2020-05/documents/epanet_userss_manual_2.2.0.pdf).
6. PTSNet friction documentation: [friction-models.md](friction-models.md)
   (model equations, IAB normalization, effective-grid guidance, and the
   modelling gaps summarised in §5).
