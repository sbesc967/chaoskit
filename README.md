# chaoskit

`chaoskit` is a small Python toolkit for nonlinear dynamics and chaotic time-series analysis. It follows Liz Bradley's *Nonlinear Dynamics* course (SFI / Complexity Explorer), algorithms B1 to B21 and B25 of the course synthesis. Its one-call `analyze()` takes a single scalar series and answers: *is this low-dimensional chaos, and how much should I believe that?*

Version 0.3 adds **"chance or chaos"** tools from David Feldman's SFI course *Dynamical Systems and Chaos*: given any measured series, is it periodic, deterministic chaos, noise, or a mixture, how sure is that, and how far ahead can it be predicted? See [Chance or chaos](#chance-or-chaos-v03).

Version 0.2 adds **equation-level tools** drawn from the SFI course *A Visual Approach to Nonlinear Dynamics*: you type a model as strings (or pass a Python callable) and get its fixed points and their types, bifurcations and tipping points, delay-equation solutions and stability, heteroclinic-switching diagnostics, and stroboscopic bifurcation diagrams. See [Dynamics tools](#dynamics-tools-v02).

```
pip install -r requirements.txt          # numpy, scipy, matplotlib, sympy (+ pytest for the tests)
python -m pytest -q                       # 167 tests, ~2.5-3 min on a 2-core machine
python -m pytest -q -m "not slow"         # skips 5 long numerical checks, ~20 s less
```

Install as a package with `pip install -e .`, or just put the repository root on `PYTHONPATH`.

## Modules

| Module | What it covers | Main functions |
|---|---|---|
| `maps` | B1–B4 | `logistic`, `henon`, `henon_inverse`, `standard_map`, `orbit`, `bifurcation_diagram`, `cobweb`/`plot_cobweb`, `lyapunov_1d`, `logistic_lyapunov`, `feigenbaum_delta` |
| `flows` | B6–B8 | `lorenz`, `rossler`, `pendulum`, `sho`; `euler_step`, `bradley_backward_euler_step`, `implicit_backward_euler_step`, `trapezoid_step`, `rk4_step`, `integrate`, `adaptive_step_doubling`, `velocity_verlet`, `solver_due_diligence`, `lorenz_series`/`rossler_series`/`henon_series` |
| `fixedpoints` | B5, B9 | `jacobian`, `find_fixed_point`, `classify`, `classify_2x2`, `lorenz_fixed_points`, `manifolds`, `map_unstable_manifold` |
| `sections` | B10, B11 | `poincare_section`, `poincare_section_refined`, `stroboscopic_section`, `close_returns`, `refine_upo_map` |
| `embed` | B14–B16 | `embed`, `mutual_information`, `choose_tau`, `false_nearest_neighbors`, `choose_m` |
| `invariants` | B12, B13, B17, B18 | `box_counting_dimension`, `cantor_set_points`, `correlation_sum` / `correlation_dimension` (with Theiler window), `kantz_lyapunov`, `wolf_lyapunov` |
| `predict` | B19 | `AnaloguePredictor` (k-NN / Lorenz analogues, local-linear, iterated), `skill_vs_horizon` |
| `denoise` | B20 | `geometric_noise_reduction` (known map, mean or Jacobian-weighted), `simple_nonlinear_noise_reduction` (Schreiber, model-free) |
| `control` | B21 | `ogy_logistic` |
| `surrogates` | null models | `shuffle`, `phase_randomized`, plus `aaft`, `iaaft`, `make_surrogates` |
| `analyze` | full pipeline + B25 | `analyze`, `to_jsonable` |
| `symbolic` | equation parsing | `ODESystem` (strings or callable → numeric F, exact Jacobian), `parse_params` |
| `phaseplane` | Visual Approach units 1–2 | `fixed_points`, `classify_fixed_point`, `trace_det_region`, `nullclines`, `conserved_quantities`, `check_conserved`, `blowup_time`, `analyze_system`, `plot_phase_portrait` |
| `continuation` | units 1–3 | `continue_equilibria` (pseudo-arclength; folds, transcritical, pitchfork, Hopf, hysteresis), `quasi_static_sweep`, `map_period_doubling`, `flow_period_doubling`, `plot_branches` |
| `delay` | unit 3 | `solve_dde`, `DDESystem` (strings with `x(t - tau)`), `scalar_roots` (Lambert W), `characteristic_roots` (pseudospectral), `linear_delay_regime` |
| `heteroclinic` | unit 4 | `analyze_dwell`, `find_saddles`, `dwell_episodes`, `predicted_dwell_ratio`, `integrate_log`, `may_leonard`, `plot_dwell` |
| `series` | v0.3 input | `load_series` (CSV/TSV/`;`/whitespace/.npy/.npz, column selector, missing markers, dt from a time column), `prepare_series` (gaps), `detect_transient`, `cycle_convergence`, `stationarity_check` |
| `complexity` | v0.3 | `permutation_entropy`, `statistical_complexity`, `forbidden_patterns`, `complexity_entropy_bounds`, `fit_return_map`, `generating_partition_1d`, `poly_jacobian_lyapunov`, `symbolize`, `block_entropies`, `entropy_rate`, `lz76_complexity`, `lz_entropy_rate`, `zlib_entropy_rate`, `randomness_profile` |
| `predictability` | v0.3 | `horizon_from_lambda`, `precision_gain`, `empirical_horizon`, `twin_horizon`, `lyapunov_spectrum_map`, `map_lyapunov` |
| `feigenbaum` | v0.3 | `estimate_deltas` (error propagation + covariance + Monte Carlo), `combine` (weighted mean, χ², Birge ratio, tension), `map_thresholds` |
| `chance` | v0.3 | `chance_or_chaos` (verdict + confidence + evidence + predictability), `determinism_test`, `loo_nrmse`, `harmonic_fit`, `exact_period` |
| `driven` | units 2, 4 | `stroboscopic`, `bifurcation_sweep` (vectorised over the parameter grid), `detect_period`, `peak_return_map`, `limit_cycle_period`, `pendulum_system` |

Conventions:
- Flows use the scipy signature `F(t, x)`.
- `fixedpoints.jacobian` / `find_fixed_point` take an autonomous `F(x)`, for example `lambda x: lorenz(0, x)`.
- Delays `tau` are in **samples**. Lyapunov exponents are per **time unit**, scaled by `dt`.

## Quick examples

```python
import numpy as np
from chaoskit import maps, flows, fixedpoints as fp, embed, invariants, predict, control

# Maps
maps.lyapunov_1d(maps.logistic, maps.logistic_deriv)          # 0.6931 (ln 2) at r = 4
delta, deltas, R = maps.feigenbaum_delta(10)                   # 4.66920...
R_, X_ = maps.bifurcation_diagram(maps.logistic, np.linspace(2.8, 4, 1200))
maps.plot_bifurcation(R_, X_)                                  # dots, never connected

# Solvers: numerics can fake physics
_, Xe = flows.integrate(flows.sho, [1, 0], 0.1, 1000, method="euler")   # spirals out
_, Xr = flows.integrate(flows.sho, [1, 0], 0.1, 1000, method="rk4")     # energy kept to ~1e-5
t, X, h = flows.adaptive_step_doubling(flows.lorenz, [1, 1, 1], 10.0, tol=1e-8)

# Fixed points and manifolds
J = fp.jacobian(lambda x: flows.lorenz(0, x), fp.lorenz_fixed_points()[1])
fp.classify(J)["type"]                                        # 'saddle-focus'
W = fp.manifolds(flows.pendulum, np.array([np.pi, 0.0]), T=15)  # separatrices

# Embedding and invariants from one observable
x = flows.lorenz_series(10_000, dt=0.01)[:, 0]
tau, _ = embed.choose_tau(x)                                   # 16 samples (first MI minimum)
m, info = embed.choose_m(x, tau)                               # 3
Y = embed.embed(x, m, tau)
invariants.correlation_dimension(Y, theiler=m * tau)["dim"]    # ~1.96
invariants.kantz_lyapunov(x, m, tau, dt=0.01)["lambda1"]       # ~0.98 (true 0.906)
invariants.box_counting_dimension(invariants.cantor_set_points())["dim"]   # 0.631

# Prediction, control
predict.skill_vs_horizon(x, m, tau, horizons=[1, 16, 100])["nrmse"]
control.ogy_logistic(r0=3.9)["final_error"]                    # ~1e-16 with |dr| <= 0.05
```

## The pipeline: `analyze(x, dt, name)`

```python
from chaoskit import analyze
res = analyze(x, dt=0.01, name="lorenz_x", out_dir="out/")
print(res["verdict_text"])
res["verdict"], res["tau"], res["m"], res["D2"], res["lambda1"]
```

Steps:
1. Standardize the series.
2. Pick **tau** from mutual information (first *significant* minimum; map-like series get tau = 1).
3. Pick **m** from false nearest neighbours (Kennel criteria, Theiler-excluded).
4. Compute the **correlation dimension** at m−1 … m+2 to check saturation.
5. Compute **Kantz λ1** at three neighbourhood sizes ε.
6. Run the **k-NN forecast vs 19 IAAFT surrogates** (one-sided rank test, p = 0.05).
7. Run the **due-diligence block**:
   - tau ±25%, m ±1
   - keep 1 of 4 and 1 of 9 samples
   - first and second half
   - N vs K^d data-length check
   - FNN-plateau noise warning
8. Write a verdict: **strong / weak / none**, with reasons and caveats.

It writes five PNGs: `*_embedding.png` (series, MI, FNN, reconstruction), `*_dimension.png` (C(ε) and local slopes, fitted region thick), `*_lyapunov.png` (S(Δ) curves with fit windows), `*_prediction.png` (error vs horizon, data vs surrogate band) and `*_diligence.png`.

**Verdict rule.**
- The verdict is **none** unless forecasts beat every surrogate. Without that there is no evidence of nonlinear determinism beyond a linear Gaussian process with the same spectrum and histogram.
- It is **strong** when the surrogate test passes with z ≥ 3, D2 saturates well below the embedding dimension over ≥ 0.4 decades, λ1 > 0 at every ε, and the total score is ≥ 4. The score counts those items plus ≥ 70% stable due-diligence checks, minus an FNN plateau or an insufficient data length.
- Anything in between is **weak**.

Scaling regions are chosen automatically, so look at the plots. As the course puts it, these calculations are "all but impossible to automate".

Example output (Lorenz x, N = 10,000, dt = 0.01, about 7 s):

```
lorenz_x: evidence of low-dimensional chaos: STRONG.
Embedding: tau = 16 samples (0.16 time units, first MI minimum), m = 3 (first m with FNN < 10%; refined to m=3 (FNN still falling steeply)).
Reasons:
  - k-NN forecasts 0.16 time units ahead beat all 19 iaaft surrogates (NRMSE 0.050 vs 0.882+-0.149, z=5.6, p=0.05)
  - correlation dimension 1.96 levels off as m grows (m=3: 1.96, m=4: 2.00, m=5: 2.03) over 1.4 decades of eps
  - Kantz lambda1 = 0.985 per time unit, positive and consistent across 3 neighbourhood sizes (range 0.949 to 1.02)
  - estimates hold within tolerance in 94% of due-diligence checks
Caveats:
  - changed under: second half (lambda1)
```

White noise gives **NONE**: forecasts no better than surrogates, D2 tracks m, no Kantz linear region, FNN plateau at 17%. A phase-randomized surrogate of the same Lorenz series also gives **NONE**.

## Command line

```
python -m chaoskit analyze data.csv --column x --dt 0.01 --out results/
```

- `--column` takes a header name or a 0-based index. The default is the first numeric column.
- Optional flags: `--surrogates 19`, `--surrogate-kind {iaaft,phase,aaft,shuffle}`, `--seed`, `--name`.
- The run writes the PNGs plus `<name>_report.txt` (the verdict) and `<name>_result.json` (all numbers) into `--out`.

## Dynamics tools (v0.2)

All five tools take a model as **equation strings** — `"x' = ..."`, `"dx/dt = ..."` or `"x: ..."`, one per variable, `^` allowed for powers, `ln` for log — plus parameters (`{"a": 0.08}` or `--param a=0.08`, expressions such as `3*pi/4` allowed). A Python callable works too, with numeric fall-backs for anything that needed symbols. Unknown symbols raise an error instead of silently becoming zero.

### `phaseplane` — fixed points, their types, nullclines, conserved quantities, blow-up

```python
from chaoskit import phaseplane as pp
res = pp.analyze_system(["a' = 3*a*(1 - a) - 2*a*b", "b' = b*(1 - b) + a*b/2"], box=[(-1, 3), (-1, 3)], plot="pp.png")
print(res["text"])     # (1/4, 9/8): stable spiral, eigenvalues -0.9375 ± 0.4961i; (1,0), (0,1) saddles; (0,0) unstable node
pp.conserved_quantities(pp.ODESystem(["r' = 3*r - 2*r*f", "f' = -f + 2*r*f"]))   # [-2f - 2r + 3 log f + log r]
pp.blowup_time("x*(1-x)", -1)["t_star"]                                          # 0.693147 = ln 2
```

- **Fixed points:** exact `sympy.solve` first, then a numerical multistart that also finds transcendental roots (all five pendulum equilibria in [−7, 7]). Families of non-isolated fixed points are reported, not dropped.
- **Classification** covers the cases the course skips: half-stable and nonlinearly stable/unstable 1-D points (first non-zero derivative), stars vs degenerate nodes, Δ = 0, and centres flagged as linear-only. Spirals also get a rotation sense.
- **Conserved-quantity search** systematises the lecture's "divide by the variable, take logs" trick. The candidate basis is ln xᵢ, ln Σxᵢ, monomials up to a chosen degree, and any extra terms you give. Requiring dH/dt ≡ 0 becomes a null-space problem in exact rational arithmetic. It finds the Lotka–Volterra H, the oscillator energy, and May–Leonard's P/N³, and correctly finds nothing for the glycolysis model.
- **Blow-up time:** t* = ∫dx/f to ±∞. It checks for a fixed point in the way and tests whether the integral converges (geometric decay of decade blocks). It is also cross-checked against an ODE run to |x| = 10⁷.

*Why it is useful.* Most real models arrive as equations, not data: an ecology or epidemic model, a chemical network, a control law, an economics toy model. This tool answers the first questions about them: where can the system rest, which of those states survive a nudge, how it moves near each one, and what it can never change. The conserved-quantity finder matters in practice. A conserved H tells you a model's oscillations are neutral, not self-sustained, which is the classic flaw in predator–prey fits. A conserved quantity also checks a numerical integrator for drift. The blow-up check flags models that run to infinity in finite time, such as runaway reactions, mutualism without saturation, or a mis-signed term, before you waste an integration on them.

### `continuation` — tipping points, hysteresis, Hopf onset, period doubling

```python
from chaoskit import continuation as ct
res = ct.continue_equilibria(["n' = r*n*(1 - n/K) - n**2/(1 + n**2)"], "r", (0.1, 0.8), x0=[0.2], params={"K": 10}, ds=0.005)
print(ct.summarize(res))
#   saddle-node at r=0.55952501 (n=1.13781) ... saddle-node at r=0.38397073 (n=4.78128)
#   HYSTERESIS: bistable for r ∈ [0.383971, 0.559525]; at r=0.5595 the state jumps from n=1.138 to n=7.72
L = ["x' = s*(y - x)", "y' = r*x - y - x*z", "z' = x*y - b*z"]
ct.continue_equilibria(L, "r", (2, 30), x0=[1.63, 1.63, 1], params={"s": 10, "b": "8/3"}, criticality=True)
#   hopf at r=24.736842, ω=9.62, subcritical (no small cycle: trajectory leaves to amplitude 40)
ct.map_period_doubling(["x' = a*x*(1-x)"], "a", 2.5, [0.5], 3.57)["thresholds"]   # 3, 3.449490, 3.544090, 3.564407, ...
```

- **Pseudo-arclength continuation** in any dimension goes round folds and records eigenvalues and stability along the branch.
- **Folds** are refined with a Moore–Spence extended system.
- **Branch points** are labelled transcritical or super/subcritical pitchfork by counting equilibria on each side.
- **Hopf points** are found where a complex pair crosses Re = 0. They come with frequency, period and an optional super/subcritical verdict from short simulations.
- **Hysteresis loops** are reported with the jump destination at each fold.
- **`quasi_static_sweep`** reproduces what an experiment sees: ramp the parameter up and down, let the system settle, and flag where the two passes disagree.
- **Maps:** flip-point detection follows the cascade orbit by orbit. That gives 6 logistic thresholds and a Feigenbaum ratio of 4.6687, plus the Hénon cascade.
- **Flows:** the period of the Poincaré-section sequence is tracked across a sweep (Rössler: 1 → 2 → 4).

*Why it is useful.* This is the standard tool for **tipping points**: a lake flipping turbid, an insect outbreak, an ice sheet, a power grid losing voltage stability, a reactor's runaway. It gives you three answers:
1. **Where the safe state ends.** That is the fold.
2. **Whether easing back the driver restores it.** That is hysteresis. Here the outbreak persists down to r = 0.384 even though it started at r = 0.560.
3. **Whether onset of oscillation is gentle or abrupt.** Super- vs subcritical Hopf decides whether a machine or circuit starts to hum quietly or jumps to a large-amplitude state.

Doing this by brute-force simulation misses unstable branches entirely and smears the critical points.

### `delay` — delay differential equations and their stability

```python
from chaoskit import delay as dl
H = dl.DDESystem(["N' = r*N*(1 - N(t - tau)/K)"], {"r": 1, "tau": 1.7, "K": 100})
H.stability([100])["verdict"]          # 'unstable, growing oscillation (rate 0.0331)'  (r·τ = 1.7 > π/2)
t, X = H.solve(history=50.0, t_end=300, h=0.02)          # limit cycle, period ≈ 6.96
dl.linear_delay_regime(r=1, tau=0.2)["decay_rate"]       # 1.29586 (Lambert W); e·r at r·τ = 1/e
```

- **Solver:** method of steps with RK4. Delayed values come from a cubic Hermite interpolant of the solution itself (4th order, verified), and the step is aligned to the smallest delay. It handles several constant delays, any history function and systems of any size.
- **Input:** delayed terms are written naturally, as `S(t - T)*I(t - T)`.
- **Stability, scalar case:** exact roots from every Lambert-W branch.
- **Stability, systems and several delays:** a Chebyshev pseudospectral discretisation of the generator gives the rightmost roots, each polished by Newton.

*Why it is useful.* Delays are everywhere feedback is slow:
- **control loops:** sensor and actuator lag, the "hotel shower", network congestion control;
- **epidemics:** incubation and reporting delays;
- **supply chains:** order lead times, which cause the bullwhip effect;
- **physiology:** blood-cell production, glucose–insulin;
- **ecology:** maturation time (Hutchinson).

The practical questions are *how much delay can this loop tolerate before it oscillates* (r·τ < π/2 here) and *at what period will it ring* (4τ at the margin). Ordinary ODE solvers cannot represent a delay at all. Padé or chain-of-compartments approximations shift exactly the thresholds you need.

### `heteroclinic` — detecting slowing, cycling switching between saddles

```python
from chaoskit import heteroclinic as hc
s = hc.may_leonard(0.8, 1.3)
t, U = hc.integrate_log(s, [0.3, 0.3, 0.35], 4000)       # log variables: populations reach 1e-100 without underflow
res = hc.analyze_dwell(t, np.exp(U))                     # or any (N,d) array / CSV from measurements
res["verdict"]   # 'heteroclinic cycle: saddles visited in repeating order [...], dwell times grow geometrically (ratio 1.55 ...)'
hc.predicted_dwell_ratio(s, res["saddles"], res["cycle"])["per_visit_ratio"]   # 1.5 = (β−1)/(1−α)
```

What it does:
- finds where a trajectory lingers;
- segments it into dwell episodes and their visiting order;
- fits the geometric growth of dwell times and the spacing of switches in log t;
- predicts the next switch;
- predicts the growth ratio independently from the saddles' eigenvalues, so a model can be checked against data.

`integrate_log` exists because a naive integration of these systems underflows to zero and locks onto a fake orbit.

*Why it is useful.* Heteroclinic switching is neither periodic nor chaotic, and the standard tools misread it: a "period" that keeps lengthening, a spectrum that drifts. It is the signature of:
- **rock-paper-scissors ecology:** side-blotched lizards, E. coli colicin strains, coral and marine communities;
- **competing strategies:** cyclic dominance in evolutionary games, market regimes, opinion dynamics;
- **neural switching:** winnerless competition in olfactory and motor sequences, binocular rivalry.

Recognising it tells you the system will look ever more stable at each state and then switch abruptly. With noise, dwell times stop growing and saturate. The geometric ratio quantifies how fast the dwell times lengthen.

### `driven` — Poincaré / stroboscopic analysis of forced systems

```python
from chaoskit import driven as dr
res = dr.bifurcation_sweep(dr.PENDULUM_EQS, "g", np.linspace(1.03, 1.14, 700), [-np.pi/2, 0], 1.0,
                           params=dr.PENDULUM_TAYLOR, angle_dims=[0], steps_per_period=100)
res["periods"]                     # 1 ... 2 ... 4 ... 8 ... None (chaos) ... 3
dr.plot_sweep(res, "pendulum.png")
dr.peak_return_map(L_lorenz, [1, 1, 1], "z")["fixed_point"]          # 39.83, slope −2.2 (unstable)
dr.limit_cycle_period(["x' = mu*(y - (x**3/3 - x))", "y' = -x/mu"], [2, 0], params={"mu": 100}, T_guess=170)
```

- **Stroboscopic map** for any x' = F(t, x).
- **Vectorised bifurcation sweep:** hundreds of parameter values in one RK4 integration (the demo's 700 drive strengths × 564 periods, plus a 941-value threshold sweep, take about 20 s), with the period of each attractor (angles compared mod 2π), a PNG and a CSV.
- **Successive-maxima return maps** (Lorenz map) with fixed point and slope.
- **Stiff-safe limit-cycle period**, with the van der Pol asymptotic formula including the μ^(−1/3) correction.

*Why it is useful.* Anything shaken, spun or switched periodically can be analysed this way:
- rotating machinery with an unbalanced load;
- ships rolling in waves;
- AC-driven circuits and power converters (subharmonic "period-doubling" in DC–DC converters);
- MEMS resonators;
- heart cells under pacing (period-2 "alternans" precedes arrhythmia);
- seasonally forced epidemics.

Sampling once per drive period turns a messy waveform into a few dots. The number of dots is the response period, and the sweep shows which operating amplitudes are safe (period 1), which give subharmonics, and which go chaotic. The return map reduces a 3-D flow to a 1-D map whose slope settles stability.

### Command line (new subcommands)

```
python -m chaoskit phaseplane --eq "r' = 3*r - 2*r*f" --eq "f' = -f + 2*r*f" --box 0:3 --plot lv.png --json lv.json
python -m chaoskit blowup --f "x*(1-x)" --x0 -1
python -m chaoskit continue --eq "x' = x - x**3 + h" --vary h --range=-1:1 --x0 -1.3 --plot branch.png
python -m chaoskit continue --eq "x' = -x + a*y + x**2*y" --eq "y' = b - a*y - x**2*y" --param a=0.08 --vary b --range 0.1:1.2 --x0 0.1,1 --criticality
python -m chaoskit continue --eq "x' = a*x*(1-x)" --vary a --range 2.5:3.57 --x0 0.5 --map --doublings 6
python -m chaoskit dde --eq "N' = r*N*(1 - N(t - tau)/K)" --param r=1,tau=1.7,K=100 --history 50 --t-end 200 --stability auto --out hutch.csv
python -m chaoskit heteroclinic data.csv --time-column t --columns N1,N2,N3 --plot dwell.png     # or --may-leonard 0.8,1.3
python -m chaoskit driven --pendulum --sweep g=1.03:1.14:700 --steps 100 --plot bif.png --csv bif.csv
python -m chaoskit driven --eq "x' = v" --eq "v' = -0.2*v - x - x**3 + F*cos(1.2*t)" --param F=0.4 --period "2*pi/1.2"
python -m chaoskit returnmap --eq "x'=10*(y-x)" --eq "y'=28*x-y-x*z" --eq "z'=x*y-8/3*z" --x0 1,1,1 --var z --T 1000 --plot lorenzmap.png
python -m chaoskit cycle --eq "x' = mu*(y - (x**3/3 - x))" --eq "y' = -x/mu" --param mu=50 --x0 2,0 --T-guess 90
```

A negative range must be written as `--range=-1:1`, otherwise argparse reads it as a flag. `examples/demo_dynamics.py` makes the two-panel demo figure (pendulum bifurcation diagram plus May–Leonard dwell times).

### Validation of the dynamics tools (course test cases)

| Check | Expected | Measured |
|---|---|---|
| J = [[1,1],[3,−1]] | saddle, λ = ±2, eigenvectors (1,1), (1,−3) | exact; directions not orthogonal |
| J = [[1,−2],[3,1]] | 1 ± i√6, unstable spiral, CCW | exact |
| ȧ = a(1−a+εb): ε = −0.5 / 0.5 / 0.9 | 0.667 / 2.0 / 10.0, stable | exact |
| ε = −2 | interior saddle (1/3,1/3), λ = −1, +1/3; (1,0) stable | exact ((1,0) is a degenerate node, λ = −1 twice) |
| ȧ = 3a(1−a)−2ab, ḃ = b(1−b)+ab/2 | (1/4, 9/8), λ = −0.9375 ± 0.4961i | (3/16)(−5 ± i√7), exact |
| Lotka–Volterra 3r−2rf, −f+2rf | H = ln r + 3 ln f − 2r − 2f; H(1,1) = −4 | found symbolically; drift < 1e−8 over t = 20 |
| May–Leonard α+β = 2, N₀ = (0.2,0.3,0.4) | P/N³ = 0.03292 conserved | found symbolically; max drift < 1e−9 |
| Glycolysis a = 0.08 | Hopf at b = 0.3464, 0.8485 (supercritical) | 0.34641016, 0.84852814, both supercritical |
| ẋ = x − x³ + h | h_c = 2/(3√3) = 0.3849; loop width 0.7698; jump 0.577 → −1.155 | 1e−9; exact |
| Budworm r = 0.4, K = 15 | 0.4746 (stable), 2.6648 (unstable), 11.8606 (stable) | exact to 1e−4 |
| Budworm K = 10 folds | analytic K = 2n³/(n²−1), r = 2n³/(1+n²)² | r = 0.383971, 0.559525 (1e−8) |
| Logistic map flips | 3, 1+√6 = 3.449490, 3.544090, 3.564407 | 1e−9 / 1e−6; δ estimate 4.6687 |
| Hénon b = 0.3 flips | 0.3675, 0.9125 | exact |
| Lorenz origin / C± | pitchfork r = 1 (super); Hopf r_H = 24.7368 (subcritical) | 1e−9 / 1e−6 |
| Rössler a = b = 0.2, section x = 0 | c = 2.5, 3.5, 4.0 → period 1, 2, 4 | exact (slow test) |
| ṁ = −r m(t−τ), r = 1, τ = 0.2 | decay rate 1.2959 | Lambert W 1.295856; simulation 1.29586 |
| rτ = 1/e | rate e·r | 2.71828 r (r = 1, 2.5) |
| rτ = π/2 | neutral, period 4τ | root ±i r; simulated period 4τ to 1e−4 |
| Hutchinson | stable iff rτ < π/2 | τ = 1.4, 1.5 stable; 1.65, 2.0 unstable; limit cycle at 1.7 |
| Logistic ODE x₀ = −1 / r = 2, x₀ = −0.5 / ẋ = x², x₀ = 1 | t* = ln 2 / ½ ln 3 / 1 | quadrature to 1e−9, ODE to 1e−5 |
| May–Leonard (0.5, 0.7) / (0.8, 1.3) interior | −1, −0.1818 ± 0.0787i / −1, +0.0161 ± 0.1397i | exact |
| May–Leonard (0.8, 1.3) | ln P slope −0.1; dwell ratio → 1.5 | −0.0975; ratios 1.665 → 1.507, eigenvalue prediction 1.5000 |
| Driven pendulum γ = 1.06 / 1.07 / 1.08 / 1.0826 / 1.105 / 1.13 | P1 (φ = −0.2466) / P2 / P4 / P8 / chaos / P3 | all reproduced; P2 φ = −0.1467, −0.3202 |
| Pendulum thresholds (fine sweep, demo script) | Taylor: 1.0663, 1.0793, 1.0821 | 1.0660, 1.0793, 1.0821 |
| Lorenz z-maxima map | maxima in [30.2, 47.1], fixed point ≈ 39.8 | [30.0, 47.3] at T = 2000 (range grows with T); fixed point 39.83, slope −2.2 |
| van der Pol μ = 30 / 100 | 1.614 μ (+ 7.014 μ^(−1/3)) | 50.54 / 162.84 (within 0.3% of the corrected formula) |
| Hopf normal form μ = 0.25 | period 2π/(ω + bμ) | 1e−6 |

### Discrepancies vs lecturer (and vs the course notes)

The tests pin the **corrected** values:

- **Logistic 2-cycle → 4-cycle** happens at **1 + √6 = 3.449490**, not the lecturer's "≈ 3.4646" (videos 49 and 50). Also, a = 3 is a **period-doubling (flip)** of f. It is a pitchfork only of f².
- **ẋ = −ax³** has the exact solution x₀/√(1 + **2**ax₀²t). The lecturer dropped the factor 2.
- **Saddle directions** of [[1,1],[3,−1]] are (1,1) and (1,−3). They are **not orthogonal**, which the lecturer said they were.
- **Asymmetric two-species Jacobian:** the (2,2) entry is **−9/8**, not +9/8. The equations were reconstructed from the stated nullclines, and the eigenvalues confirm the reconstruction.
- **May–Leonard two-species eigenvalues** are −1, −(1−α)(1−β)/(1−αβ) and (1−α−β+α²+β²−αβ)/(1−αβ). There is no zero eigenvalue. The **interior** eigenvalues carry the factor N*, and the radial one is exactly −1.
- **α + β = 2:** the conserved constant is **P(0)/N(0)³**, and the logistic denominator is 1 **+** N₀(eᵗ − 1). The orbits form a **neutral family**, not an attracting limit cycle, and the interior fixed point still exists.
- **Delay decay rate:** a small delay makes decay **faster** (r → e·r). The lecturer later says it slows down. The neutral condition is **rτ = π/2**, not τ = π/2.
- **Lorenz:** volume contraction does **not** rule out (attracting) limit cycles. The bifurcation at r = 1 is a **pitchfork** (found as such), and r_H = 24.74 is **subcritical** (the C± equilibria persist).
- **Course-notes error, not the lecturer's:** the notes call budworm r = 0.5, K = 10 "exactly on the saddle-node curve, double root at n = 2". In fact n = 2 is a **simple** root, and the three roots are 4 − √11, 2, 4 + √11. The K = 10 folds are at r = 0.383971 and 0.559525, so r = 0.5 is inside the bistable window. The tests assert the corrected statement.
- **Course-notes error:** at ε = −2 the point (1,0) is a degenerate (improper) node with λ = −1, −1, not a plain node.
- **Lorenz-map range** depends on run length: maxima in [30.2, 47.1] is what a 2000-time-unit run gives. The fixed point (39.8) is the robust number.
- **May–Leonard dwell ratio:** the notes' "1.43 and climbing" measured dominance periods, which approach 1.5 from below. Near-saddle dwell times approach it from above (1.665 → 1.507). Both converge to (β−1)/(1−α) = 1.5.

### Honest limits / misses

- **Fixed points** are searched in a box. Anything outside the box, or a root that sympy cannot solve and 300 random Newton starts miss, is not reported. A larger box or more `n_starts` helps.
- **Conserved quantities** are found only if they are linear combinations of the candidate basis (logs, monomials, your `extra` terms). Hamiltonians with cos(x), or rational invariants, need `extra=[...]`. Time-dependent invariants are out of scope.
- **Blow-up** decisions use a numerical convergence test: growth within about 0.05 of linear (x^1.03, x log x) is reported as no blow-up.
- **Continuation:**
  - It follows **one branch** from your starting point and does not switch branches at branch points. It counts the branches there, then you restart from them.
  - Hopf criticality comes from simulation, not the first Lyapunov coefficient, so it can say "undetermined" very close to degenerate Hopf points.
  - There is no continuation of periodic orbits (no fold-of-cycles or torus detection).
- **Map period doubling** assumes real multipliers. Neimark–Sacker (complex pair through the unit circle) is not detected.
- **DDE solver:**
  - It uses a fixed step, so there is no error control. Pick h by halving and comparing, as the tests do.
  - Only constant delays: no state-dependent or distributed delays.
  - Neutral DDEs (delayed derivatives) are not supported.
- **Pseudospectral roots:** accuracy depends on N (default 40). Very large delays relative to the time scale need a larger N.
- **Heteroclinic detection:**
  - It needs several complete visits.
  - With noise, dwell times saturate, so the ratio fit then reports the saturation and not a heteroclinic cycle; check `r2` and the ratios.
  - The saddle finder uses a speed threshold, so very fast transits plus slow non-saddle regions (relaxation oscillations) can create false "saddles". Pass `saddles=` when you know them.
- **Bifurcation sweeps:**
  - Fixed-step RK4: 100 steps per period reproduced 200 and 400 at every test point.
  - Each parameter value starts from the same initial condition. That is the course's convention, and the attractor found depends on it (the course's own caveat). For example, below γ ≈ 1.032 the pendulum lands on a different attractor.
  - Period detection near a bifurcation can report "no period" because of slow transients.
- **Van der Pol** period matches 1.614 μ only asymptotically: 18% high at μ = 10, 4% at μ = 30 and 1% at μ = 100. The corrected formula is within 0.3% from μ = 30 up.

## Chance or chaos (v0.3)

One call answers Feldman's question from the Butterfly Effect and Randomness units: *is this irregular record the product of chance, of a deterministic rule, or of both, and how predictable is it?* Built from his course *Dynamical Systems and Chaos* (SFI / Complexity Explorer, notes in `pl5/notes_A.md`, `notes_B.md`), reusing the v0.1 embedding, Kantz λ, correlation dimension, k-NN predictor and surrogate code.

```python
from chaoskit import chance_or_chaos
from chaoskit.series import load_series
x, name = load_series("SN_m_tot_V2.0.csv", column=3, missing=[-1])      # SILSO sunspots, ';' separated, -1 = missing
res = chance_or_chaos(x, dt=1/12, unit="years", name="sunspots", out_dir="out/")
print(res["text"])
res["verdict"], res["confidence"], res["evidence"], res["predictability"]
```

```
python -m chaoskit chance data.csv --column x --dt 0.01 --unit s --out results/ --json results/r.json
python -m chaoskit chance SN_m_tot_V2.0.csv --column 3 --missing -1 --dt 0.0833333 --unit years
python -m chaoskit chance lynx.csv --column value --unit years --transform log10
python -m chaoskit complexity series.csv --column x --generating           # PE, C, forbidden patterns, block/LZ/zlib rates
python -m chaoskit horizon --lambda 1 --bits --delta0 1e-7 --tolerance 0.1   # 19.93 steps; table of ln(k)/lambda
python -m chaoskit horizon series.csv --dt 0.01 --unit s                    # Kantz lambda + empirical k-NN horizon
python -m chaoskit feigenbaum --points 3,3.4494897,3.5440904,3.5644073 --sigmas 1e-4 --mc 20000
python -m chaoskit feigenbaum --measurements 4.3:0.8,3.5:1.5,4.4:0.1,4.5:0.6,4.3:0.1
python -m chaoskit feigenbaum --map "x' = r*x**2*(1-x)" --range 5:6 --x0 0.72
```

**Inputs.** CSV, TSV, `;`-separated (SILSO), whitespace text, `.npy`, `.npz`; with or without a header. `--column` takes a name or a 0-based index; by default the first numeric column that is not a time/index column. Empty cells, `NA`, `NaN`, `-`, `?` and any `--missing` value become gaps. Gaps up to `max(3, 0.5% of N)` samples are linearly interpolated; a longer gap is never bridged — the longest clean stretch is kept and the report says so. `--time-column` sets `dt` from the median spacing (warns if irregular); `--dt` overrides it. `--transform log|log10|sqrt|diff|detrend`. Series longer than 20,000 samples are cut to their last 20,000 for the heavy steps. Everything is printed as text and written in full to `--json`.

### Pipeline and verdicts

1. **Gaps → transient → drift.** The transient is found by asking, for each early delay vector, whether it is already on the set the second half of the record visits (threshold calibrated by querying one half of that set against the other, so sparse strands of a flow are not mistaken for "off-attractor"). It is trimmed and reported; > 10% of N (or > 100 samples) raises a *long transient* warning. A linear trend explaining > 50% of the variance, or a 3× change in variance across quarters, raises a non-stationarity warning.
2. **Periodicity.** Exact repetition x(n+p) = x(n) (relative mismatch < 1e-3), and the variance share R² of the best fixed-frequency harmonic fit. **Critical slowing down:** the cycle mismatch |x(n+p) − x(n)| is fitted for geometric decay in its linear regime; if a "period 4" record has a period-2 mismatch that is still shrinking, the report says *it looks period 4 but is period 2 with a long transient*, gives the multiplier and how many samples to skip.
3. **Embedding** with the existing `choose_tau` / `choose_m`. For map-like data (τ = 1) a polynomial return map in 1–3 lags is fitted with held-out R²; its Jacobian gives λ (and the full spectrum) directly. R² > 0.9999 = "exact map"; 0.8–0.9999 = "noisy map model" (λ of the deterministic skeleton, flagged as an estimate).
4. **Randomness/structure** (`complexity`): permutation entropy and Jensen–Shannon statistical complexity (order d with 5·d! < N, delay τ), forbidden ordinal patterns, block-entropy rate on the generating partition (critical point of the fitted 1-D map) or a median split (flagged non-generating), LZ76 and zlib rates.
5. **Determinism test** (`determinism_test`): in-sample k-NN forecast error at lead τ (all points as queries, temporal neighbours within m·τ excluded — much lower variance than one held-out block, which matters for short records) vs 19 **shuffled** surrogates (any temporal structure?) and 19 **IAAFT** surrogates (anything a linear Gaussian process with the same spectrum and histogram cannot do?). One-sided rank p-values; "passed" needs rank 0 and z ≥ 2. The IAAFT ensemble also gives the null distribution of forbidden ordinal patterns (an excess needs rank 0 and z ≥ 3).
6. **λ and D2**: the existing Kantz λ1 (three neighbourhood sizes; must be positive and consistent) and correlation dimension at m … m+2.
7. **Verdict** (decision tree, in this order): `periodic` (exact or harmonic R² ≥ 0.97) · `periodic+noise` / `chaos+periodic` (R² ≥ 0.5; tests run on the residual) · `white noise` (fails the shuffle test) · `linear noise` (passes shuffle, fails IAAFT, no forbidden-pattern excess — red/coloured noise) · `nonlinear, not chaotic` (nonlinear structure but no positive λ) · `chaos` / `chaos+noise` (nonlinear determinism **and** λ > 0; noise if the map model is noisy, FNN plateaus, or the forecast error is > 0.3 of the spread). A dominant spectral cycle (> 30% of the power within ±25% of the peak period) is named in the label.
8. **Confidence** = weighted share of the evidence items that point at the verdict (3 = surrogate tests, exact repetition; 2 = λ; 1 = forbidden patterns, D2, periodic share; 0.5 = PE), capped at 1 − 1/(n_surrogates + 1) for surrogate-based verdicts (0.95 with 19), minus 0.15–0.3 for N < 1000 / < 300, 0.1 for a long transient, 0.1 for non-stationarity. Every item is listed with `[+]` (supports) or `[-]` (against).
9. **Predictability** (`predictability`): T = ln(Δ/δ₀)/λ in the series' time unit; the table of what k× better measurement buys, ln(k)/λ; the empirical k-NN horizon (lead time at which out-of-sample NRMSE reaches 0.5) and error-growth rate. δ₀ = `precision=` if given, else the quantisation step of the data if it is on a grid, else 1% of the spread (said so in the report); Δ defaults to half the spread. For `periodic+noise` the report gives the long-range error floor √(1 − R²).

### Validation (course test cases, `tests/test_chance.py`, `tests/test_complexity_feigenbaum.py`)

| Check | Course / expected | Measured |
|---|---|---|
| r = 4 symbols, x0 = 0.613 (vid 52) | R R L R R | R R L R R |
| r = 4, L/R on the generating cut 0.5 (vid 53) | every length-k block 2⁻ᵏ ("as random as a coin") | k = 1…5 within sampling error (10⁵ iterates); cut found at 0.50006 from data |
| r = 4 entropy rate / λ (vids 53, 57) | 1 bit / 1 bit (= ln 2) | block h = 0.990–1.000, LZ76 1.02, zlib/shuffled 1.000; λ from fitted map 1.0001 bits; Pesin check agrees |
| r = 4, non-generating cut at 0.4 (vid 52) | not generating | h drops to 0.87 bits < λ |
| r = 2.4 (vid 57) | x* = 0.58333, λ = log₂0.4 = −1.32 bits | x* = 7/12; λ from the data's convergence −1.322 bits; from the map −1.3219 |
| Hénon a = 1.4, b = 0.3 (vid 98) | λ₁ ≈ 0.418 | QR on the map 0.4203; 2-lag polynomial fitted to the x series 0.4185 (λ₁ + λ₂ = ln 0.3); Kantz 0.423 |
| Hénon twins (0.2,0.2) vs (0.21,0.21) / (0.2001,0.2001), split > 0.5 | n = 12 / 26 | 12 / 26 |
| Hénon, 100× better precision | ln(100)/λ = 10.99 steps | 2,000 seeds: +11.10 (10⁻² → 10⁻⁴), +10.92 (10⁻⁴ → 10⁻⁶) |
| Logistic r = 4 twins 0.2 vs 0.21 / 0.2000001 (vid 47) | split at n = 4 / 20 | 4 / 20; formula ln(0.1/10⁻⁷)/ln 2 = 19.93 |
| Lorenz, 10⁻¹ → 10⁻⁸ (vid 48) | ln(10⁷)/0.906 = 17.8 time units | 17.79 |
| Feigenbaum from 3, 3.4494897, 3.5440904, 3.5644073 (vid 79) | 4.751, 4.656 | 4.7514, 4.6563 (± 0.008, ± 0.036 for σ = 10⁻⁴ per point; correlation −0.6) |
| Cubic map r x²(1−x) (vid 80) | onsets 16/3, 5.76365; δ₁ = 4.419 (quiz δ₂ = 4.618, unverified in the notes) | 5.33333333, 5.76364761, 5.86102476, 5.88210965, 5.88663602; δ = **4.4190, 4.6183**, 4.6582 |
| Experimental δ 4.3±0.8, 3.5±1.5, 4.4±0.1, 4.5±0.6, 4.3±0.1 (vid 83) | "consistent with 4.669" | weighted mean **4.350 ± 0.070**, χ²/dof = 0.22 (mutually consistent), **4.6σ below 4.669**; the two precise points alone are −2.7σ and −3.7σ |
| Logistic r = 3.44568 from 0.5 (vid 74) | looks period 4 after 100 steps; really period 2 {0.44085, 0.84937}, multiplier −0.98135 | period 2 {0.44085, 0.84937}, multiplier 0.9813, "LONG TRANSIENT … looks period 4" warning, also on the app's window x[100:300] |

Classification (5,000 samples unless stated; 19 + 19 surrogates; ~2 s each, Lorenz ~5 s):

| Series | Verdict | Confidence | Key evidence |
|---|---|---|---|
| logistic r = 4 | chaos | 0.95 | IAAFT z = 131; 645/720 forbidden patterns (surrogates 0–2); λ = 1.000 bit |
| logistic r = 3.5 | periodic (period 4) | 0.99 | exact repetition to 1e−10 |
| white noise | white noise | 0.95 | fails the shuffle test (p = 1.0); PE 0.99; D2 tracks m (3.9, 4.8, 5.7) |
| AR(1), φ = 0.9 (the classic false positive) | linear noise | 0.95 | passes shuffle (z = 59), fails IAAFT (z = −0.7); forbidden 41 vs surrogates 36–62; noisy linear map model λ = −0.103 ≈ ln 0.9 |
| AR(2) damped oscillator (period 130) | linear noise, dominant cycle | 0.95 | forbidden 570 vs surrogates 505–569: rank 0 but z < 3, so no false "nonlinear" call |
| Lorenz x (10,000, dt = 0.01) | chaos | 0.95 | IAAFT z = 47; 529/720 forbidden (surrogates 110–172); λ₁ = 0.98 per time unit; D2 1.96, 1.98, 2.00 |
| sine + 30% noise | periodic + noise | 0.95 | harmonic R² = 0.85; residual white |
| Hénon x | chaos | 0.95 | IAAFT z = 100; 662/720 forbidden (surrogates 5–15); exact 2-lag map, λ = 0.415; D2 1.16–1.22 |
| logistic r = 4 + 5% noise | chaos + noise | 0.92 | noisy map model (R² 0.90), skeleton λ = 0.56 (true 0.69) |

### Real data: sunspots and lynx (honest verdicts)

- **Monthly sunspot number, SILSO V2.0, Jan 1749 – Oct 2026 (N = 3,334, downloaded from https://www.sidc.be/SILSO/INFO/snmtotcsv.php):** **nonlinear, not chaotic — a noisy nonlinear oscillator with a dominant ~11-year cycle** (confidence 0.95). The k-NN forecast 2.7 years ahead beats all 19 IAAFT surrogates (NRMSE 0.846 vs 0.923 ± 0.022, z = 3.5) and 31 of 120 ordinal patterns never occur at a lag of 32 months (IAAFT surrogates: 0–4) — the cycle's fast rise and slow decay is a time asymmetry no linear Gaussian process makes. But there is no evidence of low-dimensional chaos: Kantz finds no linear stretching region at any ε, D2 does not saturate (3.5 at m = 4, no scaling region beyond), and the fixed-frequency harmonic fit explains only 25% of the variance because the period wanders (63% of the power lies within ±25% of 11 years). Empirical horizon: k-NN error reaches half the spread after ~6 months. **Yearly** sunspots (N = 326, https://www.sidc.be/SILSO/INFO/snytotcsv.php) give the same verdict (IAAFT z = 9.5) with confidence 0.75; the noisy 3-lag map model has a *negative* skeleton λ (−0.05 per year), i.e. a damped/limit-cycle skeleton kept going by noise, not chaos. This agrees with the long line of work that finds sunspots nonlinear but not convincingly low-dimensionally chaotic.
- **Canadian lynx 1821–1934 (log10, N = 114, Rdatasets copy):** periodic + noise (9.6-year cycle, 65% of the variance), confidence 0.65. With 114 points the tests have little power (no Kantz λ or D2 below 500 samples), so the well-known nonlinearity of the lynx cycle (Tong's threshold models) is **not detected** here: a miss from short data, not evidence of linearity.

Reports and plots: `examples/demo_chance.py`; the course figure is `/workspace/work/pl5/demo/chance_or_chaos_demo.png` (complexity–entropy plane coloured by verdict; horizon vs measurement precision with two-orbit experiments; measured δ vs 4.669).

### Why each tool is worth having

- **`series.load_series` / `prepare_series`** — real files have headers or not, odd delimiters, time columns and sentinel values (SILSO's −1); interpolating a long gap would invent dynamics, so it isn't done.
- **`detect_transient` + `cycle_convergence`** — a transient is the commonest way to fool every later statistic; near a bifurcation it lasts hundreds of steps (Feldman's r = 3.44568 "period 4" is period 2), and the multiplier tells you how much more to skip.
- **Permutation entropy / statistical complexity** — robust to monotone distortions and outliers, fast for any N; the C–H plane separates chaos (upper curve) from noise (lower right) at a glance.
- **Forbidden patterns vs IAAFT** — a deterministic map *cannot* produce some orderings; compared with surrogates it detects nonlinearity/time asymmetry even when forecasts barely improve (sunspots).
- **Generating partition + block entropies** — the only way the symbolic entropy rate equals the KS entropy; checking h = λ (Pesin) is an independent test of a λ estimate; a wrong cut (0.4) visibly loses entropy.
- **LZ76 / zlib rates** — model-free compressibility ("randomness = incompressibility", vid 54); the shuffled-copy ratio cancels compressor overhead and the histogram.
- **Determinism test vs shuffle and IAAFT** — the two nulls split "no structure" from "linear structure" from "nonlinear structure": this is what stops red noise (positive-looking Kantz slopes) being called chaos.
- **Map-model λ** — for clean map data it gives λ to 3 decimals (r = 4: 1.0001 bits; Hénon 0.4185) where Kantz gives ±0.01–0.03, plus the whole spectrum.
- **Classifier with evidence** — one verdict, but every test that went into it, which way it pointed, and why; confidence is honest about the p = 0.05 floor of 19 surrogates.
- **Horizon / precision table** — turns λ into the decision-relevant number: how far ahead, in days or years, and what a 10× better instrument buys (only ln 10/λ).
- **Feigenbaum with errors** — δ from measured onsets is a ratio of small differences; error propagation (validated by Monte Carlo), the covariance of consecutive ratios and a weighted mean with tension make "consistent with universality" a number, not an impression.

### Discrepancies vs the course and the notes

- **"Consistent with 4.669" (vid 83):** the five experimental values are consistent *with each other* (χ²/dof = 0.22) but their weighted mean 4.350 ± 0.070 is **4.6σ below** 4.669. The notes attributed this to small-n bias; the cubic-map numbers show that bias can go either way (logistic δ₁ = 4.75 *above*, cubic δ₁ = 4.42 *below* 4.669), so finite-n effects of a non-logistic shape can explain low values, but "within experimental error" is not true as stated.
- **Cubic-map δ₂ = 4.618** (quiz value, marked unverified in the notes) is confirmed: 4.6183; δ₃ = 4.6582.
- **"No statistical test could distinguish the r = 4 symbols from a coin" (vids 53, 59):** true for the L/R block statistics on the generating cut (and the tests confirm it), but the real-valued orbit is trivially distinguishable: 645 of 720 order-6 ordinal patterns never occur, which no coin-driven sequence does. The coin equivalence is a property of the partition, not of the data.
- **"Work a million times as hard for 5× better" (vid 47):** 0.01 → 10⁻⁷ is 10⁵, and `precision_gain` gives 16.6 extra steps for 10⁵ (19.9 for 10⁶).
- **Hénon "1,000× better precision doubles the horizon" (vid 98):** the change was 100×; it buys ln(100)/λ = 11.0 steps, matching the 12 → 26 split the twins show.

### Misses and limits

- **Kaplan–Glass** direction-vector determinism test is not implemented; the nonlinear-prediction test against two surrogate families is used instead.
- **Generating partitions** only for 1-D maps (critical points of a fitted return map). Hénon, higher-dimensional maps and flows get a median split, so their entropy rates are lower bounds; Pesin is checked only for 1-D maps.
- **Noisy map λ is biased low** (5% noise on r = 4: 0.56 vs 0.693, errors-in-variables); Kantz often finds no clean region on such data. Reported as an estimate.
- **Quasi-periodicity** (two incommensurate frequencies) is not a separate class; it lands in `nonlinear, not chaotic` or `periodic+noise`. The periodic component is fixed-frequency, so cycles whose period wanders (sunspots) are not counted as periodic.
- **Confidence is a heuristic score**, not a calibrated probability. Each surrogate test has a 5% false-positive rate: in the demo figure's seed the sine+noise residual "beat" its shuffled surrogates by chance (z = 2.6) and the confidence dropped to 0.57, while the verdict stayed right. More surrogates (`--surrogates 39`) sharpen p.
- **Short records** (< 500): no Kantz λ or D2; < 100: no surrogate tests. Lynx (114 points) is underpowered.
- **The transient detector** assumes the second half of the record is on the attractor; drift throughout is flagged, not removed (use `--transform detrend|diff`).
- **The empirical horizon** uses direct k-NN analogues and is conservative; a better model would extend it.
- **SILSO decimal-year column** is rounded to 3 decimals (median spacing 0.084), so pass `--dt 0.0833333` rather than `--time-column 2`.
- LZ76 is quadratic in the worst case; the profile uses at most the last 20,000 symbols.

## Validation (tests/)

| Check | Expected | Measured | Tolerance in test |
|---|---|---|---|
| Logistic r=4, λ | ln 2 = 0.6931 | 0.69315 | ±0.02 |
| Feigenbaum δ (superstable R₀…R₁₀) | 4.6692 | 4.66920 | ±0.01 |
| Lorenz λ1, Kantz from x (N=10k / 20k) | 0.906 | 0.985 / 1.06 | ±25% |
| Lorenz λ1, Wolf from x | 0.906 | 0.94 | ±25% |
| Lorenz D2, state space | 2.05 | 2.054 | ±0.2 |
| Lorenz D2, x embedding m=3/4 (N=10k) | 2.05 | 1.96 / 1.99 | ±0.2 |
| Hénon D2 / box-counting | 1.21 / 1.26 | 1.19 / 1.27 | ±0.1 |
| Hénon λ1, Kantz | 0.419 | 0.432 | ±0.05 |
| Cantor set box dimension | 0.6309 | 0.6311 | ±0.03 |
| SHO forward Euler energy | grows | 0.5 → 10,480 after 1,000 steps (h=0.1) | must grow monotonically |
| SHO RK4 energy | conserved | rel. drift 1.4e-5 (h=0.1), <1e-9 (h=0.01) | 1e-4 / 1e-9 |
| FNN m for Lorenz x | ≤ 4 | 3 | ≤ 4 |
| `analyze` Lorenz / white noise / phase surrogate | chaos / none / weaker | strong / none / none | exact |

Other tests cover:
- Bradley's SHO first-step values; RK4 order ≈ 4 and trapezoid order ≈ 2.
- Adaptive stepping; velocity Verlet energy bounds.
- Fixed-point classification (Lorenz, pendulum); separatrix energy of the pendulum manifolds.
- Hénon period-1 and period-2 UPOs by close returns plus Newton refinement; Poincaré and stroboscopic sections.
- Noise reduction gains; OGY capture; surrogate invariants.
- The CLI.

## Known limitations

- **Kantz λ1 is biased about 10–15% high on Lorenz.** Typical values are 0.95–1.06 against the true 0.906, still inside ±25%. Its automatic window runs from Δ = (m−1)τ to where S(Δ) comes within one nat of its saturation level.
- **Rössler λ1 is unreliable.** The true value is about 0.07, but `analyze` reports about 0.03 with an ε-dependent spread. The S(Δ) curves of this phase-coherent oscillator bend slowly into saturation, so the fit window catches the bend. As a result `analyze` rates Rössler **weak**, not strong. An optional `bend=` cutoff in `fit_kantz_slope` exists but is off by default because it destabilized the Lorenz fits.
- **Noise.** With 10–20% added observational noise, Lorenz drops to **weak**: D2 stops saturating and λ1 wanders. That is the honest answer, but `analyze` does not denoise for you.
- **Rule refinements.** Two choices go beyond the plain course rules (both documented in the docstrings):
  - `choose_m` adds a "keep going while FNN is still halving" refinement to the 10% rule. Without it Lorenz gets m = 2 (FNN 5%).
  - `choose_tau` ignores MI "minima" that sit on the estimator's noise floor and uses tau = 1 for map-like series. Without that the logistic map got tau = 10 and a verdict of none.
- **Surrogate type.** `analyze` uses IAAFT surrogates by default rather than plain phase randomization, so a non-Gaussian histogram alone cannot pass as nonlinearity. Pass `surrogate="phase"` for the plain version.
- **Not implemented:** B22 (DLA), B23 (chaotic music/dance variations), B24 (extreme-event forecasting), and targeting in B21.
