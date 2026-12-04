# Best model (classical route): the champion plus five one-number knobs

**Result: −29.4255 nats per hemicycle-year held out, 34 parameters**, on the Week 4 Scoreboard 1 protocol (fingerprint
`5e55384fbc54`, 9 leave-one-cycle-out folds, 18 wings, area-record amplitude, frozen 201 × 241 mesh).
That is **+0.379 ± 0.068 better than the director's champion, paired wing by wing, and better on all 18 wings.**

| model | params | held-out NLL (this machine) | paired gain vs champion | wings better |
|---|---|---|---|---|
| director's champion (Week 4) | 29 | −29.0468 (director's run: −29.0226) | — | — |
| **this model** | 34 | **−29.4255** | **+0.379 ± 0.068** | **18/18** |
| same search, selection-corrected (nested leave-one-cycle-out, §4) | 32–34 | **−29.3308** | **+0.284 ± 0.071** | 16/18 |
| same model, converged joint fit with restarts instead of the director's 2-sweep folds | 34 | −29.3664 (champion the same way: −29.0014) | +0.365 ± 0.084 | 18/18 |
| best student entry seen in public forks (Week 4) | 28 | −28.774 | — | — |
| Ryan's Week 4 entry | 26 | −26.315 | — | — |

This machine reproduces the champion at −29.0468 rather than the director's −29.0226 (same fingerprint; the baseline
shows the same ~0.02 offset). The paired gain is the number to compare. Taken from the director's −29.0226, it puts
this model at about **−29.40 on his machine**.

No history term, no neural network, nothing from the other hemisphere: this is an unconditional Week 4 entry, the same
kind of forecast as the champion, built from the champion's own resolver and fitter.

## 1. The model

The champion is unchanged (`shift=from_amplitude_1p`, `profile=asymmetric`, `width=instantaneous`, `gate=tanh_x`,
gamma envelope, exponential drift, threshold emission, log-A amplitude map). Five shared real numbers are added. Each
is exactly 0 in the champion, so the champion is the special case where all five are zero.

Notation: `L = ln(a_h / a_ref)` is how strong the wing is (a_h is the predicted amplitude, from the area record through
the fold's map), and `z = (μ(s) − 15°) / 15°` is where the belt's centre is right now.

| knob | what changes | form | fitted (all data) | range over the 9 folds |
|---|---|---|---|---|
| `r_mu` | the poleward/equatorward width ratio changes as the belt drifts | r → r · exp(a·z) | a = +0.43 | +0.41 to +0.54 |
| `r_mu2` | … and the change is curved | r → r · exp(b·z²) | b = +0.84 | +0.79 to +1.05 |
| `r_q` | stronger wings are more lopsided | r → r · (a_h/a_ref)^q | q = +0.11 | +0.11 to +0.24 |
| `dur_q` | stronger wings run through their cycle faster (Waldmeier) | envelope and gate see x / (a_h/a_ref)^q | q = −0.15 | −0.16 to −0.11 |
| `mua_q` | the drift track's scale depends on strength | μ_a → μ_a · (a_h/a_ref)^q | q = −0.11 | −0.16 to −0.11 |

Every knob keeps its sign in all 9 folds. In words:

- **Asymmetry follows the belt.** With r(μ) = 1.54 · exp(0.43 z + 0.84 z²): early in a cycle (belt near 30°) the
  poleward flank is about 3.5 times wider than at 15°; late in the cycle (belt near 5°) the ratio is back near the
  champion's single value. The champion had one ratio for the whole cycle.
- **Strong cycles are faster.** A wing twice as strong as the reference has an envelope about 10% shorter (gamma and
  gate together). The champion already moved strong envelopes earlier (its shift); this lets their length change too.
- `mua_q` only means something together with the asymmetry: the mean latitude of the model is the drift track *plus*
  the lopsided profile, so read it as a correction to where the track sits for strong wings, not as a standalone claim
  that strong cycles emerge lower.

Parameters: 10 shared (champion) + 5 knobs + 18 amplitudes + c = **34**.

## 2. What the held-out wing contributes

The same as the champion: **its own time origin only** (aligned on its own events with the fold's μ_b, which is the
protocol). Its amplitude is predicted from its own hemisphere's area record through the fold's map. Every knob is fitted
on the 16 training wings of each fold; none is a per-wing parameter, none reads the held-out wing's events, the other
hemisphere (decision #8), or cycles 16, 20 and 22.

## 3. How it was chosen

A forward search over one-parameter knobs on the 9-fold board, the way the director chose the champion's knobs (04b
§6). Each step adds the knob with the largest paired gain over the current model, and only if the gain clears **its own
standard error** (the course tie rule) **and is at least 0.01 nats/yr** (below that the score cannot resolve it: a finer
mesh moves it by 0.0005). The search stops when nothing clears both.

| step | adds | params | held-out | gain over previous step | wings |
|---|---|---|---|---|---|
| 0 | champion | 29 | −29.0468 | | |
| 1 | `r_mu` | 30 | −29.1705 | +0.124 ± 0.042 | 14/18 |
| 2 | `dur_q` | 31 | −29.2562 | +0.086 ± 0.039 | 15/18 |
| 3 | `r_mu2` | 32 | −29.3381 | +0.082 ± 0.026 | 15/18 |
| 4 | `mua_q` | 33 | −29.3918 | +0.054 ± 0.027 | 14/18 |
| 5 | `r_q` | 34 | −29.4248 | +0.033 ± 0.022 | 11/18 |
| 6 | nothing clears: `wp_mu` +0.011 ± 0.027, `steep_q` +0.003 ± 0.001, the rest ≤ 0 | | | | |

(The search ran on a cached copy of the harness and scored −29.4248; the bundled script, run from an empty cache,
gives −29.4255. The 0.0007 difference is the director's fitter landing a hair differently from a last-bit change in
floating-point order; the champion reproduces exactly.)

## 4. Is the gain real, or the search fitting the board? (the Week 7 check)

Picking the best of many knobs on the scored folds inflates the number. Four checks:

1. **Nested leave-one-cycle-out (the selection-corrected number).** For each of the 9 cycles, the whole search above was
   re-run *without that cycle* (an inner 8-fold leave-one-cycle-out on the other 16 wings, same rule, candidate pool
   `r_mu, r_mu2, dur_q, mua_q, r_q, wp_mu, theta_q, mub_q, rp_beta`). The cycle was then scored with whatever that search
   picked. The pool leaves out the knobs that lost at every step of the full-data search (`k_q`, `xcut_q`, `tau2`,
   `prof_beta`, `steep_q`, `image`, `eq_gap`, `wp_mu2`) to keep the run to about 8 hours; that choice used all the data,
   so this estimate is still slightly generous. The searches picked:

   | cycle left out | knobs its search picked |
   |---|---|
   | 12, 15, 17, 21 | the final five, in the same order |
   | 14, 18, 23 | the final five, in a different order |
   | 13 | `theta_q` instead of `dur_q`, the other four the same |
   | 19 | `r_mu`, `r_mu2`, `mua_q` only (nothing else cleared the rule without cycle 19) |

   Selection-corrected held-out: **−29.3308**, gain over the champion **+0.284 ± 0.071 (16 of 18 wings better)**. The
   full-data number (+0.379) is therefore optimistic by about 0.09 nats/yr; the rest of the gain survives a search that
   never saw the cycle it is scored on. Seven of nine searches land on exactly the submitted model, so the choice of
   model is stable. The two misses cost: 13N −0.45 with `theta_q` in place of `dur_q`, 19S −0.03 with three knobs.
   Quote the submitted model's −29.4255 as the board number (it is what the director gets by re-running the spec) and
   +0.28 as the honest size of what the search found.

2. **Not an artefact of the fitter.** The director's fold fits run 2 sweeps from a warm start. Re-fitting every fold to
   convergence (exact gradients, joint over shared parameters and amplitudes, warm + cold + jittered starts, best
   *training* likelihood kept) moves both models by about the same amount: champion −29.0014, this model −29.3664,
   gain +0.365 ± 0.084, 18/18. In every one of the 10 fits (all data + 9 folds) the warm start, the cold start (the
   model's default vector, uniform amplitudes: nothing from any fit) and the jittered start reach the same training
   optimum to within 1e-10 nats, so no fit diverged and none is stuck. Every fit has 15 shared numbers + 18 amplitudes
   + c = 34, the declared count.

3. **Not a quadrature leak.** Re-scoring every held-out wing with each fold's own parameters on finer meshes:
   201 × 241 −29.4248, 401 × 481 −29.4244, 801 × 961 −29.4243 (largest single-wing move 0.0007). The champion moves by
   the same amount (+0.0004 / +0.0006).

4. **Every knob still pulls its weight in the final model** (drop one, refit, pair against the full model):
   without `r_mu` −0.147 ± 0.035, without `dur_q` −0.111 ± 0.048, without `mua_q` −0.091 ± 0.046, without `r_mu2`
   −0.064 ± 0.030, without `r_q` −0.033 ± 0.022. Each loss is larger than its own standard error.

Also:
- **Not one wing.** The gain is +0.05 to +0.57 on every wing except 19N (+1.40). Without 19N: +0.318 ± 0.034, 17/17.
- **Physical plausibility on held-out cycle 19** (fold's own parameters): count error 13.0% / 8.3% (N/S), champion
  13.7% / 7.7%; latitude spread 7.91° vs observed 8.51° (champion 7.64°) and 7.58° vs 7.60° (champion 7.41°): better;
  latitude centroid 16.46° vs 17.16° (champion 16.73°) and 15.93° vs 16.37° (champion 16.15°): slightly worse.
- **Residuals:** KS median 0.042 (champion 0.044), not rejected on 10 of 18 wings (champion 10).
- The thinning bound still holds: every added factor leaves the profile peak at 1 and the gate at ≤ 1.

## 5. What was tried and lost

All one-number knobs, 0 = champion, director mode, 9 folds. "On the champion" is the knob alone; "in the search" is its
best showing at any later step.

| knob | idea | on the champion | in the search | verdict |
|---|---|---|---|---|
| `wp_mu` | width × exp(q·z) (width follows the belt) | +0.074 ± 0.031 | ≤ +0.011 once `r_mu` is in | the asymmetry knobs absorb it |
| `wp_mu2` | width × exp(q·z²) | — | +0.009 ± 0.009 | immaterial |
| `theta_q` | gamma time-stretch only (gate fixed) | +0.048 ± 0.045 | −0.060 once `dur_q` is in | `dur_q` does it better |
| `mub_q` | drift timescale × (a/a_ref)^q | −0.009 | +0.020 ± 0.019 (step 4), then ≤ 0 | tie |
| `k_q` | gamma skew changes with strength | −0.018 | −0.073 | loses |
| `xcut_q` | gate cut moves with strength (on top of the shift) | −0.011 | −0.060 | loses |
| `steep_q` | gate steepness × (a/a_ref)^q | −0.002 | +0.003 ± 0.001 | immaterial (< 0.01) |
| `tau2` | quadratic envelope shift, τ = c1·L + c2·L² | −0.151 | −0.137 | loses |
| `rp_beta` | poleward flank exponent (not Gaussian) | +0.008 ± 0.017 | ≤ +0.007 | tie |
| `prof_beta` | both flanks' exponent | −0.012 | −0.011 | loses |
| `image` | equatorial image term (zohare11's idea) | +0.007 | ≤ +0.001 | tie (the director found the same) |
| `eq_gap` | equatorial gap gate (hipolitoalzola's idea, never scored in their fork) | +0.002 ± 0.027 | ≤ +0.002 | tie |
| `mapquad` | quadratic amplitude map, ln a = b0 + b1 ln A + b2 (ln A)² (same hemisphere) | −0.007 ± 0.210 | −0.019 ± 0.187 | loses; huge spread (cycle 19's amplitude is extrapolated) |
| `w1` | additive width latitude slope | — | — | the fit broke (width went negative); replaced by `wp_mu` |

Students' other ideas were not re-run because the director already measured them on the champion (04b): student-t /
super-Gaussian / generalised profiles (lose to asymmetry), lognormal / Weibull / two-sided envelopes (tie or lose once
the gate is in), the amp_lat gate (tie; it also lets the gate exceed 1), drift variants (tie or lose). The
both-hemispheres amplitude map (−29.18 for the director) is barred by decision #8 and was not used.

## 6. Reproduce

```bash
python classical_best_model.py --repo /path/to/butterflai2     # a clone of SwRI-IDEA-Lab/butterflai2
```

One file, three parts: (1) the director's Week 4 harness copied verbatim from `04b_knob_proposals.solution.ipynb`
cells 4–21; (2) the model class (the champion's resolver plus the five knobs, about 50 lines); (3) the fit, the
director's own `run_variant` re-run of the champion as the paired reference, the cycle-19 plausibility check and a
Week 4-shaped report (`classical_scoreboard1_report_ryan-gao.json`, with an extra `paired_vs_champion` block and the
fitted values). It writes only into `--out`. No random seeds enter the fit. About 20–35 minutes on one CPU core.

## 7. Per wing (nats per hemicycle-year, frozen mesh)

| wing | champion | this model | gain | nested gain (§4) |
|---|---|---|---|---|
| 12N | -0.950 | -1.507 | +0.557 | +0.554 |
| 12S | -6.921 | -7.158 | +0.237 | +0.237 |
| 13N | -12.293 | -12.673 | +0.381 | -0.452 |
| 13S | -20.474 | -20.874 | +0.401 | +0.272 |
| 14N | -8.463 | -8.934 | +0.472 | +0.471 |
| 14S | -5.891 | -6.192 | +0.300 | +0.300 |
| 15N | -19.638 | -19.934 | +0.295 | +0.295 |
| 15S | -16.155 | -16.532 | +0.377 | +0.377 |
| 17N | -35.852 | -36.016 | +0.164 | +0.163 |
| 17S | -37.895 | -38.127 | +0.231 | +0.231 |
| 18N | -54.305 | -54.447 | +0.142 | +0.142 |
| 18S | -46.146 | -46.711 | +0.565 | +0.565 |
| 19N | -80.316 | -81.720 | +1.404 | +1.049 |
| 19S | -51.215 | -51.571 | +0.356 | -0.028 |
| 21N | -34.678 | -34.888 | +0.209 | +0.210 |
| 21S | -35.518 | -35.888 | +0.369 | +0.369 |
| 23N | -25.767 | -26.075 | +0.307 | +0.307 |
| 23S | -30.364 | -30.412 | +0.048 | +0.047 |

## 8. Relation to the hybrid route

`hybrid_README.md` in this folder adds the director's Week 6 history term to the champion, which is a conditional
forecast (it reads the wing's own past events) and a different kind of entry. It used an early cut of this search
(`r_mu`, `dur_q` only) as its base. There the history term absorbs most of what base knobs buy (+0.035 for two
knobs on top of the history), so swapping this five-knob base in would be expected to add little; it has not been run.
This model is the best **unconditional** entry: the same kind of forecast as every Week 4 board entry, the champion
included.
