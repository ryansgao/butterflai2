# Best model: decision (judged 3 Dec 2026)

**In short.** The best honest model is the director's Week 4 champion with two one-number additions and a wider
version of his own Week 6 history term. It scores **−31.4176 nats per hemicycle-year** held out on the Week 4
protocol (all 9 folds, all 18 wings). That is **+2.37 better than the champion and +2.64 better than the best student
entry (zohare11, −28.774), better on every one of the 18 wings in both comparisons.** I re-ran it from an empty cache
and got the same number to the last digit. Most of that margin comes from the director's own Week 6 idea: the model
also looks at the wing's own earlier sunspot groups, the way a forecaster would. So it is a different kind of forecast
from the Week 4 entries, and we say so wherever the number appears. About a third of the gain comes from sunspot
groups that come back into view one solar rotation later and get logged again. That is a quirk of the catalogue, not
physics; with those removed the model still beats the champion by 1.65 on every wing. The best model of the
classical kind (no history) is **−29.4255**, +0.38 over the champion on 18/18 wings. It is the runner-up, and we
present it as our best **unconditional** entry.

## 1. Winner

| | |
|---|---|
| Spec | champion (`shift=from_amplitude_1p`, `profile=asymmetric`, `width=instantaneous`, `gate=tanh_x`) + `r_mu` + `dur_q` + Week 6 history bank widened to τ ∈ {2, 5, 15, 30, 60, 120} d × ℓ ∈ {1.5, 3, 10}° (18 channels), parents = the wing's own strictly-past events, branching ratio capped at 0.95 (fitted 0.47–0.50), compensator in closed form, joint fit per fold, 2 sweeps |
| Parameters | 49 (29 champion + 2 extras + 18 history coefficients) |
| Held-out NLL (this machine, 201 × 241) | **−31.4176** (401 × 481: −31.4174) |
| Estimated on the director's machine | about −31.39 (this machine runs the champion 0.024 lower than his −29.0226) |
| Paired vs champion (same machine) | **+2.371 ± 0.229**, 18/18 wings, median +2.00, range +1.08 (17S) to +4.83 (19N) |
| Paired vs zohare11 (their own report, per wing) | **+2.644 ± 0.260**, 18/18 wings, median +2.31, range +1.24 to +5.79. Unconditional vs conditional, and the ~0.02 machine offset is inside the SE |
| Paired vs the classical runner-up | +1.992 ± 0.196, 18/18 |
| Kind | candidate, **conditional intensity**: the held-out wing contributes its own time origin and its own strictly-past events |
| Reproduce | `hybrid_best_model.py` inside a clone of the course repo (about 10 min on 3 cores) |

## 2. What I re-ran (the judge's own runs)

Both deliverable scripts were run from an empty cache in a fresh folder, on the latest upstream clone, under
`nice -n 15` with one thread per process. Neither run touched the notebook runner.

| claim | re-run result | match |
|---|---|---|
| hybrid C4 −31.4176, +2.371 ± 0.229, 18/18 | −31.4176, +2.3708 ± 0.2290, 18/18; 401 × 481 −31.4174 | per-wing difference 0.0 (bit for bit) |
| classical −29.4255, +0.379 ± 0.068, 18/18 | −29.4255, +0.3786 ± 0.0683, 18/18; champion re-run −29.0468 | per-wing difference 0.0 (bit for bit) |

Independent checks on the winner, fold 19 (the cycle with the largest gain), from `judge_checks.py`:

- **Future-leak probe.** For each held-out wing, I deleted every event after a cut at 25%, 50% and 75% of the wing.
  The history row and the intensity at every earlier event did not change: the largest difference is 3e-14, which is
  floating-point noise. The held-out wing's future does not reach its past.
- **Finer mesh.** 19N: −85.1481 / −85.1479 / −85.1478 at 201 × 241 / 401 × 481 / 801 × 961. 19S: −53.8444 /
  −53.8441 / −53.8441. Moves of 0.0003, far inside the ~0.01 bar. History is never integrated on the mesh.
- **Physical plausibility (20 simulated cycle-19 wings from fold 19's own parameters, no observed events used):**

  | wing | observed count | simulated count | observed centroid | simulated | observed spread | simulated |
  |---|---|---|---|---|---|---|
  | 19N | 1590 | 1382 ± 77 (−13%) | 17.16° | 17.10° | 8.50° | 7.88° |
  | 19S | 1121 | 1244 ± 75 (+11%) | 16.37° | 16.29° | 7.60° | 7.56° |

  Latitude centroid and spread are better than the champion's (champion: 16.73° / 16.15° centroids, 7.64° / 7.41°
  spreads). The count error of a forecast *from scratch* is the same as the champion's (13.7% / 7.7%). The
  conditional count error the route reports (5.6%) is smaller only because it is given the observed past. **Say
  this whenever the 5.6% is quoted.**

## 3. Anti-gaming checklist (technical map §9)

| check | winner (hybrid C4) | runner-up (classical) |
|---|---|---|
| Fold leakage: clock, `a_ref`, amplitude map and every shared number fitted on training wings only | yes (asserted: no held-out or withheld cycle in `train`) | yes (Week 4 `loco_v2`, copied verbatim) |
| Warm start from the all-data fit (the harness's own protocol, same for the champion) | yes; the history weights start fresh at 0.01 in each fold | yes; cold and jittered starts reach the same training optimum to 1e-10 |
| Opposite-hemisphere information | none: parents come from the scored wing only | none |
| Withheld cycles 16 / 20 / 22 | untouched (asserted; `withheld_cycles_touched: false`) | untouched |
| History strictly past (`<`) | yes; judge's future-leak probe: 3e-14 | no history |
| Parameter count = spec | 49 declared = 29 + 2 + 18 | 34 = 15 shared + 18 amplitudes + c |
| Gates and profiles ≤ 1, thinning bound | base unchanged (asserted in the simulator); n < 0.95 asserted | every new factor keeps the peak at 1 (asserted) |
| Finer-mesh rescore within ~0.01 | +0.0002 at 401 × 481 (all wings), +0.0003 at 801 × 961 (fold 19) | +0.0004 / +0.0005 at 401 / 801 |
| Choices on validation cycle 13 only | channel grid: 6 grids screened on cycle 13 only (logs checked). Without cycle 13: +2.424 ± 0.255, 16/16 | not applicable (no budget) |
| Choices made on the 9-fold board | `r_mu`, `dur_q`: chosen by the classical search on the board. The classical nested leave-one-cycle-out picks `r_mu` in 9/9 cycles and `dur_q` in 7/9, and both add only +0.035 ± 0.012 on top of the history | yes, measured: nested leave-one-cycle-out gives +0.284 ± 0.071 (16/18) against +0.379 full-data |
| Seed spread | no seeds in the fit; deterministic, so no spread to clear | deterministic |
| KS beside NLL | median 0.028, not rejected on 15/18 wings (champion 0.044) | median 0.042, 10/18 |

The winner passes every check. One caveat is not a leak but must be stated with it: **31% of the gain (0.73 of 2.37)
depends on pairs of groups one, two or three solar rotations apart at almost the same latitude.** Those are mostly
regions coming back into view and getting a new number. Masking the same amount of data at half-rotation lags
*raises* the score, so this is specific to the rotation. With the rotation pairs masked, the model is −30.693,
still +1.646 ± 0.191 on 18/18 wings.

## 4. What each route contributed

| route | contribution to the winner | its own best |
|---|---|---|
| (b) history bank on the champion | **+2.165 ± 0.213** with the director's 8-channel bank as it stands; **+0.170 ± 0.051** more from the wider grid chosen on cycle 13 | bank+ alone, −31.3822 (47 parameters): the version with no choice made on scored folds beyond the champion |
| classical one-number knobs | `r_mu` and `dur_q`: **+0.035 ± 0.012** on top of the history (14/18). Alone on the champion they are worth about +0.23; the history absorbs the rest, as in the director's Week 6 reading | the five-knob model, −29.4255, +0.379 ± 0.068 (selection-corrected +0.284 ± 0.071) |
| (a) neural correction champion × exp(MLP) | nothing; it loses or ties | none adopted |

## 5. Every claim, and the ruling

**Accepted.**

1. **Hybrid C4, −31.4176 (49 p): the winner.** Reproduced bit for bit; passes every check.
2. **Classical five-knob model, −29.4255 (34 p): the best unconditional entry and the runner-up.** Reproduced bit for
   bit; selection-corrected gain +0.284 ± 0.071; converged-fit gain +0.365 ± 0.084. Not the winner because the
   winner beats it by +1.99 ± 0.20 on 18/18 wings. It stays in the folder because it is the like-for-like answer to
   the Week 4 question (no history), and that is the fair number to put beside other students' Week 4 entries.
3. **bank+ without extras, −31.3822 (47 p): the honest fallback.** No knob chosen on the scored folds. If anyone
   objects to the two board-chosen extras, quote this. The ranking is unchanged.

**Rejected or not adopted.**

| claim | number | why |
|---|---|---|
| C3: four extras + bank+ (51 p) | −31.4162 | ties C4 with two more parameters (parsimony rule) |
| C1, C2: extras + the director's 8-channel bank | −31.2589, −31.2521 | beaten by the same extras on bank+ |
| The director's bank alone, 9 folds | −31.2120, +2.165 | superseded by bank+ (+0.170 ± 0.051, 14/18). This is still the core of the winner and is credited to him |
| C4 with 4 sweeps per fold | −31.4320 (+0.014) | not a gaming problem, but the champion it is paired with uses 2 sweeps; a protocol-matched comparison wins |
| Classical converged-fit (exact-gradient) mode | −29.3664 | same reason: a different fitter from the board's; it only confirms the gain is not a fitter artefact |
| Neural correction A: inputs (s, \|λ\|, z, hemisphere), 32 wide | −28.4577, −0.589 ± 0.233 (7/18) | loses; its cycle-13 budget (+0.33 there) did not transfer, so it learns bumps tied to hemisphere and amplitude |
| Neural correction D2: same inputs, 16 wide, weight decay | −28.6549, −0.392 ± 0.225 (5/18) | loses; southern wings lose 1–2.3 each |
| Neural correction N1: inputs (s, \|λ\|) only | −29.0407, −0.006 ± 0.021 | tie; the cycle-13 budget stopped it at 10 epochs |
| N2: bank+ × exp(MLP(s, \|λ\|)) | −31.3823, +0.0001 ± 0.004 over bank+ | nothing to add; the budget stopped it at 1 epoch |
| NN runs cut off by the usage limit (lr 1e-3, `noz` inputs, map amplitudes, NN-on-bank with full / `noz` inputs: +0.10 / +0.19 on cycle 13) | budgets only | never scored on 9 folds, so they are not claims. A cycle-13 number alone is not evidence: route A also looked good on cycle 13 and lost |
| Classical knobs that lost or tied in the search: `wp_mu`, `wp_mu2`, `theta_q`, `mub_q`, `k_q`, `xcut_q`, `steep_q`, `tau2`, `rp_beta`, `prof_beta`, `image`, `eq_gap` | see `classical_README.md` §5 | below their own SE, below 0.01, or negative |
| `mapquad` (quadratic amplitude map) | −0.007 ± 0.210 | loses, with a huge spread (cycle 19's amplitude is extrapolated) |
| `w1` (additive width slope) | fit broke | width went negative; replaced by `wp_mu` |
| Both-hemispheres amplitude map (director's −29.18) | — | **barred** (decision #8: no opposite-hemisphere information); not used by either route |

**Not tested.** The classical five-knob base under bank+. The route's own numbers predict at most a few hundredths
(two knobs added +0.035 on top of the history; four knobs added +0.034). If Week 8 runs it, it is one
`hybrid_combo.py` run of about 6 minutes, and it must clear its own SE against C4 to replace it.

## 6. How to present it

- Headline: **−31.42 (about −31.39 on the director's machine), +2.37 ± 0.23 over his champion on 18/18 wings.**
  Say in the same sentence that it is his Week 6 history term on his champion: a conditional forecast.
- Beside it: **−29.43 as the best unconditional entry**, +0.38 ± 0.07 (+0.28 selection-corrected), 18/18. This is
  the number to compare with the Week 4 board, where zohare11's −28.774 is the best student entry (+0.65 ± 0.12,
  18/18).
- Always quote the rotation-lag share (31%) and the masked number (+1.65, 18/18).
- Week 8's one-time reveal on cycles 16, 20 and 22 should score exactly this spec, frozen now, and the classical
  runner-up beside it.
