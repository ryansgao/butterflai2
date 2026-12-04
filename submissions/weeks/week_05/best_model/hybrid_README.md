# Best model (hybrid route): champion + Week 6 history bank

**Result: −31.4176 nats per hemicycle-year held out**, on the Week 4 Scoreboard 1 protocol (fingerprint
`5e55384fbc54`, 9 leave-one-cycle-out folds, 18 wings, area-record amplitude, frozen 201 × 241 mesh).
That is **+2.371 ± 0.229 better than the director's champion, paired wing by wing, and better on all 18 wings.**

| model | params | held-out NLL (this machine) | paired gain vs champion | wings better |
|---|---|---|---|---|
| director's champion (Week 4) | 29 | −29.0468 (director's run: −29.0226) | — | — |
| **this model** | 49 | **−31.4176** | **+2.371 ± 0.229** | **18/18** |
| same, on a 401 × 481 mesh | 49 | −31.4174 | +2.371 | 18/18 |
| best student entry seen in public forks (Week 4) | — | −28.774 | — | — |

This machine reproduces the champion at −29.0468 rather than the director's −29.0226 (same fingerprint; the baseline
shows the same ~0.02 offset). So the paired gain is the number to compare. Taken from the director's −29.0226, it
puts this model at about −31.39 on his machine.

**Most of the gain comes from the director's own Week 6 construction.** The history bank in this model is his: a
term that adds the wing's own strictly-past emergences, from the Week 6 solution notebook (Tasks 56–58). He measured
it at +2.59 ± 0.43 on the 3 folds of the Week 5+ protocol. On all 9 folds of the Week 4 protocol it measures +2.165 ± 0.213
here (18/18 wings). Our own additions are two changes, and each clears its own error bar:

1. a wider channel set for the bank (+0.170 ± 0.051 over his bank; chosen on validation cycle 13 only);
2. two one-parameter base extras (+0.035 ± 0.012 on top of that).

The few students who ran the Week 6 or Week 7 notebooks report the same bank on those weeks' 3-fold protocols.
Those numbers are on a different scale (different folds and wings) and cannot be compared with this one.

## 1. The model

For a wing *h* (one hemisphere of one cycle), at absolute latitude |λ| and aligned time *s*:

```
Λ_h(|λ|, s) = base_h(|λ|, s)  +  Σ_m β_m Σ_{j: s_j < s} exp(−(s − s_j)/τ_m) · exp(−(λ − λ_j)² / 2ℓ_m²)
```

- **Base** = the Week 4 champion (`shift=from_amplitude_1p`, `profile=asymmetric`, `width=instantaneous`,
  `gate=tanh_x`), plus two real numbers that are exactly 0 at the champion:
  - `r_mu`: the profile's asymmetry changes as the belt drifts, r(μ) = r · exp(q (μ − 15°)/15°);
  - `dur_q`: the whole envelope (gamma and gate together) is stretched in time by (a_h / a_ref)^q, so strong cycles
    can rise and decay at a different speed (Waldmeier). The fitted q is −0.07 to −0.11 across folds: strong cycles run faster. `r_mu`'s q is +0.26 to +0.31.
- **History** = the director's Week 6 bank, with the channel grid widened from τ ∈ {2, 5, 15, 60} d × ℓ ∈ {3, 10}°
  to τ ∈ {2, 5, 15, 30, 60, 120} d × ℓ ∈ {1.5, 3, 10}° (18 channels). Everything else is his code, unchanged:
  - parents are **strictly** earlier events (`<`, never `≤`), from the same wing only, so the same hemisphere only;
  - the compensator is computed in closed form, with the erf truncation at the domain edges;
  - the branching ratio is capped at 0.95. Fitted values are 0.47–0.50 in every fold.
  - Fitted weight sits on 60 d / 1.5°, 120 d / 1.5° and 60 d / 3°.
- **Fit**: base and history are fitted jointly on the 16 training wings of each fold. This is the Week 6 block sweep
  (history, shared block, amplitudes, then `c` re-solved by count matching), 2 sweeps, warm-started from the
  in-sample fit as the Week 4 harness does for every entry.
- **Parameters**: 29 (champion) + 2 extras + 18 history coefficients = 49.

## 2. What the held-out wing contributes

| information | Week 4 entries | this model |
|---|---|---|
| its own time origin (alignment from its own events, using the fold's μ_b) | yes | yes |
| its amplitude | the area record, through the fold's map | same |
| **its own strictly-past events** | no | **yes, through the history term** |
| anything from its future, the other hemisphere, another wing, or cycles 16/20/22 | no | no |

The model is therefore a **conditional intensity**: it forecasts the next emergence given everything already seen
on that wing. Week 6 states this as legal: "a forecaster has them". It is a different kind of prediction from an
unconditional Week 4 entry, and the report says so (`held_out_unit_contributed`, `kind`). The number is comparable
with −29.0226 in the sense that it uses the same scoring code, folds, mesh, window and amplitude source. It is not a
like-for-like unconditional forecast, and should not be presented as one.

## 3. Where the gain comes from, and the Week 7 check

Week 7 asks whether a model wins for the wrong reasons. Two readings matter here.

- **The director's own reading in Week 6:** history on the champion mostly makes up for what the base gets wrong
  (a slow, local correction to the rate), more than it measures true triggering. Our numbers agree with this.
  - The two base extras are worth +0.23 on their own but only +0.035 once the history is in: the history had
    already absorbed most of it.
  - The weight sits on the slow channels (60–120 d).
  - There is no arrow of time in Week 6.
- **Re-catalogued returns (Week 7's degeneracy).** An active region seen again after one solar rotation (27.3 d) can
  get a new group number at the same latitude. A 60-day, 1.5–3° channel can "predict" that. To measure it, every
  parent-child pair within ±3 d of 1, 2 or 3 synodic rotations and within 2° in latitude was removed. The same region
  was removed from the compensator, so the masked model is still a proper point process.

| variant | held-out | gain vs champion |
|---|---|---|
| this model | −31.4176 | +2.371 ± 0.229 |
| same, return-lag pairs removed | −30.6930 | **+1.646 ± 0.191 (18/18)** |
| control: the director's bank, mask placed at k − ½ rotations instead | −31.3588 | +2.312 (raises the bank's +2.165) |
| control: the director's bank, mask at k + ½ rotations | −31.3157 | +2.269 (also raises it) |

So about **0.73 of the 2.37 nats (31%) depends on pairs at rotation lags.** Masking the same amount of data at
half-rotation lags *raises* the score, so this effect is specific to the rotation lags; it is not caused by removing
data in general. This part of the gain most likely comes from how the Sun is observed (regions come back into view, the far side
cannot be seen). It is real structure in the catalogue the scoreboard scores, so it is not a leak, but it is not
dynamo physics. **With all of it removed, the model is still 1.65 nats better than the champion on every wing.**

Other checks:

- **Mesh**: the score moves by +0.0002 from 201 × 241 to 401 × 481. The director's bank moves +0.0002 at 401 × 481
  and +0.0003 at 801 × 961; the champion itself moves +0.0004 and +0.0005. History is never integrated on the mesh; its compensator is in closed form.
- **Residuals**: the KS median is 0.028 (champion 0.044). The time-rescaling KS test does not reject on 15 of 18
  wings, against 9 of 18 for Ryan's Week 4 entry.
- **Counts on cycle 19**: the expected count, given the observed past, is 5.6% from the observed count. One
  simulated wing pair gave 1365 / 1281 events, against 1590 / 1121 observed. The simulation draws the base by
  thinning against its analytic bound, then offspring generation by generation.
- **Convergence**: with 4 sweeps per fold instead of the protocol's 2, the score improves by only 0.014 (to −31.4320).
  The headline stays at 2 sweeps, the same as the champion it is paired with.
- **Determinism**: there are no random seeds in the fit. The bundled script, run from an empty cache, reproduces
  every wing bit for bit (checked twice).

## 4. Where each choice was made

| choice | made on | scored folds involved? |
|---|---|---|
| the champion | the Week 4 board (the director) | yes, as for every Week 4 entry |
| the history bank's form, cap, strict past, closed-form compensator | the director's Week 6 notebook | no |
| the wider channel grid (6 τ × 3 ℓ) | **validation cycle 13 only**: 6 candidate grids, picked the simpler of two ties (+1.878 on cycle 13) | cycle 13 is also one of the 18 scored wings. Leaving cycle 13 out: +0.160 ± 0.055 over the director's bank |
| the two extras `r_mu`, `dur_q` | a separate classical search over about 20 one-parameter extras, ranked on the 9-fold board, the same way the champion's knobs were chosen | yes. Their gain on top of the history was measured for only 4 combinations (2 sets of extras × 2 banks), all positive: +0.035 ± 0.012, +0.034 ± 0.016, +0.040 ± 0.017, +0.047 ± 0.021 |

Without the extras, the same script with `--no-extras` gives **−31.3822 (+2.335 ± 0.229, 18/18)**. That is the
version with no knob chosen on the scored folds beyond the champion itself. The 0.035 gap between the two versions
does not change any standing.

## 5. What was tried and lost

All on the same 9 folds, paired against the champion (positive = better).

| route | variant | held-out | gain vs champion | verdict |
|---|---|---|---|---|
| (a) neural correction | champion × exp(MLP(s, \|λ\|, standardised log A, hemisphere)); 32 wide, 2 deep, starts at zero output; epoch budget read on cycle 13 (cycle 14 for the fold that scores 13); seeds 42/43/44 averaged | −28.4577 | **−0.589 ± 0.233** (7/18), seed spread 0.165 | loses |
| (a) | same, 16 wide, weight decay 1e-2 | −28.6549 | **−0.392 ± 0.225** (5/18), seed spread 0.098 | loses. Southern wings 14S, 15S, 18S, 19S lose 1–2.3 each |
| (a) | inputs (s, \|λ\|) only (no amplitude, no hemisphere), 16 wide, weight decay 1e-2 | −29.0407 | −0.006 ± 0.021 (9/18), seed spread 0.001 | tie. Training made cycle 13 worse from the first step, so the budget stopped it at 10 epochs; the network barely moves |
| (c) neural on history | wider-grid history model × exp(MLP(s, \|λ\|)), same settings | −31.3823 | +0.0001 ± 0.004 over the history model alone (7/18) | nothing to add. The budget on cycle 13 stopped at 1 epoch |
| (b) | the director's bank (8 channels), 9 folds | −31.2120 | +2.165 ± 0.213 (18/18) | superseded by the wider grid |
| (b) | wider grid, no extras | −31.3822 | +2.335 ± 0.229 (18/18) | runner-up (see section 4) |
| (c) | four extras (`r_mu`, `dur_q`, `wp_mu`, `mua_q`) + wider grid | −31.4162 | +2.369 ± 0.233 | ties with the best, two more parameters: not kept |
| (c) | four extras + the director's bank | −31.2589 | +2.212 ± 0.213 | the extras add +0.047 ± 0.021 on top of his bank |

On the neural correction: the epoch budget looked good on cycle 13 (+0.25 to +0.33 there), but this did not carry
to the other cycles. With amplitude and hemisphere as inputs, the network most likely learns bumps specific to a
hemisphere or an amplitude that do not repeat from cycle to cycle. Without those inputs, cycle 13 shows nothing to
learn: the budget stops the network almost at once, and it ties with its base, both on the champion and on the
history model. This matches Week 5, where no neural field beat the champion.

## 6. Reproduce

```bash
# inside a clone of github.com/SwRI-IDEA-Lab/butterflai2 (needs data/ and legacy/), course environment
python hybrid_best_model.py              # about 10–20 min on 3 cores; writes hybrid_scoreboard1_report_ryan-gao.json
python hybrid_best_model.py --no-extras  # the runner-up, −31.3822
```

The script is self-contained, one file:
1. the Week 4 harness, copied from the 04b solution notebook (cells 4–21);
2. the champion-plus-extras model class;
3. the Week 6 history bank, fit and scoring cells, copied from the 06 solution notebook;
4. the fold loop, scoring and report.

It refits the champion as the paired reference and asserts the fingerprint.

## 7. Per wing (nats per hemicycle-year, frozen mesh)

| wing | champion | this model | gain |
|---|---|---|---|
| 12N | −0.950 | −4.396 | +3.446 |
| 12S | −6.921 | −9.399 | +2.478 |
| 13N | −12.293 | −14.353 | +2.060 |
| 13S | −20.474 | −22.304 | +1.830 |
| 14N | −8.463 | −12.122 | +3.659 |
| 14S | −5.891 | −7.986 | +2.095 |
| 15N | −19.638 | −21.483 | +1.844 |
| 15S | −16.155 | −17.908 | +1.754 |
| 17N | −35.852 | −37.791 | +1.939 |
| 17S | −37.895 | −38.974 | +1.078 |
| 18N | −54.305 | −56.210 | +1.904 |
| 18S | −46.146 | −47.698 | +1.552 |
| 19N | −80.316 | −85.148 | +4.832 |
| 19S | −51.215 | −53.844 | +2.629 |
| 21N | −34.678 | −36.019 | +1.341 |
| 21S | −35.518 | −38.263 | +2.745 |
| 23N | −25.767 | −27.575 | +1.808 |
| 23S | −30.364 | −34.043 | +3.679 |

Without cycle 13 (the cycle used to choose the channel grid): +2.424 ± 0.255, 16 of 16 wings better.
