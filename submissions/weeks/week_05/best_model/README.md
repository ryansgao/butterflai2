# best_model/ — Ryan Gao's best Scoreboard 1 models

All numbers are on the Week 4 protocol: fingerprint `5e55384fbc54`, 9 leave-one-cycle-out folds, 18 wings,
area-record amplitude, frozen 201 × 241 mesh. Cycles 16, 20 and 22 were never touched. Gains are paired wing by wing
against the champion re-run on the same machine (−29.0468 here; −29.0226 on the director's run).

| model | params | held out | paired vs champion | kind |
|---|---|---|---|---|
| **champion + `r_mu` + `dur_q` + Week 6 history bank, 18 channels** | 49 | **−31.4176** | **+2.371 ± 0.229, 18/18** | conditional: uses the wing's own strictly-past events |
| champion + five one-number knobs | 34 | −29.4255 | +0.379 ± 0.068, 18/18 (selection-corrected +0.284 ± 0.071) | unconditional, the same kind as every Week 4 entry |

Most of the first model's gain is the director's own Week 6 history term. About 31% of it depends on groups that
come back one rotation later; with those pairs masked, it is still +1.646 ± 0.191 on 18/18 wings.

| file | what |
|---|---|
| `DECISION.md` | which model wins and why: the judge's re-runs, the anti-gaming checklist, every rejected variant |
| `hybrid_best_model.py` | the winner, in one file. Run it inside a clone of the course repo (or set `BUTTERFLAI_REPO`). About 10 min on 3 cores. `--no-extras` gives the version with no knob chosen on scored folds (−31.3822) |
| `hybrid_scoreboard1_report_ryan-gao.json` | its report, in the Week 4 report shape, plus 401 × 481 scores, per-wing champion scores, branching ratios and a cycle-19 check |
| `hybrid_README.md` | the model, what the held-out wing contributes, the rotation-lag diagnostic, what was tried and lost |
| `classical_best_model.py` | the unconditional model, in one file: `python classical_best_model.py --repo <clone> [--out DIR]`. About 20–35 min on one core |
| `classical_scoreboard1_report_ryan-gao.json` | its report, plus a `paired_vs_champion` block and the fitted values |
| `classical_README.md` | the five knobs, the forward search, the nested leave-one-cycle-out check, losers |
| `judge_checks.py` | independent checks on the winner, fold 19: future-leak probe, 801 × 961 rescore, 20 simulated cycle-19 wings. Usage: `python judge_checks.py hybrid_best_model.py` with `BUTTERFLAI_REPO` set |

Both scripts copy the Week 4 harness verbatim from `04b_knob_proposals.solution.ipynb` (cells 4–21); the hybrid also
copies the Week 6 history cells from `06_memory.solution.ipynb`. Neither uses random seeds in the fit, and both
reproduce their reports bit for bit from an empty cache.
