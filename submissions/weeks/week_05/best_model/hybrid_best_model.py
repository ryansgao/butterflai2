#!/usr/bin/env python3
"""ButterflAI 2.0 · Week 7/8 best model — hybrid: Week 4 champion (+2 one-parameter extras) + Week 6 history bank.

Scored on the Week 4 Scoreboard 1 protocol (fingerprint 5e55384fbc54): 9 leave-one-cycle-out folds, 18 held-out
wings, area-record amplitude, frozen 201 x 241 mesh, withheld cycles 16/20/22 never touched.

Model, per hemicycle wing h (|lat|, s):
    Lambda_h(|lat|, s) = base_h(|lat|, s) + sum_m beta_m * sum_{j: s_j < s} exp(-(s - s_j)/tau_m) exp(-(lat - lat_j)^2 / 2 ell_m^2)
  base_h  = the director's Week 4 champion (shift=from_amplitude_1p, profile=asymmetric, width=instantaneous,
            gate=tanh_x) with two extra real numbers that are exactly 0 at the champion:
              r_mu  : asymmetry r(mu) = r * exp(q (mu - 15)/15)        (poleward/equatorward flank ratio drifts with the belt)
              dur_q : whole envelope (gamma + gate) stretched in time by (a_h/a_ref)^q   (Waldmeier: strong cycles rise faster)
  history = the director's own Week 6 bank construction (strictly-past parents from the SAME wing only, own hemisphere,
            closed-form compensator, branching ratio capped at 0.95), with the channel set widened to
            tau in {2,5,15,30,60,120} d x ell in {1.5,3,10} deg — chosen on validation cycle 13 ONLY.
  Fitted jointly (block sweeps, `c` re-solved by count matching) on the 16 training wings of each fold, warm-started
  from the in-sample fit exactly as the Week 4 harness does. The held-out wing gets: its own time origin (as every
  Week 4 entry), the fold's amplitude map applied to its area record, and its own strictly-past events.

Needs: a clone of the course repo (github.com/SwRI-IDEA-Lab/butterflai2) for data/ and legacy/; numpy, scipy,
pandas, matplotlib (the course environment). Run from anywhere inside the clone, or set BUTTERFLAI_REPO.
    python hybrid_best_model.py                  # best variant (about 10-20 min on 3 CPU cores)
    python hybrid_best_model.py --no-extras      # champion + history bank only
Writes hybrid_scoreboard1_report_ryan-gao.json next to this file (override with --out).

Parts 1 and 3 are copied from the course's own solution notebooks (04b cells 4-21; 06 Tasks 56-58 and the given
cells around them). The only changes: the path set-up, the wider channel grid, and a return-lag mask used for the
Week 7 diagnostic, which is switched off here (RECUR_MASK = None). Parts 2 and 4 are ours.
"""
import os, sys, random
from pathlib import Path


def _find_repo():
    if os.environ.get("BUTTERFLAI_REPO"):
        return Path(os.environ["BUTTERFLAI_REPO"])
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / "data" / "composite_sunspot_groups_daily_measurements_10_23.csv").exists() and (p / "legacy").is_dir():
            return p
    raise SystemExit("course repo not found: run inside a clone of butterflai2 or set BUTTERFLAI_REPO")


REPO = _find_repo()
DATA = REPO / "data"
DERIVED = Path(os.environ.get("HYBRID_CACHE", str(Path(__file__).resolve().parent / "hybrid_cache")))
DERIVED.mkdir(parents=True, exist_ok=True)
LEGACY = REPO / "legacy"
sys.path.insert(0, str(LEGACY))
SEED = 42
random.seed(SEED)
import numpy as np
np.random.seed(SEED)
import matplotlib
matplotlib.use("Agg")

# =====================================================================================================
# PART 1 — the Week 4 harness (04b_knob_proposals solution, cells 4-21, verbatim)
# =====================================================================================================
# ---- cell 4 ----
# Everything else this notebook needs. Phase A is numpy and scipy; PyTorch arrives in Week 5.
import hashlib
import json
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid, cumulative_trapezoid
from scipy.optimize import minimize, minimize_scalar, least_squares
from scipy.stats import kstest

from butterflAI_model import ButterflAIModel, A_REF

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.titlesize": 11, "figure.titlesize": 12})

# ── Weeks 1 to 3, re-declared. Notebooks are self-contained. ──
CYCLE_MIN, CYCLE_MAX = 12, 23      # analysis span: 24 hemispheric cycles
PEAK_AREA_MIN = 30.0               # MSH — drops pores and the smallest groups
AMP_AREA_MIN = 50.0                # MSH — ButterflAI 1.0's cut for the amplitude series
AMP_WINDOW_DAYS = 365              # 12-month smoothing of the area record
HEMISPHERES = ("north", "south")
ONE_DAY = 1.0 / 365.25             # one day, in years — our time unit everywhere

S_A, S_B = -6.0, 11.0              # the observation window in s, in years. Fixed program-wide.
N_MESH = 4001                      # Week 2's time axis, for anything that needs a fine compensator
S_MESH = np.linspace(S_A, S_B, N_MESH)
WINDOW_YEARS = S_B - S_A

WITHHELD_CYCLES = (16, 20, 22)
DEV_CYCLES = tuple(c for c in range(CYCLE_MIN, CYCLE_MAX + 1) if c not in WITHHELD_CYCLES)

LAM_MAX = 60.0                     # degrees. The latitude domain is |lat| in [0, LAM_MAX].
N_S_2D, N_LAM_2D = 201, 241        # the 2D quadrature mesh, frozen in Week 3 through Scoreboard 1
S_2D = np.linspace(S_A, S_B, N_S_2D)
LAM_2D = np.linspace(0.0, LAM_MAX, N_LAM_2D)
MESH_2D = (S_2D, LAM_2D)
B_CRIT = 1.0                       # the gauge: the belt amplitude is measured in multiples of critical
ALPHA = 1.0                        # the emission exponent, fixed in Week 3
MU_REF = 15.0                      # degrees. The reference latitude that defines s = 0.

CACHE = DERIVED / "scoreboard1"   # its own cache: the student board must not see these
CACHE.mkdir(parents=True, exist_ok=True)

print(f"window s in [{S_A:+.1f}, {S_B:+.1f}] yr · domain |lat| in [0, {LAM_MAX:.0f}] deg · "
      f"mesh {N_S_2D} x {N_LAM_2D} · cache {CACHE}")

# ---- cell 5 ----
# Given: the catalog, the emergence table, the analysis set and the development split.
CATALOG = DATA / "composite_sunspot_groups_daily_measurements_10_23.csv"
daily = pd.read_csv(CATALOG)


def add_time_columns(frame):
    """Add `date` (calendar day) and `t` (decimal year, from the full timestamp)."""
    stamp = pd.to_datetime(dict(
        year=frame["year"], month=frame["month"], day=frame["day"],
        hour=frame["hour"].fillna(12).astype(int),
        minute=frame["minute"].fillna(0).astype(int),
        second=frame["second"].fillna(0).astype(int),
    ))
    day_of_year = (stamp.dt.dayofyear - 1 + stamp.dt.hour / 24.0
                   + stamp.dt.minute / 1440.0 + stamp.dt.second / 86400.0)
    year_length = np.where(stamp.dt.is_leap_year, 366.0, 365.0)
    frame = frame.copy()
    frame["date"] = stamp.dt.normalize()
    frame["t"] = stamp.dt.year + day_of_year / year_length
    return frame


def build_emergence_table(observations):
    """One row per group, at its first observation."""
    ordered = observations.sort_values("t")
    first = ordered.drop_duplicates("uniqueID", keep="first").set_index("uniqueID")
    by_group = ordered.groupby("uniqueID")
    table = pd.DataFrame({
        "t": first["t"],
        "latitude": first["latitude"],
        "longitude": first["longitude"],
        "peak_area": by_group["correctedArea"].max(),
        "cycle": by_group["CYCLE"].first(),
    })
    table = table[table["cycle"].notna()].copy()
    table["cycle"] = table["cycle"].astype(int)
    table["hemisphere"] = np.where(table["latitude"] >= 0, "north", "south")
    table["abs_latitude"] = table["latitude"].abs()
    return table.reset_index()


def apply_analysis_set(table):
    """Keep cycles CYCLE_MIN..CYCLE_MAX above the area cut, and label each hemispheric cycle."""
    keep = (table["cycle"].between(CYCLE_MIN, CYCLE_MAX)
            & (table["peak_area"] > PEAK_AREA_MIN))
    sel = table[keep].copy()
    sel["hemicycle"] = sel["cycle"].astype(str) + sel["hemisphere"].str[0].str.upper()
    return sel.sort_values(["hemicycle", "t"]).reset_index(drop=True)


daily = add_time_columns(daily)
obs = daily[daily["uniqueID"].notna()].copy()

peak_rows = obs.loc[obs.groupby("uniqueID")["correctedArea"].idxmax()]
peak_rows = peak_rows[peak_rows["latitude"].notna() & peak_rows["CYCLE"].notna()]
groups10 = pd.DataFrame({
    "date": peak_rows["date"].to_numpy(),
    "t": peak_rows["t"].to_numpy(),
    "latitude": peak_rows["latitude"].to_numpy(),
    "peak_area": peak_rows["correctedArea"].to_numpy(),
    "cycle": peak_rows["CYCLE"].astype(int).to_numpy(),
})
groups10["hemisphere"] = np.where(groups10["latitude"] >= 0, "north", "south")
shape_table = groups10[groups10["peak_area"] > PEAK_AREA_MIN].copy()

emergences = apply_analysis_set(build_emergence_table(obs))

dev = emergences[emergences["cycle"].isin(DEV_CYCLES)].copy().reset_index(drop=True)
DEV_HEMICYCLES = sorted(dev["hemicycle"].unique(), key=lambda h: (int(h[:-1]), h[-1]))

print(f"development: cycles {DEV_CYCLES} -> {len(DEV_HEMICYCLES)} hemicycles, {len(dev):,} events")
print(f"withheld   : cycles {WITHHELD_CYCLES} -> sealed, and nothing below touches them")

# ---- cell 6 ----
# Given: Week 1's amplitude recipe. One detail is easy to get wrong by a factor of five — the
# contributions come from the groups-at-peak-area table, one row per group, not from daily measurements.
amp_source = shape_table[(shape_table["cycle"] >= CYCLE_MIN)
                         & (shape_table["peak_area"] > AMP_AREA_MIN)]
amp_grid = pd.date_range(amp_source["date"].min(), amp_source["date"].max(), freq="D")

smoothed_area = {}
for hemi in HEMISPHERES:
    per_day = (amp_source[amp_source["hemisphere"] == hemi]
               .groupby("date")["peak_area"].sum()
               .reindex(amp_grid, fill_value=0.0))
    smoothed_area[hemi] = per_day.rolling(AMP_WINDOW_DAYS, center=True,
                                          min_periods=AMP_WINDOW_DAYS // 3).mean()

AREA_AMPLITUDE = {}
for cyc in DEV_CYCLES:
    cycle_dates = shape_table.loc[shape_table["cycle"] == cyc, "date"]
    for hemi in HEMISPHERES:
        series = smoothed_area[hemi]
        inside = series[(series.index >= cycle_dates.min())
                        & (series.index <= cycle_dates.max())].dropna()
        AREA_AMPLITUDE[f"{cyc}{hemi[0].upper()}"] = float(inside.max()) / A_REF

amplitudes = pd.Series(AREA_AMPLITUDE).loc[DEV_HEMICYCLES].rename("A")
print(f"area-record amplitude A: {amplitudes.min():.3f} to {amplitudes.max():.3f}")

# ---- cell 7 ----
# Given: Week 3's clock. This is mandatory — without it there is no `s`.
def t0_crossing(event_t, abs_lat, level=MU_REF, min_events=10, smooth=3):
    """Decimal year at which the smoothed yearly-mean |latitude| falls through `level`. A starting value."""
    frame = pd.DataFrame({"year": np.floor(np.asarray(event_t, dtype=float)).astype(int),
                          "abs_lat": np.asarray(abs_lat, dtype=float)})
    yearly = frame.groupby("year")["abs_lat"].agg(["mean", "count"])
    yearly = yearly[yearly["count"] >= min_events]
    t_mid = yearly.index.to_numpy() + 0.5
    curve = (pd.Series(yearly["mean"].to_numpy())
             .rolling(smooth, center=True, min_periods=1).mean().to_numpy())
    for i in range(len(t_mid) - 1):
        if curve[i] >= level > curve[i + 1]:
            fraction = (curve[i] - level) / (curve[i] - curve[i + 1])
            return float(t_mid[i] + fraction * (t_mid[i + 1] - t_mid[i]))
    return float("nan")


def fit_alignment(event_t, abs_lat, unit_index, t0_start):
    """Pooled drift timescale `mu_b` plus one time shift per hemicycle. This is what defines `s`."""
    unit_index = np.asarray(unit_index, dtype=int)
    t_relative = np.asarray(event_t, dtype=float) - np.asarray(t0_start, dtype=float)[unit_index]
    lat = np.asarray(abs_lat, dtype=float)
    n_units = len(t0_start)

    def residual(p):
        mu_b = np.exp(p[0])
        return MU_REF * np.exp(-(t_relative - p[1:][unit_index]) / mu_b) - lat

    start = np.concatenate([[np.log(8.0)], np.zeros(n_units)])
    out = least_squares(residual, start, method="trf", xtol=1e-12, ftol=1e-12)
    final = residual(out.x)
    variance = float(final @ final) / (len(final) - len(out.x))
    _, singular, vt = np.linalg.svd(out.jac, full_matrices=False)
    errors = np.sqrt(np.diag((vt.T / singular ** 2) @ vt * variance))
    return dict(mu_b=float(np.exp(out.x[0])), mu_b_se=float(errors[0] * np.exp(out.x[0])),
                delta=out.x[1:].copy(), delta_se=errors[1:].copy(),
                resid_rms=float(np.sqrt(np.mean(final ** 2))))


def align_one(event_t, abs_lat, t0_start, mu_b):
    """One hemicycle's shift with `mu_b` frozen — the held-out unit's clock, from its own events only."""
    t_relative = np.asarray(event_t, dtype=float) - t0_start
    lat = np.asarray(abs_lat, dtype=float)

    def residual(p):
        return MU_REF * np.exp(-(t_relative - p[0]) / mu_b) - lat

    return float(least_squares(residual, np.zeros(1), method="trf", xtol=1e-12, ftol=1e-12).x[0])


T0_START = {h: t0_crossing(g["t"].to_numpy(), g["abs_latitude"].to_numpy())
            for h, g in dev.groupby("hemicycle")}

UNIT_OF = {h: j for j, h in enumerate(DEV_HEMICYCLES)}
t0_start_array = np.array([T0_START[h] for h in DEV_HEMICYCLES])
alignment = fit_alignment(dev["t"].to_numpy(), dev["abs_latitude"].to_numpy(),
                          dev["hemicycle"].map(UNIT_OF).to_numpy(), t0_start_array)

T0 = {h: t0_start_array[j] + alignment["delta"][j] for j, h in enumerate(DEV_HEMICYCLES)}
dev["t0"] = dev["hemicycle"].map(T0)
dev["s"] = dev["t"] - dev["t0"]

EVENTS = {h: (g["abs_latitude"].to_numpy(), g["s"].to_numpy()) for h, g in dev.groupby("hemicycle")}
RAW_EVENTS = {h: (g["abs_latitude"].to_numpy(), g["t"].to_numpy()) for h, g in dev.groupby("hemicycle")}
COUNTS = {h: len(EVENTS[h][0]) for h in DEV_HEMICYCLES}
CYCLE_UNITS = {c: [h for h in DEV_HEMICYCLES if int(h[:-1]) == c] for c in DEV_CYCLES}

print(f"shared drift timescale mu_b = {alignment['mu_b']:.3f} +/- {alignment['mu_b_se']:.3f} yr "
      f"(Week 3: 8.024 +/- 0.109)")
print(f"s spans {dev['s'].min():+.3f} to {dev['s'].max():+.3f} · events per hemicycle "
      f"{min(COUNTS.values())} to {max(COUNTS.values())}")

# ---- cell 8 ----
# Given: the loss, unchanged all program long, and Week 2's time-rescaling machinery.
def softplus(x):
    with np.errstate(invalid="ignore"):
        return np.logaddexp(0.0, np.asarray(x, dtype=float))


def integrate_2d(values, mesh=MESH_2D):
    """Double trapezoid integral of `values`, laid out as (latitude, time), over the mesh."""
    s_mesh, lam_mesh = mesh
    return float(trapezoid(trapezoid(values, lam_mesh, axis=0), s_mesh))


def log_likelihood_2d(event_lat, event_s, intensity_fn, mesh=MESH_2D):
    """log L = sum_i log Lambda(|lat_i|, s_i) - double integral of Lambda over the mesh."""
    s_mesh, lam_mesh = mesh
    at_events = np.asarray(intensity_fn(np.asarray(event_lat, dtype=float),
                                        np.asarray(event_s, dtype=float)), dtype=float)
    if not np.all(np.isfinite(at_events)) or np.any(at_events <= 0.0):
        return -np.inf
    on_mesh = intensity_fn(lam_mesh[:, None], s_mesh[None, :])
    total = float(np.sum(np.log(at_events)) - integrate_2d(on_mesh, mesh))
    return total if np.isfinite(total) else -np.inf


def rescaled_gaps(event_s, rate_fn, rng=None, s_mesh=S_MESH):
    """Week 2's rescaled inter-event gaps. Under a correct rate they are iid Exp(1).

    `rng` breaks the catalog's whole-day ties by jittering each event inside its own day. The tie policy
    is stated rather than silently applied, and every model this week gets the identical jitter draw.
    """
    event_s = np.sort(np.asarray(event_s, dtype=float))
    if rng is not None:
        event_s = np.sort(event_s + rng.uniform(0.0, ONE_DAY, len(event_s)))
    rate_on_mesh = np.asarray(rate_fn(s_mesh), dtype=float)
    compensator = np.concatenate([[0.0], cumulative_trapezoid(rate_on_mesh, s_mesh)])
    return np.diff(np.concatenate([[0.0], np.interp(event_s, s_mesh, compensator)]))


def ks_vs_exp1(gaps):
    """Largest absolute gap between the empirical CDF of `gaps` and the Exp(1) CDF."""
    sorted_gaps = np.sort(np.asarray(gaps, dtype=float))
    n = len(sorted_gaps)
    model_cdf = 1.0 - np.exp(-sorted_gaps)
    above = np.arange(1, n + 1) / n - model_cdf
    below = model_cdf - np.arange(0, n) / n
    return float(np.max(np.maximum(above, below)))


model_10 = ButterflAIModel()
print("carried forward: log_likelihood_2d · integrate_2d · softplus · rescaled_gaps · ks_vs_exp1")

# ---- cell 9 ----
# Given: the bookkeeping that lets every library declare its own parameters.
#
# A fitted parameter that must stay positive is optimized as its logarithm; a shape parameter that must
# exceed 1 is optimized as log(k - 1), exactly as in Weeks 2 and 3; anything that may take either sign is
# optimized directly. Each library entry names the transform for each of its parameters, and the fitter
# reads it off rather than knowing anything about the model.
LEVELS = {1: "shape", 2: "pooling", 3: "width", 4: "emission", 5: "the stage you turn into a knob"}


def to_nat(z, kind):
    """Unconstrained real -> the parameter the model uses."""
    if kind == "log":
        return float(np.exp(z))
    if kind == "logm1":
        return 1.0 + float(np.exp(z))
    return float(z)


def to_unc(v, kind):
    """The parameter the model uses -> an unconstrained real."""
    if kind == "log":
        return float(np.log(v))
    if kind == "logm1":
        return float(np.log(max(v - 1.0, 1e-6)))
    return float(v)


print("transforms: log (positive) · logm1 (greater than one) · real (either sign)")

# ---- cell 10 ----
def _gamma(x, p):
    """Week 3's profile: a gamma shape with its onset at the window start, peak at (k-1)*theta."""
    k, theta = p
    peak = (k - 1.0) * theta
    live = x > 0.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return np.where(live, (np.where(live, x, 1.0) / peak) ** (k - 1.0)
                        * np.exp(-(x - peak) / theta), 0.0)


def _lognormal(x, p):
    """A profile that is Gaussian in log time: a sharper rise and a longer tail than a gamma."""
    x_p, sigma = p
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x > 0.0, np.exp(-(np.log(np.where(x > 0.0, x, 1.0)) - np.log(x_p)) ** 2
                                        / (2.0 * sigma ** 2)), 0.0)


def _weibull(x, p):
    """A Weibull profile: the onset is a power of time and the decay is a stretched exponential."""
    k, lam = p
    x_p = lam * ((k - 1.0) / k) ** (1.0 / k)
    live = x > 0.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return np.where(live, (np.where(live, x, 1.0) / x_p) ** (k - 1.0)
                        * np.exp(-((np.where(live, x, 1.0) / lam) ** k - (x_p / lam) ** k)), 0.0)


def _two_sided(x, p):
    """Two Gaussian half-profiles joined at the peak: growth and collapse get their own timescales."""
    x_p, s_rise, s_fall = p
    sigma = np.where(x < x_p, s_rise, s_fall)
    return np.where(x >= 0.0, np.exp(-(x - x_p) ** 2 / (2.0 * sigma ** 2)), 0.0)


def _gaussian(x, p):
    """A symmetric Gaussian in time. A control: wings are not symmetric, so this one should lose."""
    x_p, sigma = p
    return np.where(x >= 0.0, np.exp(-(x - x_p) ** 2 / (2.0 * sigma ** 2)), 0.0)


SHAPES = {
    "gamma":     dict(fn=_gamma,     transform=("logm1", "log"),       start=(6.0, 0.9),
                      names=("k", "theta"), rise=0),
    "lognormal": dict(fn=_lognormal, transform=("log", "log"),         start=(5.0, 0.55),
                      names=("x_p", "sigma"), rise=1),
    "weibull":   dict(fn=_weibull,   transform=("logm1", "log"),       start=(2.2, 6.5),
                      names=("k", "lambda"), rise=0),
    "two_sided": dict(fn=_two_sided, transform=("log", "log", "log"),  start=(5.3, 1.8, 2.6),
                      names=("x_p", "sigma_rise", "sigma_fall"), rise=1),
    "gaussian":  dict(fn=_gaussian,  transform=("log", "log"),         start=(5.3, 2.2),
                      names=("x_p", "sigma"), rise=1),
}


def draw_shape(ax, name, params=None, **style):
    """Draw one family's profile against s on the axis given. A later cell composes several of these."""
    entry = SHAPES[name]
    s_axis = np.linspace(S_A, S_B, 600)
    ax.plot(s_axis, entry["fn"](s_axis - S_A, params or entry["start"]), **style)
    ax.set_xlim(S_A, S_B)
    ax.set_xlabel("s [yr]")
    ax.set_ylabel("g(s)  [peak 1]")

# ---- cell 11 ----
POOLINGS = {
    "shared":     dict(assign=lambda n, rise: ["shared"] * n,
                       note="Week 3: one shape for all 18 wings"),
    "hemisphere": dict(assign=lambda n, rise: ["hemi"] * n,
                       note="one shape per hemisphere, nine wings each"),
    "wing_rise":  dict(assign=lambda n, rise: ["wing" if i == rise else "shared" for i in range(n)],
                       note="the rise is per wing, everything else shared"),
    "wing_all":   dict(assign=lambda n, rise: ["wing"] * n,
                       note="every shape parameter per wing — a bound, not a prediction"),
}


def is_conditional(assignment):
    """True if a held-out wing would have to supply one of its own shape parameters to be scored."""
    return "wing" in assignment


def draw_envelope(ax, event_s, width=0.5, **style):
    """One wing's event-time histogram, normalized to peak 1 so that wings of any size compare."""
    counts, edges = np.histogram(np.asarray(event_s, dtype=float),
                                 bins=np.arange(S_A, S_B + width, width))
    ax.plot(0.5 * (edges[1:] + edges[:-1]), counts / counts.max(), **style)
    ax.set_xlim(S_A, S_B)
    ax.set_xlabel("s [yr]")
    ax.set_ylabel("events per 6 months  [peak 1]")

# ---- cell 12 ----
def _w_constant(mu, a_hc, p, a_ref):
    """Week 3's reference: one width everywhere."""
    return p[0]


def _w_amplitude(mu, a_hc, p, a_ref):
    """The belt is wider in stronger cycles."""
    return p[0] * (a_hc / a_ref) ** p[1]


def _w_latitude(mu, a_hc, p, a_ref):
    """The belt is wider further from the equator, which is 1.0's sigma(mu) with one slope."""
    with np.errstate(invalid="ignore"):
        w = p[0] + p[1] * np.asarray(mu, dtype=float)
    return np.where(w > 0.05, w, np.nan)


def _w_piecewise(mu, a_hc, p, a_ref):
    """1.0's sigma(mu) in full: one slope equatorward of the knee, another poleward, continuous at it."""
    mu = np.asarray(mu, dtype=float)
    w_knee = p[0] + p[1] * MU_REF
    with np.errstate(invalid="ignore"):
        w = np.where(mu <= MU_REF, p[0] + p[1] * mu, w_knee + p[2] * (mu - MU_REF))
    return np.where(w > 0.05, w, np.nan)


def _w_combo(mu, a_hc, p, a_ref):
    """Both mechanisms at once: a power law in amplitude plus a linear term in latitude."""
    with np.errstate(invalid="ignore"):
        w = p[0] * (a_hc / a_ref) ** p[1] + p[2] * np.asarray(mu, dtype=float)
    return np.where(w > 0.05, w, np.nan)


WIDTHS = {
    "constant":  dict(fn=_w_constant,  transform=("log",),                start=(6.5,),
                      names=("w0",)),
    "amplitude": dict(fn=_w_amplitude, transform=("log", "real"),         start=(6.1, 0.49),
                      names=("w0", "p")),
    "latitude":  dict(fn=_w_latitude,  transform=("log", "real"),         start=(4.8, 0.11),
                      names=("w0", "w1")),
    "piecewise": dict(fn=_w_piecewise, transform=("log", "real", "real"), start=(4.8, 0.11, 0.11),
                      names=("w0", "w1_eq", "w1_pole")),
    "combo":     dict(fn=_w_combo,     transform=("log", "real", "real"), start=(6.0, 0.45, 0.04),
                      names=("w0", "p", "w1")),
}


def draw_width(ax, name, a_hc=2.0e4, a_ref=2.0e4, params=None, **style):
    """Draw one width rule against the belt's latitude, on the axis given."""
    entry = WIDTHS[name]
    mu_axis = np.linspace(0.5, 36.0, 200)
    width = entry["fn"](mu_axis, a_hc, params or entry["start"], a_ref)
    ax.plot(mu_axis, np.broadcast_to(np.asarray(width, dtype=float), mu_axis.shape), **style)
    ax.set_xlabel(r"belt latitude $\mu$ [deg]")
    ax.set_ylabel("belt width w [deg]")

# ---- cell 13 ----
EMISSIONS = {
    "threshold": dict(fn=lambda field, c: c * softplus(field - B_CRIT) ** ALPHA,
                      sup=lambda a_hc, c: c * softplus(a_hc - B_CRIT) ** ALPHA,
                      transform=(), start=(), names=()),
    "direct":    dict(fn=lambda field, c: c * np.clip(field, 0.0, None),
                      sup=lambda a_hc, c: c * a_hc,
                      transform=(), start=(), names=()),
}


def draw_surface(ax, intensity_fn, title, events=None, mesh=MESH_2D):
    """The intensity surface itself: Lambda over latitude and time, with its events if you have them."""
    s_mesh, lam_mesh = mesh
    surface = intensity_fn(lam_mesh[:, None], s_mesh[None, :])
    drawn = ax.pcolormesh(s_mesh, lam_mesh, surface, cmap="magma", shading="auto")
    if events is not None:
        ax.scatter(events[1], events[0], s=2.6, c="white", alpha=0.45, linewidths=0)
    ax.set_xlim(s_mesh[0], s_mesh[-1])
    ax.set_ylim(lam_mesh[0], lam_mesh[-1])
    ax.set_xlabel("s [yr]")
    ax.set_ylabel(r"$|\lambda|$ [deg]")
    ax.set_title(title, fontsize=10)
    ax.grid(False)
    return drawn

# ---- cell 14 ----
# Given: the three stages that ship with one value each. Each is a complete, working piece of the model —
# and each is a stage you could turn into a knob in Task 36 by adding a second value beside it.
#
# `profile` is the shape of the belt across latitude. `gate` is a multiplicative factor on the field,
# which is where something like 1.0's hard cutoff at low latitude would live. Neither has any fitted
# parameter as shipped, so the baseline model is exactly Week 3's.
def _p_gaussian(offset, w, p):
    """The belt is Gaussian across latitude: `offset` is |lat| - mu(s) and `w` is the belt width."""
    with np.errstate(invalid="ignore"):
        return np.exp(-offset ** 2 / (2.0 * np.asarray(w, dtype=float) ** 2))


PROFILES = {
    "gaussian": dict(fn=_p_gaussian, transform=(), start=(), names=()),
}


def _g_none(mu, s, a_hc, p, x=None):
    """No gate: the field is whatever the belt says it is, everywhere in the domain."""
    return 1.0


def _g_tanh_mu(mu, s, a_hc, p, x=None):
    """cheryl6666's knob (Week 04 submission): a soft cutoff pinned to the belt's latitude.

    Because `mu(s)` is shared across wings, this is a cutoff at one fixed instant in `s` for every wing,
    weak or strong. Bounded in [0, 1], so the analytic supremum is untouched.
    """
    lat_cut, steepness = float(p[0]), float(p[1])
    return np.clip(0.5 * (1.0 + np.tanh((np.asarray(mu, dtype=float) - lat_cut) / steepness)), 0.0, 1.0)


def _g_tanh_x(mu, s, a_hc, p, x=None):
    """The same cutoff pinned to envelope time instead, so it rides the amplitude-driven shift.

    `x = s - tau_h - S_A` and `tau_h` is already a function of the wing's amplitude, so the cutoff moves
    with amplitude at no extra parameter. Weak wings run long and are cut late; strong wings are cut early.
    """
    x_cut, steepness = float(p[0]), float(p[1])
    return np.clip(0.5 * (1.0 + np.tanh((x_cut - np.asarray(x, dtype=float)) / steepness)), 0.0, 1.0)


GATES = {
    "none": dict(fn=_g_none, transform=(), start=(), names=()),
}


def _d_exponential(s, p):
    """Week 3's drift track: the belt's centre falls exponentially towards the equator."""
    return p[0] * np.exp(-np.asarray(s, dtype=float) / p[1])


DRIFTS = {
    "exponential": dict(fn=_d_exponential, transform=("log", "log"), start=(14.6, 7.2),
                        names=("mu_a", "mu_b")),
}

# ── the catalog, and the specs you build out of it ──
# ── the proposal's additions: one new stage, two new values, one new prediction rule ──
def _shift_none(a_hc, a_ref, p):
    """No shift: the envelope sits where the shared profile puts it, as in the shipped model."""
    return 0.0


def _shift_from_amplitude(a_hc, a_ref, p):
    """The envelope is translated in time by an amount set by how strong the wing is."""
    return p[0] + p[1] * np.log(a_hc / a_ref)


def _shift_from_amplitude_1p(a_hc, a_ref, p):
    """The same translation with the constant dropped: only the amplitude term is left.

    Added after the search closed. `c0` is a free constant offset of the envelope in time, which is the
    same direction in model space as the gamma's own peak at `(k - 1) * theta` — so the two are only
    weakly separable and `c0` may be buying nothing. Section 6b measures that rather than assuming it.
    """
    return p[0] * np.log(a_hc / a_ref)


SHIFTS = {
    "none":              dict(fn=_shift_none, transform=(), start=(), names=()),
    "from_amplitude":    dict(fn=_shift_from_amplitude, transform=("real", "real"),
                              start=(0.0, 0.0), names=("c0", "c1")),
    # both forms stay, the way `tanh_mu` and `tanh_x` both stay: a knob that replaces another is only
    # worth believing while you can still see the one it replaced.
    "from_amplitude_1p": dict(fn=_shift_from_amplitude_1p, transform=("real",),
                              start=(0.0,), names=("c1",)),
}


def _p_asymmetric(offset, w, p):
    """A latitude profile with different widths on the two flanks. At r = 1 it is the Gaussian."""
    sigma = np.where(np.asarray(offset, dtype=float) > 0.0, np.asarray(w, dtype=float) * p[0],
                     np.asarray(w, dtype=float))
    with np.errstate(invalid="ignore"):
        return np.exp(-np.asarray(offset, dtype=float) ** 2 / (2.0 * sigma ** 2))


PROFILES["asymmetric"] = dict(fn=_p_asymmetric, transform=("log",), start=(1.3,), names=("r",))

# the instantaneous width is the amplitude rule applied to a_hc*g(s) rather than to a_hc: same
# functional form, different argument. The resolver reads the `instantaneous` flag and supplies it.
WIDTHS["instantaneous"] = dict(fn=_w_amplitude, transform=("log", "real"), start=(6.1, 0.30),
                               names=("w0", "p"), instantaneous=True)

# `both_hemispheres` is measured in §5 and never adopted: decision #8 decouples the hemispheres, so
# nothing that produces one wing may read the other's record, however observable that record is. It stays
# in the catalog because the decision is costed against this measurement, not against an assumption.
# Two pinnings of the same late-time cutoff. `tanh_mu` is cheryl6666's Week 04 knob as submitted;
# `tanh_x` is it re-pinned to envelope time. Registering both lets the search decide which is right
# rather than assuming, and keeps the comparison in the record.
GATES["tanh_mu"] = dict(fn=_g_tanh_mu, transform=("log", "log"), start=(3.0, 1.5),
                        names=("lat_cut", "steepness"))
GATES["tanh_x"] = dict(fn=_g_tanh_x, transform=("log", "log"), start=(13.0, 0.85),
                       names=("x_cut", "steepness"))

AMPLITUDE_MAPS = {
    "logA":             dict(partner=False),
    "both_hemispheres": dict(partner=True),   # measured in section 5, never adopted — see RULED_OUT
}

# Knob values this notebook may measure but may not ship. Decision #8 decouples the hemispheres:
# nothing that produces one wing may read the other's record, however observable that record is. The
# decision is costed against the measurement in section 5, which is why the value stays in the catalog.
RULED_OUT = {("amplitude_map", "both_hemispheres")}

STAGE_ORDER = ("shape", "shift", "drift", "profile", "width", "gate", "emission")
KNOB_REGISTRY = {"shape": SHAPES, "pooling": POOLINGS, "shift": SHIFTS, "drift": DRIFTS,
                 "profile": PROFILES, "width": WIDTHS, "gate": GATES, "emission": EMISSIONS,
                 "amplitude_map": AMPLITUDE_MAPS}
BASELINE_SPEC = dict(shape="gamma", pooling="shared", shift="none", drift="exponential",
                     profile="gaussian", width="constant", gate="none", emission="threshold",
                     amplitude_map="logA")


def add_knob_value(stage, name, entry):
    """Add a value to a stage, which is how a stage becomes a knob. Refuses to overwrite a shipped value."""
    if stage not in KNOB_REGISTRY:
        raise ValueError(f"no stage called '{stage}' — the stages are {sorted(KNOB_REGISTRY)}")
    if name in KNOB_REGISTRY[stage]:
        raise ValueError(f"'{stage}' already has a value called '{name}' — this catalog already controls "
                         "that, so it would not be a new knob")
    KNOB_REGISTRY[stage][name] = entry


def spec_of(**knobs):
    """A spec is the baseline with the knobs you name changed. Rejects a stage or value that is not there."""
    spec = dict(BASELINE_SPEC)
    for stage, value in knobs.items():
        if stage not in KNOB_REGISTRY:
            raise ValueError(f"no stage called '{stage}'")
        if value not in KNOB_REGISTRY[stage]:
            raise ValueError(f"stage '{stage}' has no value '{value}'")
        spec[stage] = value
    return spec


def n_changed(spec):
    """How many knobs this spec moves away from the baseline. One means it is an ablation."""
    return sum(1 for stage in spec if stage in BASELINE_SPEC and spec[stage] != BASELINE_SPEC[stage])


def variant_name(spec):
    """A filesystem-safe name generated from the spec: only the knobs that differ from the baseline."""
    changed = [f"{stage}-{spec[stage]}" for stage in sorted(spec)
               if stage in BASELINE_SPEC and spec[stage] != BASELINE_SPEC[stage]]
    return "baseline" if not changed else "__".join(changed)


def one_knob_menu():
    """Every spec that differs from the baseline in exactly one knob: the ablations, and nothing else."""
    out = [dict(BASELINE_SPEC)]
    for stage, values in KNOB_REGISTRY.items():
        for value in values:
            if value != BASELINE_SPEC[stage]:
                out.append(spec_of(**{stage: value}))
    return out


def grid_size():
    """How many specs the whole catalog can express, including the ones nobody should run."""
    total = 1
    for values in KNOB_REGISTRY.values():
        total *= len(values)
    return total


print(f"catalog: " + " · ".join(f"{s} {len(v)}" for s, v in KNOB_REGISTRY.items()))
print(f"one-knob ablations: {len(one_knob_menu())} specs · the whole grid: {grid_size()} specs")
print(f"baseline is {variant_name(BASELINE_SPEC)} and n_changed = {n_changed(BASELINE_SPEC)}")

# ---- cell 15 ----
# Given: the resolver. `Model` turns a spec into the one thing the fitter wants — a function of latitude
# and time — and it does it entirely by looking values up in the libraries. There is not one `if` in here
# that asks which variant is running, which is the property that lets a knob you invent in Task 36 work
# without anybody editing this cell.
#
# It also works out the parameter layout: the unconstrained vector holds the shape parameters the pooling
# plan leaves shared (twice over for a per-hemisphere plan), then every other stage's parameters in a fixed
# order. Anything the plan assigns per wing travels with that wing instead.
class Model:
    """Everything the fitter needs, assembled from a spec. The fitter never looks at the spec."""

    def __init__(self, spec):
        self.spec = dict(spec)
        # `.get` so that a spec cached before a stage existed still resolves to the old model
        self.stage = {name: KNOB_REGISTRY[name][spec.get(name, BASELINE_SPEC[name])]
                      for name in STAGE_ORDER}
        self.shape = self.stage["shape"]
        self.assign = POOLINGS[spec.get("pooling", BASELINE_SPEC["pooling"])]["assign"](len(self.shape["start"]), self.shape["rise"])
        self.n_shape = len(self.shape["start"])
        self.wing_idx = [i for i, how in enumerate(self.assign) if how == "wing"]
        self.conditional = is_conditional(self.assign)

        self.slots, cursor = [], 0
        for i, how in enumerate(self.assign):
            if how == "shared":
                self.slots.append((i, "shared", cursor)); cursor += 1
            elif how == "hemi":
                self.slots.append((i, "hemi", cursor)); cursor += 2
        self.at = {}
        for name in STAGE_ORDER[1:]:
            self.at[name] = cursor
            cursor += len(self.stage[name]["start"])
        self.n_q = cursor
        # every fitted number: the shared vector, one amplitude per wing, any per-wing shape parameter, c
        self.n_params = self.n_q + (len(self.wing_idx) + 1) * 18 + 1

    def start_q(self):
        q = np.zeros(self.n_q)
        for i, how, at in self.slots:
            z = to_unc(self.shape["start"][i], self.shape["transform"][i])
            q[at] = z
            if how == "hemi":
                q[at + 1] = z
        for name in STAGE_ORDER[1:]:
            entry = self.stage[name]
            for j, v in enumerate(entry["start"]):
                q[self.at[name] + j] = to_unc(v, entry["transform"][j])
        return q

    def start_wing(self):
        return np.array([to_unc(self.shape["start"][i], self.shape["transform"][i])
                         for i in self.wing_idx])

    def unpack(self, q, c=1.0, a_ref=1.0):
        """Unconstrained vector -> the natural parameters, grouped by stage."""
        shape_shared = {}
        for i, how, at in self.slots:
            kind = self.shape["transform"][i]
            shape_shared[i] = (to_nat(q[at], kind) if how == "shared"
                               else (to_nat(q[at], kind), to_nat(q[at + 1], kind)))
        stages = {name: [to_nat(q[self.at[name] + j], self.stage[name]["transform"][j])
                         for j in range(len(self.stage[name]["start"]))]
                  for name in STAGE_ORDER[1:]}
        return dict(shape_shared=shape_shared, stages=stages, c=c, a_ref=a_ref)

    def shape_params(self, shared, label, wing_z=None):
        """One hemicycle's full shape vector, assembled from the shared, hemispheric and per-wing pieces."""
        out = [None] * self.n_shape
        for i, how, _ in self.slots:
            out[i] = (shared["shape_shared"][i] if how == "shared"
                      else shared["shape_shared"][i][0 if label[-1] == "N" else 1])
        for j, i in enumerate(self.wing_idx):
            out[i] = to_nat(wing_z[j], self.shape["transform"][i])
        return out

    def intensity(self, label, a_hc, shared, wing_z=None):
        """Assemble Lambda(|lat|, s) for one hemicycle. Every stage is a lookup, never an if-statement."""
        shape_p = self.shape_params(shared, label, wing_z)
        p, c, a_ref = shared["stages"], shared["c"], shared["a_ref"]
        shape_fn = self.shape["fn"]
        drift_fn, profile_fn = self.stage["drift"]["fn"], self.stage["profile"]["fn"]
        width_fn, gate_fn = self.stage["width"]["fn"], self.stage["gate"]["fn"]
        emit, shift_fn = self.stage["emission"]["fn"], self.stage["shift"]["fn"]
        instantaneous = bool(self.stage["width"].get("instantaneous"))
        tau = shift_fn(a_hc, a_ref, p["shift"])

        def intensity_fn(abs_lat, s):
            s = np.asarray(s, dtype=float)
            g = shape_fn(s - tau - S_A, shape_p)
            mu = drift_fn(s, p["drift"])
            # a width rule may be handed the instantaneous field a_hc*g(s) instead of the wing's peak
            # a_hc. Clip it: the field goes to zero at the window edges and a zero width divides by zero.
            w = width_fn(mu, np.clip(a_hc * g, a_ref * 1e-4, None) if instantaneous else a_hc,
                         p["width"], a_ref)
            offset = np.asarray(abs_lat, dtype=float) - mu
            # a gate may pin itself to the belt's latitude `mu`, or to envelope time `x`, which already
            # rides the amplitude-driven shift. Both are handed over; a gate uses whichever it needs.
            field = (a_hc * g * profile_fn(offset, w, p["profile"])
                     * gate_fn(mu, s, a_hc, p["gate"], s - tau - S_A))
            return emit(field, c)

        return intensity_fn

    def sup(self, a_hc, shared):
        """The exact supremum of Lambda: at the peak of g, on the drift track, where the profile is 1."""
        return self.stage["emission"]["sup"](a_hc, shared["c"])


print("resolver ready · the baseline resolves to", Model(BASELINE_SPEC).n_q, "shared parameters")

# ---- cell 16 ----
# Given: the pooled fit, generalized from Week 3's. It is the same block-coordinate loop — shared shape,
# then each wing's own parameters, then the closed-form `c` — with three changes, all forced by the catalog:
#
#   1. the shared block is whatever the resolver says it is, rather than Week 3's fixed six numbers;
#   2. a wing's own fit may now carry a shape parameter beside its amplitude, so the one-dimensional
#      bounded search becomes a small Nelder-Mead whenever the pooling plan frees one;
#   3. `a_ref` is recomputed from the wings being fitted, which is what makes the width rules honest
#      inside a fold.
#
# `c` still has its closed form, `c = n_total / ∫∫Λ` at `c` = 1, so it is never handed to an optimizer, and
# the fitted model still predicts the pooled total count exactly.
AMPLITUDE_BRACKET = (np.log(1.05), np.log(1.0e7))


def fit_per_wing(event_lat, event_s, label, a_hc, wing_z, model, shared, mesh=MESH_2D):
    """One hemicycle's own parameters: its amplitude, plus any shape parameter the plan frees per wing."""
    def nll(vector):
        value = log_likelihood_2d(event_lat, event_s,
                                  model.intensity(label, float(np.exp(vector[0])), shared, vector[1:]),
                                  mesh)
        return -value if np.isfinite(value) else 1e12

    if not model.wing_idx:
        out = minimize_scalar(lambda z: nll(np.array([z])), bounds=AMPLITUDE_BRACKET,
                              method="bounded", options=dict(xatol=1e-4))
        return float(np.exp(out.x)), np.array([])
    out = minimize(nll, np.concatenate([[np.log(a_hc)], wing_z]), method="Nelder-Mead",
                   options=dict(maxiter=250, maxfev=250, xatol=1e-4, fatol=1e-4))
    return float(np.exp(out.x[0])), out.x[1:]


def fit_pooled_v2(events, labels, model, q_start=None, amp_start=None, wing_start=None,
                  sweeps=3, mesh=MESH_2D):
    """Alternate: shared block -> per-wing block -> closed-form c. Week 3's fitter, over any spec."""
    labels = list(labels)
    n_total = sum(len(events[h][0]) for h in labels)
    q = model.start_q() if q_start is None else np.array(q_start, dtype=float)
    amps = {h: 2.0e4 for h in labels} if amp_start is None else {h: amp_start[h] for h in labels}
    wing = ({h: model.start_wing() for h in labels} if wing_start is None
            else {h: np.array(wing_start[h], dtype=float) for h in labels})
    lam_col, s_row = mesh[1][:, None], mesh[0][None, :]

    def geometric_mean(values):
        return float(np.exp(np.mean(np.log(list(values)))))

    def solve_c(q, amps, wing, a_ref):
        unit = model.unpack(q, 1.0, a_ref)
        total = sum(integrate_2d(model.intensity(h, amps[h], unit, wing[h])(lam_col, s_row), mesh)
                    for h in labels)
        return n_total / total if total > 0 else np.inf

    def shape_nll(q_try, amps, wing, c, a_ref):
        shared = model.unpack(q_try, c, a_ref)
        total = 0.0
        for h in labels:
            value = log_likelihood_2d(*events[h], model.intensity(h, amps[h], shared, wing[h]), mesh)
            if not np.isfinite(value):
                return 1e12
            total += value
        return -total

    a_ref = geometric_mean(amps.values())
    c = solve_c(q, amps, wing, a_ref)
    for _ in range(sweeps):
        q = minimize(shape_nll, q, args=(amps, wing, c, a_ref), method="L-BFGS-B",
                     options=dict(maxiter=300)).x
        shared = model.unpack(q, c, a_ref)
        for h in labels:
            amps[h], wing[h] = fit_per_wing(*events[h], h, amps[h], wing[h], model, shared, mesh)
        a_ref = geometric_mean(amps.values())
        c = solve_c(q, amps, wing, a_ref)
    return dict(q=q, shared=model.unpack(q, c, a_ref), amplitudes=amps, wing=wing, labels=labels,
                nll=shape_nll(q, amps, wing, c, a_ref), a_ref=a_ref)


# The reference fit, which every ablation is compared against and every fold warm-starts from.
started = time.time()
BASE_FIT = fit_pooled_v2(EVENTS, DEV_HEMICYCLES, Model(BASELINE_SPEC), sweeps=3)
# Sign convention, which is Week 3's: `nll` is the negative log-likelihood, so a *more negative* score
# per hemicycle-year is a better fit. Lower is better everywhere in this notebook.
print(f"baseline refitted in {time.time() - started:.1f} s · "
      f"{BASE_FIT['nll'] / (len(DEV_HEMICYCLES) * WINDOW_YEARS):.4f} nats per hemicycle-year in sample")
print("Week 3 reported -26.598 for the same model, so the generalized fitter reproduces it.")

# ---- cell 17 ----
def _d_linear(s, p):
    """The belt drifts at a constant rate, reaching the equator at s = mu_zero."""
    return np.clip(p[0] * (1.0 - np.asarray(s, dtype=float) / p[1]), 1e-3, None)


def _d_hyperbolic(s, p):
    """The belt's drift decelerates more slowly than an exponential: a power-law approach to the equator."""
    return np.clip(p[0] / (1.0 + np.asarray(s, dtype=float) / p[1]), 1e-3, None)


add_knob_value("drift", "linear",
               dict(fn=_d_linear, transform=("log", "log"), start=(14.6, 14.0),
                    names=("mu_a", "mu_zero")))
add_knob_value("drift", "hyperbolic",
               dict(fn=_d_hyperbolic, transform=("log", "log"), start=(14.6, 9.0),
                    names=("mu_a", "mu_b")))

MY_KNOB = dict(stage="drift", values=("linear", "hyperbolic"), default="exponential",
               question="does the belt's equatorward drift decelerate exponentially, or some other way?",
               expected="no gain: 1.0 fitted an exponential and Week 3's residual rms was already 6.1 deg")

# ---- cell 18 ----
# Given: the fingerprint, and the three pieces the fold loop needs.
AMPLITUDE_SOURCES = ("area record", "own events")
HEADLINE = AMPLITUDE_SOURCES[0]


def protocol_fingerprint():
    """Everything a score depends on besides the model. Two rows are comparable only if these agree."""
    recipe = dict(mesh=[N_S_2D, N_LAM_2D], domain=[0.0, LAM_MAX], window=[S_A, S_B],
                  folds=list(DEV_CYCLES), withheld=list(WITHHELD_CYCLES),
                  analysis_set=[CYCLE_MIN, CYCLE_MAX, PEAK_AREA_MIN],
                  gauge=[B_CRIT, ALPHA, MU_REF], headline_amplitude=HEADLINE)
    text = json.dumps(recipe, sort_keys=True)
    return dict(recipe=recipe, digest=hashlib.sha1(text.encode()).hexdigest()[:12])


def fit_wing_only(event_lat, event_s, label, a_hc, wing_z, model, shared, mesh=MESH_2D):
    """Fit only the per-wing shape parameters, with the amplitude held fixed. Empty for a shared plan."""
    if not model.wing_idx:
        return np.array([])

    def nll(vector):
        value = log_likelihood_2d(event_lat, event_s, model.intensity(label, a_hc, shared, vector), mesh)
        return -value if np.isfinite(value) else 1e12

    return minimize(nll, wing_z, method="Nelder-Mead",
                    options=dict(maxiter=300, maxfev=300, xatol=1e-4, fatol=1e-4)).x


def time_marginal(intensity_fn, s_values=S_MESH, lam_mesh=LAM_2D):
    """The marginal intensity: lambda(s) = integral over latitude of Lambda(|lat|, s), events per year."""
    surface = intensity_fn(lam_mesh[:, None], np.asarray(s_values, dtype=float)[None, :])
    return trapezoid(surface, lam_mesh, axis=0)


print("fingerprint", protocol_fingerprint()["digest"], "·", protocol_fingerprint()["recipe"])

# ---- cell 19 ----
# Given: the fold loop. One row per held-out hemicycle, scored two ways, with both metrics each way.
def partner_of(label):
    """The other hemisphere of the same cycle. Used only to cost the map decision #8 rules out."""
    return label[:-1] + ("S" if label.endswith("N") else "N")


def amplitude_design(labels, area_amplitude, kind):
    """The regressors a held-out wing's size is predicted from. Area records only, either way."""
    columns = [np.ones(len(labels)), np.log([area_amplitude[h] for h in labels])]
    if AMPLITUDE_MAPS[kind]["partner"]:
        columns.append(np.log([area_amplitude[partner_of(h)] for h in labels]))
    return np.column_stack(columns)


def fit_amplitude_map(train, area_amplitude, amplitudes, kind):
    design = amplitude_design(train, area_amplitude, kind)
    target = np.log([amplitudes[h] for h in train])
    return np.linalg.lstsq(design, target, rcond=None)[0]


def loco_v2(raw_events, cycle_units, t0_start, area_amplitude, model, labels,
            q_start=None, amp_start=None, sweeps=2, mesh=MESH_2D, verbose=False,
            amplitude_map="logA"):
    """Fit on every cycle but one, score the one left out. Returns the rows and each fold's parameters."""
    rows, fold_params = [], {}
    order = {h: j for j, h in enumerate(labels)}
    for held_out in sorted(cycle_units):
        train = [h for c in sorted(cycle_units) if c != held_out for h in cycle_units[c]]

        # 1 · the clock, on the training hemicycles only
        t0_train = np.array([t0_start[h] for h in train])
        index = np.concatenate([np.full(len(raw_events[h][0]), j) for j, h in enumerate(train)])
        fold_alignment = fit_alignment(np.concatenate([raw_events[h][1] for h in train]),
                                       np.concatenate([raw_events[h][0] for h in train]),
                                       index, t0_train)
        events_train = {h: (raw_events[h][0],
                            raw_events[h][1] - (t0_train[j] + fold_alignment["delta"][j]))
                        for j, h in enumerate(train)}

        # 2 · the model, on the training hemicycles only, with a_ref recomputed from them
        fold_fit = fit_pooled_v2(events_train, train, model, q_start=q_start, sweeps=sweeps,
                                 amp_start=({h: amp_start[h] for h in train} if amp_start else None),
                                 mesh=mesh)
        shared = fold_fit["shared"]
        beta = fit_amplitude_map(train, area_amplitude, fold_fit["amplitudes"], amplitude_map)
        fold_params[str(held_out)] = dict(
            q=[float(v) for v in fold_fit["q"]], c=float(shared["c"]), a_ref=float(shared["a_ref"]),
            mu_b_clock=float(fold_alignment["mu_b"]), amp_map=[float(v) for v in beta],
            train=train)

        # 3 · score each held-out hemicycle on its own clock, two ways
        for label in cycle_units[held_out]:
            lat_held, t_held = raw_events[label]
            shift = align_one(t_held, lat_held, t0_start[label], fold_alignment["mu_b"])
            s_held = t_held - (t0_start[label] + shift)
            inside = (s_held > mesh[0][0]) & (s_held < mesh[0][-1])
            lat_in, s_in = lat_held[inside], s_held[inside]
            row = dict(hemicycle=label, cycle=int(held_out), n=int(inside.sum()),
                       outside=int((~inside).sum()), delta=float(shift))
            a_map = float(np.exp(amplitude_design([label], area_amplitude, amplitude_map) @ beta)[0])

            for source in AMPLITUDE_SOURCES:
                if source == "area record":
                    a_hc = a_map
                    wing_z = fit_wing_only(lat_in, s_in, label, a_hc, model.start_wing(),
                                           model, shared, mesh)
                else:
                    a_hc, wing_z = fit_per_wing(lat_in, s_in, label, a_map, model.start_wing(),
                                                model, shared, mesh)
                intensity_fn = model.intensity(label, a_hc, shared, wing_z)
                value = log_likelihood_2d(lat_in, s_in, intensity_fn, mesh)
                marginal = time_marginal(intensity_fn)
                gaps = rescaled_gaps(np.sort(s_in), lambda s: np.interp(s, S_MESH, marginal),
                                     rng=np.random.default_rng(SEED + 1000 + order[label]))
                row[f"a ({source})"] = float(a_hc)
                row[f"nll/yr ({source})"] = float(-value / (mesh[0][-1] - mesh[0][0]))
                row[f"predicted ({source})"] = float(integrate_2d(
                    intensity_fn(mesh[1][:, None], mesh[0][None, :]), mesh))
                row[f"ks ({source})"] = float(ks_vs_exp1(gaps))
                row[f"ks_p ({source})"] = float(kstest(gaps, "expon").pvalue)
                if model.wing_idx:
                    row[f"wing ({source})"] = [float(v) for v in wing_z]
            rows.append(row)
        if verbose:
            print(f"      cycle {held_out}: trained on {len(train)} hemicycles, "
                  f"scored {cycle_units[held_out]}", flush=True)
    return pd.DataFrame(rows).set_index("hemicycle"), fold_params


print("loco_v2 ready · nine folds, both amplitude sources, both metrics, each fold's parameters kept")

# ---- cell 20 ----
def run_variant(spec, question="", sweeps_in=3, sweeps_fold=2, mesh=MESH_2D, verbose=False):
    """Fit, score and cache one variant. Skips the work entirely if its JSON is already there."""
    name = variant_name(spec)
    path = CACHE / f"{name}.json"
    if path.exists():
        with open(path) as handle:
            return json.load(handle)

    model = Model(spec)
    started = time.time()
    in_fit = fit_pooled_v2(EVENTS, DEV_HEMICYCLES, model, sweeps=sweeps_in,
                           amp_start=BASE_FIT["amplitudes"], mesh=mesh)
    held, fold_params = loco_v2(RAW_EVENTS, CYCLE_UNITS, T0_START, AREA_AMPLITUDE, model,
                                DEV_HEMICYCLES, q_start=in_fit["q"], amp_start=in_fit["amplitudes"],
                                sweeps=sweeps_fold, mesh=mesh, verbose=verbose,
                                amplitude_map=spec.get("amplitude_map", "logA"))
    kind = ("bound (unranked)" if model.conditional
            else "ablation" if n_changed(spec) <= 1 else "candidate")
    result = dict(
        name=name, spec=dict(spec), question=question, kind=kind, conditional=model.conditional,
        n_q=model.n_q, n_params=model.n_params,
        in_sample=float(-in_fit["nll"] / (len(DEV_HEMICYCLES) * WINDOW_YEARS)),
        shared=dict(shape={str(k): (list(v) if isinstance(v, tuple) else float(v))
                           for k, v in in_fit["shared"]["shape_shared"].items()},
                    stages={k: [float(x) for x in v] for k, v in in_fit["shared"]["stages"].items()},
                    c=float(in_fit["shared"]["c"]), a_ref=float(in_fit["shared"]["a_ref"])),
        amplitudes={h: float(v) for h, v in in_fit["amplitudes"].items()},
        q=[float(v) for v in in_fit["q"]],
        rows=held.reset_index().to_dict("records"), fold_params=fold_params,
        seconds=float(time.time() - started), fingerprint=protocol_fingerprint())
    with open(path, "w") as handle:
        json.dump(result, handle, indent=1)
    return result


def load_cached():
    """Every result in the cache, keyed by variant name. This is the leaderboard's input."""
    out = {}
    for path in sorted(CACHE.glob("*.json")):
        with open(path) as handle:
            result = json.load(handle)
        out[result["name"]] = result
    return out


def rows_of(result):
    """One result's per-hemicycle table, as a DataFrame indexed by hemicycle."""
    return pd.DataFrame(result["rows"]).set_index("hemicycle")

# ---- cell 21 ----
def paired_stats(result, baseline, source=HEADLINE):
    """Variant minus baseline on the same wing. Negative means the variant predicts better."""
    difference = (rows_of(result)[f"nll/yr ({source})"]
                  - rows_of(baseline)[f"nll/yr ({source})"]).dropna()
    n = len(difference)
    return dict(mean=float(difference.mean()),
                se=float(difference.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
                median=float(difference.median()),
                better=int((difference < 0).sum()), n=n,
                differences=difference)


def draw_paired(ax, stats, row, colour):
    """One variant's eighteen paired differences, with the mean and its standard error on top."""
    ax.plot(stats["differences"].to_numpy(), np.full(stats["n"], row), "o", ms=3.6,
            color=colour, alpha=0.55)
    ax.errorbar([stats["mean"]], [row], xerr=[stats["se"]], fmt="D", ms=6,
                color=colour, capsize=3.5, lw=1.4)


def leaderboard(results, baseline_name="baseline", source=HEADLINE):
    """One table over the whole cache. Returns (everything, the ranked rows, the unranked bounds)."""
    baseline = results[baseline_name]
    out = []
    for name, result in results.items():
        rows = rows_of(result)
        stats = paired_stats(result, baseline, source)
        out.append(dict(
            variant=name, kind=result["kind"], knobs=n_changed(result["spec"]),
            fitted=result["n_params"],
            held_nll=float(rows[f"nll/yr ({source})"].mean()),
            spread=float(rows[f"nll/yr ({source})"].std(ddof=1)),
            paired=stats["mean"], se=stats["se"], median=stats["median"],
            better=f"{stats['better']}/{stats['n']}",
            ks=float(rows[f"ks ({source})"].median()),
            ks_ok=f"{int((rows[f'ks_p ({source})'] > 0.05).sum())}/{len(rows)}",
            in_nll=-result["in_sample"], seconds=round(result["seconds"], 1)))
    table = pd.DataFrame(out).set_index("variant")
    ranked = table[table["kind"] != "bound (unranked)"].sort_values("paired")
    bounds = table[table["kind"] == "bound (unranked)"].sort_values("paired")
    return pd.concat([ranked, bounds]), ranked, bounds

CHAMPION_SPEC = dict(BASELINE_SPEC, shift="from_amplitude_1p", profile="asymmetric",
                     width="instantaneous", gate="tanh_x")

# =====================================================================================================
# PART 2 — XModel: the champion plus optional one-parameter extras (each exactly 0 at the champion)
# =====================================================================================================
def softplus_np(x):
    return np.logaddexp(0.0, x)


EXTRAS = {
    "theta_q":  ("real", 0.0),   # envelope duration: g evaluated at x / (a/a_ref)^q   (gamma theta_h = theta*(a/a_ref)^q)
    "dur_q":    ("real", 0.0),   # same stretch applied to g AND the gate's x (whole envelope rescaled in time)
    "k_q":      ("real", 0.0),   # gamma k_h - 1 = (k - 1) * (a/a_ref)^q  (envelope skew with amplitude)
    "xcut_q":   ("real", 0.0),   # gate cut x_cut_h = x_cut + q * L
    "steep_q":  ("real", 0.0),   # gate steepness_h = steepness * (a/a_ref)^q
    "mub_q":    ("real", 0.0),   # drift timescale mu_b_h = mu_b * (a/a_ref)^q
    "mua_q":    ("real", 0.0),   # drift start latitude mu_a_h = mu_a * (a/a_ref)^q
    "r_q":      ("real", 0.0),   # asymmetry r_h = r * (a/a_ref)^q
    "r_mu":     ("real", 0.0),   # asymmetry r(mu) = r * exp(q * (mu - 15)/15)
    "w1":       ("real", 0.0),   # width latitude slope: w = w_inst + w1 * (mu - 15)
    "wp_mu":    ("real", 0.0),   # width multiplied by exp(q * (mu - 15)/15) (multiplicative latitude slope)
    "eq_gap":   ("log", 0.3),
    "prof_beta": ("real", 0.0),  # profile exponent: exp(-|z|^beta / 2), beta = 2*exp(q); q=0 -> Gaussian flanks
    "tau2":     ("real", 0.0),   # quadratic envelope shift: tau = c1*L + q*L^2
    "r_mu2":    ("real", 0.0),   # asymmetry curvature in latitude: r * exp(q * ((mu - 15)/15)^2)
    "image":    ("real", 0.0),   # zohare11's equatorial image term: prof - eps*G(|lat|+mu), eps = 0.95*tanh(q)
    "rp_beta":  ("real", 0.0),   # poleward flank only gets exponent beta = 2*exp(q)    # equatorial gate on |lat|: 1 - exp(-|lat| / lam_gap)   (degrees)
}


class XModel(Model):
    def __init__(self, spec):
        super().__init__(spec)
        self.extras = tuple(spec.get("extras", ()))
        for e in self.extras:
            assert e in EXTRAS, e
        self.at_extra = {}
        cursor = self.n_q
        for e in self.extras:
            self.at_extra[e] = cursor
            cursor += 1
        self.n_q = cursor
        self.n_params = self.n_q + (len(self.wing_idx) + 1) * 18 + 1

    def start_q(self):
        q = super().start_q()          # already n_q long; the extras' slots are zero here
        for e in self.extras:
            q[self.at_extra[e]] = to_unc(EXTRAS[e][1], EXTRAS[e][0])
        return q

    def unpack(self, q, c=1.0, a_ref=1.0):
        out = super().unpack(q, c, a_ref)
        out["extras"] = {e: to_nat(q[self.at_extra[e]], EXTRAS[e][0]) for e in self.extras}
        return out

    def intensity(self, label, a_hc, shared, wing_z=None):
        ex = shared.get("extras", {})
        if not ex:
            return super().intensity(label, a_hc, shared, wing_z)
        shape_p = list(self.shape_params(shared, label, wing_z))
        p, c, a_ref = shared["stages"], shared["c"], shared["a_ref"]
        shape_fn = self.shape["fn"]
        drift_fn, profile_fn = self.stage["drift"]["fn"], self.stage["profile"]["fn"]
        width_fn, gate_fn = self.stage["width"]["fn"], self.stage["gate"]["fn"]
        emit, shift_fn = self.stage["emission"]["fn"], self.stage["shift"]["fn"]
        instantaneous = bool(self.stage["width"].get("instantaneous"))
        tau = shift_fn(a_hc, a_ref, p["shift"])
        L = float(np.log(a_hc / a_ref))
        tau = tau + ex.get("tau2", 0.0) * L * L
        r_mu2 = ex.get("r_mu2", 0.0)
        eps_img = 0.95 * np.tanh(ex.get("image", 0.0))
        g_stretch = np.exp((ex.get("theta_q", 0.0) + ex.get("dur_q", 0.0)) * L)
        gate_stretch = np.exp(ex.get("dur_q", 0.0) * L)
        if "k_q" in ex:
            shape_p[0] = 1.0 + (shape_p[0] - 1.0) * np.exp(ex["k_q"] * L)
        drift_p = list(p["drift"])
        drift_p[0] = drift_p[0] * np.exp(ex.get("mua_q", 0.0) * L)
        drift_p[1] = drift_p[1] * np.exp(ex.get("mub_q", 0.0) * L)
        gate_p = list(p["gate"])
        if gate_p:
            gate_p[0] = gate_p[0] + ex.get("xcut_q", 0.0) * L
            gate_p[1] = gate_p[1] * np.exp(ex.get("steep_q", 0.0) * L)
        r_amp = np.exp(ex.get("r_q", 0.0) * L)
        r_mu = ex.get("r_mu", 0.0)
        w1 = ex.get("w1", 0.0)
        wp_mu = ex.get("wp_mu", 0.0)
        lam_gap = ex.get("eq_gap", None)
        beta_all = 2.0 * np.exp(ex.get("prof_beta", 0.0))
        beta_pol = 2.0 * np.exp(ex.get("rp_beta", 0.0))
        gen_profile = ("prof_beta" in ex) or ("rp_beta" in ex)

        def intensity_fn(abs_lat, s):
            s = np.asarray(s, dtype=float)
            x = s - tau - S_A
            g = shape_fn(x / g_stretch, shape_p)
            mu = drift_fn(s, drift_p)
            w = width_fn(mu, np.clip(a_hc * g, a_ref * 1e-4, None) if instantaneous else a_hc,
                         p["width"], a_ref)
            if w1:
                w = w + w1 * (mu - 15.0)
            if wp_mu:
                w = w * np.exp(wp_mu * (mu - 15.0) / 15.0)
            if w1:
                # smooth floor instead of _w_combo's NaN wall: a NaN at a far-off mesh node turns the whole
                # likelihood into 1e12 and strands the finite-difference optimizer (seen in the w1 screen)
                w = 0.05 + softplus_np((np.asarray(w, dtype=float) - 0.05) / 0.05) * 0.05
            offset = np.asarray(abs_lat, dtype=float) - mu
            prof_p = list(p["profile"])
            if prof_p:
                r = prof_p[0] * r_amp
                if r_mu:
                    r = r * np.exp(r_mu * (mu - 15.0) / 15.0)
                if r_mu2:
                    r = r * np.exp(r_mu2 * ((mu - 15.0) / 15.0) ** 2)
                prof_p = [r]
            if gen_profile:
                sig = np.where(offset > 0.0, np.asarray(w, dtype=float) * prof_p[0], np.asarray(w, dtype=float))
                z = np.abs(offset) / sig
                bexp = np.where(offset > 0.0, beta_all * beta_pol / 2.0, beta_all)
                with np.errstate(invalid="ignore", over="ignore"):
                    prof = np.exp(-0.5 * z ** bexp)
            else:
                prof = profile_fn(offset, w, prof_p)
            if eps_img:
                with np.errstate(invalid="ignore"):
                    prof = prof - eps_img * np.exp(-(np.asarray(abs_lat, dtype=float) + mu) ** 2
                                                   / (2.0 * np.asarray(w, dtype=float) ** 2))
            field = (a_hc * g * prof
                     * gate_fn(mu, s, a_hc, gate_p, x / gate_stretch))
            if lam_gap is not None:
                field = field * (1.0 - np.exp(-np.asarray(abs_lat, dtype=float) / lam_gap))
            return emit(field, c)

        return intensity_fn



# =====================================================================================================
# PART 3 — the Week 6 history bank (06_memory solution, Tasks 56-58 and the given fit/scoring cells)
# =====================================================================================================
# Auto-extracted from 06_memory.solution.ipynb: Week 6 history bank (Tasks 56-58 solutions, cells 40/44/47/48/50/52)
from scipy.special import erf
# The director's Week 6 bank is tau {2,5,15,60} d x ell {3,10} deg. This model widens the grid (chosen on cycle 13 only).
TAU_DAYS = (2.0, 5.0, 15.0, 30.0, 60.0, 120.0)   # chosen on validation cycle 13 only
ELL_DEG = (1.5, 3.0, 10.0)
BANK_ID = "" if (TAU_DAYS, ELL_DEG) == ((2.0, 5.0, 15.0, 60.0), (3.0, 10.0)) else \
    "_t" + "-".join(f"{t:g}" for t in TAU_DAYS) + "_l" + "-".join(f"{l:g}" for l in ELL_DEG)
TAUS = tuple(t * ONE_DAY for t in TAU_DAYS)
ELLS = tuple(ELL_DEG)
CHANNELS = tuple((j, k) for j in range(len(TAUS)) for k in range(len(ELLS)))
# Diagnostic only (Week 7 recurrence question): RECUR_MASK = (dlag_days, dlat_deg) removes every
# parent-child pair within dlag of k=1..3 synodic rotations at |dlat| < dlat from the bank, and removes
# the same region from the closed-form compensator, so the model stays a proper point process.
ROT_DAYS = 27.2753
RECUR_MASK = None   # (a Week 7 diagnostic in the search; off here)
RECUR_PHASE = RECUR_MASK[2] if RECUR_MASK and len(RECUR_MASK) > 2 else 0.0   # control: masks at (k+phase) rotations
if RECUR_MASK:
    BANK_ID += f"_rm{RECUR_MASK[0]:g}-{RECUR_MASK[1]:g}" + (f"-p{RECUR_PHASE:g}" if RECUR_PHASE else "")
CHANNEL_NAMES = tuple(f"{t:g}d/{l:g}deg" for t in TAU_DAYS for l in ELL_DEG)
N_CHANNELS = len(CHANNELS)
CHANNEL_MASS = np.array([TAUS[j] * ELLS[k] * np.sqrt(2.0 * np.pi) for j, k in CHANNELS])
SHORT_CHANNELS = tuple(m for m, (j, k) in enumerate(CHANNELS) if TAU_DAYS[j] <= 5.0)
ALL_CHANNELS = tuple(range(N_CHANNELS))
N_CAP = 0.95
NU_MAX_LEAK = 50.0
H_MESH = (np.linspace(S_A, S_B, 141), np.linspace(0.0, LAM_MAX, 101))


# ---- 06 solution cell 40 ----
### TASK 56: The history bank — eight strictly-past channels, and the field they make
### BEGIN SOLUTION
NU_START = 0.01                    # where every history fit starts: a hundredth of an offspring per event


def history_bank(event_lat, event_s, strictly_past=True, channels=ALL_CHANNELS):
    """Every channel's value at every event of one wing, from that wing's own earlier events.

    Returns `H` with shape (n_events, 8):

        H[i, m] = sum over j with s_j < s_i of exp(-(s_i - s_j)/tau_m) * exp(-(lat_i - lat_j)^2/2 ell_m^2)

    Events must already be sorted in `event_s`. Channels outside `channels` are left at zero, which is
    how the `nohist` and `short` arms are the same code as the full bank.
    """
    lat = np.asarray(event_lat, dtype=float)
    s = np.asarray(event_s, dtype=float)
    H = np.zeros((len(s), N_CHANNELS))
    if len(s) == 0 or not len(channels):
        return H
    ds = s[:, None] - s[None, :]           # row i, column j: how long after event j event i arrived
    dl = lat[:, None] - lat[None, :]
    # Strictly past. A tie is NOT its own parent and not each other's: 16.4% of this catalog's gaps are
    # exactly zero, so `>` against `>=` is the difference Section 6 measures.
    past = ds > 0.0 if strictly_past else ds >= 0.0
    if RECUR_MASK:
        near = np.zeros_like(past)
        for kr in (1, 2, 3):
            near |= np.abs(ds - (kr + RECUR_PHASE) * ROT_DAYS * ONE_DAY) < RECUR_MASK[0] * ONE_DAY
        past = past & ~(near & (np.abs(dl) < RECUR_MASK[1]))
    for m in channels:
        j, k = CHANNELS[m]
        # the absolute value keeps exp() from overflowing on the future half, which is masked away anyway
        decay = np.where(past, np.exp(-np.abs(ds) / TAUS[j]), 0.0)
        H[:, m] = (decay * np.exp(-dl ** 2 / (2.0 * ELLS[k] ** 2))).sum(axis=1)
    return H


def history_field(abs_lat, s, lat_par, s_par, beta, block=256):
    """The same sum at *any* (|lat|, s): `sum_jk beta_jk h_jk`, in events per degree per year.

    This is the one function that evaluates the history term off the events, and it takes no mesh: the
    likelihood's history integral is closed form, so this is only ever used for figures, for the time
    marginal and for the thinning majorant.
    """
    abs_lat, s = np.broadcast_arrays(np.asarray(abs_lat, dtype=float), np.asarray(s, dtype=float))
    beta = np.asarray(beta, dtype=float)
    out = np.zeros(abs_lat.shape)
    for m in np.flatnonzero(beta):
        j, k = CHANNELS[int(m)]
        for lo in range(0, len(s_par), block):   # blocked over parents, or one wing eats the memory
            sp, lp = np.asarray(s_par)[lo:lo + block], np.asarray(lat_par)[lo:lo + block]
            ds = s[..., None] - sp
            dl = abs_lat[..., None] - lp
            kernel = np.where(ds > 0.0, np.exp(-np.abs(ds) / TAUS[j]), 0.0) \
                * np.exp(-dl ** 2 / (2.0 * ELLS[k] ** 2))
            out += beta[int(m)] * kernel.sum(axis=-1)
    return out


def draw_history(ax, field, title, events=None, grid=H_MESH, cmap="inferno"):
    """The extra rate the past has left behind, over one wing, with the events that left it on top."""
    s_grid, lam_grid = grid
    drawn = ax.pcolormesh(s_grid, lam_grid, field, cmap=cmap, shading="auto")
    if events is not None:
        ax.scatter(events[1], events[0], s=2.6, c="cyan", alpha=0.5, linewidths=0)
    ax.set_xlim(s_grid[0], s_grid[-1])
    ax.set_ylim(lam_grid[0], lam_grid[-1])
    ax.set_xlabel("s [yr]")
    ax.set_ylabel(r"$|\lambda|$ [deg]")
    ax.set_title(title, fontsize=10)
    ax.grid(False)
    return drawn
### END SOLUTION
# Reference workflow:
#   1. `history_bank`: sort nothing (the caller already did), build the all-pairs time difference
#      `s_i - s_j` and latitude difference, and mask to the strictly past half. For each channel in
#      `channels`, multiply the exponential time decay by the Gaussian latitude factor and sum over `j`.
#      Keep every channel's column in place, so a four-channel arm and an eight-channel arm return the
#      same shape.
#   2. Guard the exponential: computing `exp(-ds/tau)` on the *future* half gives a huge positive
#      exponent and an overflow warning before the mask throws it away. Take the absolute value first.
#   3. `history_field`: the same sum, but evaluated at arbitrary points rather than at the events, with
#      `beta` already folded in so one pass returns the whole history term. Skip channels whose `beta` is
#      zero, and loop over the parents in blocks — a full mesh times 1,590 parents is a large array.
#   4. `draw_history`: one `pcolormesh` of the field over `grid`, the events scattered on top in a colour
#      that survives a dark colour map, labelled axes, and `return` the mappable so the given cell can
#      put a colour bar on it. No `plt.show()` — this is a primitive, and the next cell composes it.

# ---- 06 solution cell 44 ----
### TASK 57: The compensator in closed form, and what the frozen mesh would have said
### BEGIN SOLUTION
def latitude_mass(event_lat, ell):
    """One latitude kernel integrated over |lat| in [0, LAM_MAX], exactly, for every event.

    The two erf terms are the truncation at the poleward edge and at the equator. Dropping them and
    using ell*sqrt(2*pi) overstates the mass by up to a factor of two near the equator.
    """
    lat = np.asarray(event_lat, dtype=float)
    root2 = np.sqrt(2.0)
    return ell * np.sqrt(0.5 * np.pi) * (erf((LAM_MAX - lat) / (ell * root2))
                                         + erf(lat / (ell * root2)))


def history_compensator(event_lat, event_s, s_hi=S_B, channels=ALL_CHANNELS):
    """A[m] = the double integral of channel m over the window, in closed form. Shape (8,).

    Returned per channel and NOT multiplied by beta, so the fitter can profile `c` against any beta
    without recomputing anything.
    """
    lat = np.asarray(event_lat, dtype=float)
    s = np.asarray(event_s, dtype=float)
    A = np.zeros(N_CHANNELS)
    for m in channels:
        j, k = CHANNELS[m]
        in_time = TAUS[j] * (1.0 - np.exp(-(s_hi - s) / TAUS[j]))
        A[m] = float(np.sum(in_time * latitude_mass(lat, ELLS[k])))
        if RECUR_MASK:
            ell, r2 = ELLS[k], np.sqrt(2.0)
            lo, hi = np.maximum(lat - RECUR_MASK[1], 0.0), np.minimum(lat + RECUR_MASK[1], LAM_MAX)
            band = ell * np.sqrt(0.5 * np.pi) * (erf((hi - lat) / (ell * r2)) - erf((lo - lat) / (ell * r2)))
            for kr in (1, 2, 3):
                u0 = np.maximum((kr + RECUR_PHASE) * ROT_DAYS * ONE_DAY - RECUR_MASK[0] * ONE_DAY, 0.0)
                u1 = np.minimum((kr + RECUR_PHASE) * ROT_DAYS * ONE_DAY + RECUR_MASK[0] * ONE_DAY, s_hi - s)
                t_int = np.where(u1 > u0, TAUS[j] * (np.exp(-u0 / TAUS[j]) - np.exp(-np.maximum(u1, u0) / TAUS[j])), 0.0)
                A[m] -= float(np.sum(t_int * band))
    return A


def branching_ratio(nu):
    """Expected offspring per event. The stability condition is n < 1 and we assert it before simulating."""
    return float(np.sum(np.asarray(nu, dtype=float)))


def draw_mass_error(ax, exact, on_mesh):
    """What the frozen quadrature mesh would have made of each channel's integral."""
    position = np.arange(N_CHANNELS)
    ax.axhline(1.0, color="k", lw=1.0)
    ax.bar(position, on_mesh / exact, color=["tab:red" if abs(r - 1.0) > 0.05 else "tab:blue"
                                             for r in on_mesh / exact])
    ax.set_xticks(position)
    ax.set_xticklabels(CHANNEL_NAMES, rotation=90, fontsize=7)
    ax.set_ylabel("mesh quadrature / exact")
    ax.set_title(r"(a) the frozen mesh on a 31-day grid", fontsize=10)
### END SOLUTION
# Reference workflow:
#   1. `latitude_mass`: the Gaussian integral between 0 and `LAM_MAX`, written with the two `erf` terms
#      so that an event near either edge loses the mass that falls outside the domain. `erf` is already
#      imported from `scipy.special`.
#   2. `history_compensator`: for each requested channel, multiply the per-event time factor
#      `tau*(1 - exp(-(S_B - s_i)/tau))` by that event's latitude mass and sum over events. Return one
#      number per channel, un-weighted by beta.
#   3. `branching_ratio`: with the fit parameterized in offspring units this is just the sum. Write it
#      anyway — it is the function the simulator asserts on.
#   4. `draw_mass_error`: a bar per channel of (mesh quadrature / exact), a line at 1, and the channel
#      names on the x axis. Colour the bars that are more than 5% off, so the eye goes to them.

# ---- 06 solution cell 47 ----
# Given: the bookkeeping that keeps one wing's events, its H rows and its base values in one order.
# `s_true` is the *unreflected* time and is where the base is always evaluated. That matters in Section 3:
# reflecting the data and the base together leaves the base's contribution to the likelihood bit-for-bit
# identical, which is what makes the asymmetry statistic a measurement of the history term alone.
def history_of(events, labels, strictly_past=True, reflected=False, channels=ALL_CHANNELS):
    """Each wing's bank: its events sorted in the direction being read, its H matrix and its A vector."""
    bank = {}
    for label in labels:
        lat0 = np.asarray(events[label][0], dtype=float)
        s0 = np.asarray(events[label][1], dtype=float)
        s_use = (S_A + S_B - s0) if reflected else s0
        order = np.argsort(s_use, kind="stable")
        lat, s_read, s_true = lat0[order], s_use[order], s0[order]
        bank[label] = dict(label=label, lat=lat, s=s_read, s_true=s_true, reflected=bool(reflected),
                           H=history_bank(lat, s_read, strictly_past, channels),
                           A=history_compensator(lat, s_read, channels=channels))
    return bank


def log_likelihood_history(bank_wing, intensity_fn, beta, mesh=MESH_2D):
    """One wing's log L with an additive history term. The base uses the mesh; the history never does."""
    at = np.asarray(intensity_fn(bank_wing["lat"], bank_wing["s_true"]), dtype=float)
    at = at + bank_wing["H"] @ np.asarray(beta, dtype=float)
    if not np.all(np.isfinite(at)) or np.any(at <= 0.0):
        return -np.inf
    base_integral = integrate_2d(intensity_fn(mesh[1][:, None], mesh[0][None, :]), mesh)
    total = float(np.sum(np.log(at)) - base_integral - float(bank_wing["A"] @ np.asarray(beta, float)))
    return total if np.isfinite(total) else -np.inf


def with_history(intensity_fn, lat_par, s_par, beta):
    """Base + history as one `intensity_fn(abs_lat, s)`.

    For figures, for the time marginal and for the thinning majorant. NEVER for the likelihood's integral
    term: integrating this on the frozen mesh is precisely the error Figure 4 measures.
    """
    def combined(abs_lat, s):
        return (np.asarray(intensity_fn(abs_lat, s), dtype=float)
                + history_field(abs_lat, s, lat_par, s_par, beta))
    return combined


print("bank bookkeeping · history likelihood · the wrapper for everything that is not the likelihood")

# ---- 06 solution cell 48 ----
### TASK 58: Fit the eight coefficients, and the count-matching identity they change
### BEGIN SOLUTION
def beta_of(nu):
    """Offspring units to intensity units. The optimizer sees `nu`; the likelihood needs `beta`."""
    return np.asarray(nu, dtype=float) / CHANNEL_MASS


def solve_c_history(n_total, unit_integral, a_total):
    """`c` is no longer n / int-int-Lambda_1.

    The history term already supplies `a_total` of the expected count, so `c` may only take what is
    left: c = (n - A.beta) / int-int-Lambda_1. Leave this at Week 4's version and the fitted model stops
    reproducing the pooled count, with `c` quietly absorbing the history mass and no error anywhere.
    """
    remaining = n_total - a_total
    if not (remaining > 0.0 and unit_integral > 0.0):
        return np.nan
    return remaining / unit_integral


def nu_from_z(z, free, cap=N_CAP):
    """Non-negative coefficients whose total stays strictly below `cap`.

    `cap * exp(z) / (1 + sum(exp(z)))` is a softmax with one spare slot: every channel is non-negative,
    the branching ratio approaches `cap` without reaching it, and sending every z to minus infinity
    gives exactly nu = 0. That keeps the fit inside the model family — see `N_CAP` above for why n < 1
    is both the stability condition and what makes `c` positive.
    """
    nu = np.zeros(N_CHANNELS)
    if not len(free):
        return nu
    weights = np.exp(np.clip(np.asarray(z, dtype=float), -60.0, 60.0))
    nu[free] = cap * weights / (1.0 + weights.sum())
    return nu


def z_from_nu(nu, free, cap=N_CAP):
    """The inverse, for a warm start. Not unique in general; this is the branch the fit uses."""
    nu = np.maximum(np.asarray(nu, dtype=float)[free], NU_START * 1.0e-3)
    share = np.clip(nu.sum() / cap, 1.0e-9, 1.0 - 1.0e-9)
    return np.log(nu / cap) + np.log(1.0 / (1.0 - share))


def fit_nu(unit_at, unit_int, H, A, n_total, nu_start=None, nu_max=None, channels=ALL_CHANNELS):
    """The history block: eight coefficients, with `c` profiled out by count matching at every step.

    `unit_at` is the base intensity at every event with c = 1, stacked over wings in bank order;
    `unit_int` is the sum of the base mesh integrals at c = 1; `H` and `A` are stacked and summed the
    same way. Because count matching forces c*unit_int + A.beta = n_total exactly, the integral term is
    the constant n_total and the objective is the event sum alone — so this block never touches a mesh.
    """
    free = list(channels)
    if not free:
        return np.zeros(N_CHANNELS), None
    cap = N_CAP if nu_max is None else nu_max
    start = (np.full(N_CHANNELS, NU_START) if nu_start is None
             else np.maximum(np.asarray(nu_start, dtype=float), NU_START))

    def unpack(z):
        return nu_from_z(z, free, cap)

    def objective(z):
        nu = unpack(z)
        beta = beta_of(nu)
        c = solve_c_history(n_total, unit_int, float(A @ beta))
        if not np.isfinite(c) or c <= 0.0:
            return 1.0e12
        at = c * unit_at + H @ beta
        if not np.all(np.isfinite(at)) or np.any(at <= 0.0):
            return 1.0e12
        return -(float(np.sum(np.log(at))) - n_total)

    out = minimize(objective, z_from_nu(start, free, cap), method="L-BFGS-B",
                   options=dict(maxiter=400))
    return unpack(out.x), out
### END SOLUTION
# Reference workflow:
#   1. `beta_of` is one division by `CHANNEL_MASS`, which Section 2's markdown defines. Fitting in
#      offspring units is what makes the branching ratio the sum of the fitted vector.
#   2. `solve_c_history` is the week's highest-probability silent bug. Subtract the history compensator
#      from the observed count *before* dividing, and return something non-finite rather than a negative
#      `c` when the history term would already over-supply the count.
#   3. `nu_from_z`: parameterize the free channels so each `nu` is non-negative *and* their total cannot
#      reach `cap` — a softmax with one spare slot does both. Work out why bounding the total is not a
#      convenience: without it the fit sets the branching ratio just above 1, hands the whole observed
#      count to the history term, drives `c` to zero, and the held-out score goes *up* while the base
#      model quietly disappears.
#   4. `fit_nu`: channels outside `channels` stay at exactly zero, which is how one function serves the
#      no-history arm, the short arm and the full bank.
#   5. The objective: re-solve `c` for the candidate `nu`, add `H @ beta` to `c * unit_at`, return the
#      negative event sum, and hand it to `L-BFGS-B` (returning `nu`, not `z`). Work out why `n_total`
#      is the whole integral term here — it is why this block costs almost nothing per iteration, and
#      why the week fits inside its budget.

# ---- 06 solution cell 50 ----
# Given: the parametric arm's fit. This is Week 4's `fit_pooled_v2` with one more block in the same
# block-coordinate sweep — history, then the shared block, then each wing's own amplitude, then `c` —
# and `c` re-solved with Task 58's corrected identity every time anything moves. `Model` is untouched:
# beta is not a stage, which is exactly why Task 59 has to put the arm in the cache key by hand.
def fit_pooled_history(events, labels, model, bank, q_start=None, amp_start=None, wing_start=None,
                       sweeps=3, channels=ALL_CHANNELS, nu_start=None, nu_max=None, mesh=MESH_2D):
    """Fit the base and the eight history coefficients jointly. Returns the fit, including `nu`."""
    labels = list(labels)
    n_total = sum(len(bank[h]["s"]) for h in labels)
    q = model.start_q() if q_start is None else np.array(q_start, dtype=float)
    amps = {h: 2.0e4 for h in labels} if amp_start is None else {h: float(amp_start[h]) for h in labels}
    wing = ({h: model.start_wing() for h in labels} if wing_start is None
            else {h: np.array(wing_start[h], dtype=float) for h in labels})
    nu = np.zeros(N_CHANNELS) if nu_start is None else np.array(nu_start, dtype=float)
    lam_col, s_row = mesh[1][:, None], mesh[0][None, :]
    H_all = np.concatenate([bank[h]["H"] for h in labels]) if labels else np.zeros((0, N_CHANNELS))
    A_all = np.sum([bank[h]["A"] for h in labels], axis=0)

    def geometric_mean(values):
        return float(np.exp(np.mean(np.log(list(values)))))

    def unit_pieces(a_ref):
        """The base at c = 1: its values at every event, stacked in bank order, and its mesh integral."""
        unit = model.unpack(q, 1.0, a_ref)
        at, integral = [], 0.0
        for h in labels:
            fn = model.intensity(h, amps[h], unit, wing[h])
            at.append(np.asarray(fn(bank[h]["lat"], bank[h]["s_true"]), dtype=float))
            integral += integrate_2d(fn(lam_col, s_row), mesh)
        return np.concatenate(at) if at else np.zeros(0), float(integral)

    def shape_nll(q_try, c, a_ref, beta):
        shared = model.unpack(q_try, c, a_ref)
        total = 0.0
        for h in labels:
            value = log_likelihood_history(bank[h], model.intensity(h, amps[h], shared, wing[h]),
                                           beta, mesh)
            if not np.isfinite(value):
                return 1.0e12
            total += value
        return -total

    def wing_nll(h, shared, beta):
        def nll(vector):
            fn = model.intensity(h, float(np.exp(vector[0])), shared, vector[1:])
            value = log_likelihood_history(bank[h], fn, beta, mesh)
            return -value if np.isfinite(value) else 1.0e12
        return nll

    a_ref = geometric_mean(amps.values())
    beta, c = beta_of(nu), np.nan
    for _ in range(sweeps):
        unit_at, unit_int = unit_pieces(a_ref)
        nu, _ = fit_nu(unit_at, unit_int, H_all, A_all, n_total, nu_start=nu, nu_max=nu_max,
                       channels=channels)
        beta = beta_of(nu)
        c = solve_c_history(n_total, unit_int, float(A_all @ beta))
        q = minimize(shape_nll, q, args=(c, a_ref, beta), method="L-BFGS-B",
                     options=dict(maxiter=300)).x
        shared = model.unpack(q, c, a_ref)
        for h in labels:
            if model.wing_idx:
                out = minimize(wing_nll(h, shared, beta),
                               np.concatenate([[np.log(amps[h])], wing[h]]), method="Nelder-Mead",
                               options=dict(maxiter=250, maxfev=250, xatol=1e-4, fatol=1e-4))
                amps[h], wing[h] = float(np.exp(out.x[0])), out.x[1:]
            else:
                out = minimize_scalar(lambda z: wing_nll(h, shared, beta)(np.array([z])),
                                      bounds=AMPLITUDE_BRACKET, method="bounded",
                                      options=dict(xatol=1e-4))
                amps[h] = float(np.exp(out.x))
        a_ref = geometric_mean(amps.values())
        unit_at, unit_int = unit_pieces(a_ref)
        c = solve_c_history(n_total, unit_int, float(A_all @ beta))
    return dict(q=q, shared=model.unpack(q, c, a_ref), amplitudes=amps, wing=wing, labels=labels,
                nu=nu, beta=beta, a_ref=a_ref, c=float(c),
                nll=shape_nll(q, c, a_ref, beta), n_total=n_total)


def fit_nu_only(bank, labels, intensity_of, channels=ALL_CHANNELS, nu_max=None, nu_start=None):
    """Fit the eight coefficients with the base and `c` held exactly as they are.

    Used in two places and nowhere else: Section 3's asymmetry statistic, where the base *cancels*
    between the two directions, and Section 6's leaky refit, where a joint fit would spend three minutes
    letting a runaway coefficient drag the base behind it. Here `c` is fixed, so the integral term does
    not collapse and `A @ beta` stays in the objective.
    """
    free = list(channels)
    if not free:
        return np.zeros(N_CHANNELS), 0.0
    at = np.concatenate([np.asarray(intensity_of(h)(bank[h]["lat"], bank[h]["s_true"]), dtype=float)
                         for h in labels])
    H_all = np.concatenate([bank[h]["H"] for h in labels])
    A_all = np.sum([bank[h]["A"] for h in labels], axis=0)
    base_sum = float(np.sum(np.log(at)))
    cap = N_CAP if nu_max is None else nu_max
    start = (np.full(N_CHANNELS, NU_START) if nu_start is None
             else np.maximum(np.asarray(nu_start, dtype=float), NU_START))

    def unpack(z):
        return nu_from_z(z, free, cap)

    def objective(z):
        beta = beta_of(unpack(z))
        values = at + H_all @ beta
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            return 1.0e12
        return -(float(np.sum(np.log(values))) - float(A_all @ beta))

    out = minimize(objective, z_from_nu(start, free, cap), method="L-BFGS-B",
                   options=dict(maxiter=400))
    nu = unpack(out.x)
    gain = -float(out.fun) - base_sum          # log L with history minus log L without, in nats
    return nu, gain


print("parametric history fit ready · one more block in Week 4's sweep · `c` re-solved every time")

# ---- 06 solution cell 52 ----
# Given: the time-rescaling machinery, with the history term's compensator in closed form. Week 2's
# `rescaled_gaps` integrates the marginal rate on `S_MESH`, whose spacing is 1.55 days — still coarser
# than the 2-day channel, so a mesh-only compensator would make the KS column wrong for exactly the
# channel this week cares about. The base keeps the mesh; the history does not need one.
def history_rate(lat_par, s_par, beta, s_at):
    """The latitude-integrated history rate at each time in `s_at`, in events per year."""
    s_at = np.asarray(s_at, dtype=float)
    s_par = np.asarray(s_par, dtype=float)
    beta = np.asarray(beta, dtype=float)
    out = np.zeros(s_at.shape)
    for m in np.flatnonzero(beta):
        j, k = CHANNELS[int(m)]
        mass = latitude_mass(lat_par, ELLS[k])
        ds = s_at[:, None] - s_par[None, :]
        out += beta[int(m)] * (np.where(ds > 0.0, np.exp(-np.abs(ds) / TAUS[j]), 0.0) @ mass)
    return out


def history_cumulative(lat_par, s_par, beta, s_at):
    """The history term's compensator up to each time in `s_at`, exactly.

    Each past parent contributes tau*(1 - exp(-(s - s_i)/tau)) times its own latitude mass.
    """
    s_at = np.asarray(s_at, dtype=float)
    s_par = np.asarray(s_par, dtype=float)
    beta = np.asarray(beta, dtype=float)
    out = np.zeros(s_at.shape)
    for m in np.flatnonzero(beta):
        j, k = CHANNELS[int(m)]
        mass = latitude_mass(lat_par, ELLS[k])
        ds = s_at[:, None] - s_par[None, :]
        grown = np.where(ds > 0.0, TAUS[j] * (1.0 - np.exp(-np.abs(ds) / TAUS[j])), 0.0)
        out += beta[int(m)] * (grown @ mass)
    return out


def rescaled_gaps_history(bank_wing, base_marginal, beta, rng):
    """Week 2's rescaled gaps, with the history compensator added analytically.

    The tie policy is Week 2's and is stated rather than applied silently: each event is jittered inside
    its own day with a declared seed. The jittered times are used as the parents as well, so the
    compensator stays consistent with the events it is being compared against.
    """
    order = np.argsort(bank_wing["s_true"])
    lat, s = bank_wing["lat"][order], bank_wing["s_true"][order]
    jittered = s + rng.uniform(0.0, ONE_DAY, len(s))
    keep = np.argsort(jittered)
    lat, jittered = lat[keep], jittered[keep]
    base_compensator = np.concatenate([[0.0], cumulative_trapezoid(base_marginal, S_MESH)])
    at_events = np.interp(jittered, S_MESH, base_compensator)
    if np.any(np.asarray(beta) > 0.0):
        at_events = at_events + history_cumulative(lat, jittered, beta, jittered)
    return np.diff(np.concatenate([[0.0], at_events]))


print("time rescaling with history · base on S_MESH (1.55 d), history in closed form")
# =====================================================================================================
# PART 4 — the hybrid model itself: fold fits, held-out scoring, the report
# =====================================================================================================
import argparse

FINE_MESH = (np.linspace(S_A, S_B, 401), np.linspace(0.0, LAM_MAX, 481))
ORDER = {h: j for j, h in enumerate(DEV_HEMICYCLES)}
BEST_EXTRAS = ("r_mu", "dur_q")


def softplus_np(x):
    return np.logaddexp(0.0, x)


def fold_events(train):
    """Training events on the fold's own clock (identical to loco_v2 step 1)."""
    t0_train = np.array([T0_START[h] for h in train])
    index = np.concatenate([np.full(len(RAW_EVENTS[h][0]), j) for j, h in enumerate(train)])
    alignment = fit_alignment(np.concatenate([RAW_EVENTS[h][1] for h in train]),
                              np.concatenate([RAW_EVENTS[h][0] for h in train]), index, t0_train)
    events = {h: (RAW_EVENTS[h][0], RAW_EVENTS[h][1] - (t0_train[j] + alignment["delta"][j]))
              for j, h in enumerate(train)}
    return events, alignment


def held_events(label, mu_b):
    """Held-out wing on its own clock with the fold's mu_b (loco_v2 step 3); events inside the window only."""
    lat_held, t_held = RAW_EVENTS[label]
    shift = align_one(t_held, lat_held, T0_START[label], mu_b)
    s_held = t_held - (T0_START[label] + shift)
    inside = (s_held > S_A) & (s_held < S_B)
    return lat_held[inside], s_held[inside]


def in_sample_base(spec):
    """The base's in-sample fit, used only as the warm start of every fold (the Week 4 harness's own protocol).
    Champion: run_variant (3 sweeps). Champion + extras: fit_pooled_v2, 3 sweeps from the model's start
    vector and the Week 3 baseline amplitudes (run_variant's own in-sample recipe)."""
    if not spec.get("extras"):
        res = run_variant(CHAMPION_SPEC)
        return np.array(res["q"]), res["amplitudes"], res
    fit = fit_pooled_v2(EVENTS, DEV_HEMICYCLES, XModel(spec), sweeps=3, amp_start=BASE_FIT["amplitudes"])
    return np.array(fit["q"]), {h: float(v) for h, v in fit["amplitudes"].items()}, None


def fit_fold(spec, held_out, q0, amp0, sweeps=2):
    """Base + history, fitted jointly on the 16 training wings of one fold. Nothing from the held-out cycle."""
    model = XModel(spec)
    train = [h for c in sorted(CYCLE_UNITS) if c != held_out for h in CYCLE_UNITS[c]]
    assert not any(int(h[:-1]) in WITHHELD_CYCLES or int(h[:-1]) == held_out for h in train)
    events, alignment = fold_events(train)
    bank = history_of(events, train, strictly_past=True)
    fit = fit_pooled_history(events, train, model, bank, q_start=q0, amp_start=amp0, sweeps=sweeps)
    b0, b1 = np.polyfit(np.log([AREA_AMPLITUDE[h] for h in train]),
                        np.log([fit["amplitudes"][h] for h in train]), 1)[::-1]
    return dict(held_out=held_out, mu_b=float(alignment["mu_b"]), q=np.array(fit["q"]), c=float(fit["c"]),
                a_ref=float(fit["a_ref"]), nu=np.array(fit["nu"]), amp_map=(float(b0), float(b1)),
                in_nll=float(fit["nll"] / (len(train) * WINDOW_YEARS)), spec=spec)


def wing_intensity(fold, label):
    model = XModel(fold["spec"])
    shared = model.unpack(fold["q"], fold["c"], fold["a_ref"])
    a_hc = float(np.exp(fold["amp_map"][0] + fold["amp_map"][1] * np.log(AREA_AMPLITUDE[label])))
    return model.intensity(label, a_hc, shared, np.array([])), a_hc, model, shared


def score_wing(fold, label, mesh=MESH_2D):
    """Held-out wing: own clock (fold mu_b), area-record amplitude through the fold's map, and a history bank
    built from that wing's OWN, STRICTLY PAST events (s_j < s_i), own hemisphere only."""
    lat_in, s_in = held_events(label, fold["mu_b"])
    fn, a_hc, _, _ = wing_intensity(fold, label)
    beta = beta_of(fold["nu"])
    bank = history_of({label: (lat_in, s_in)}, [label], strictly_past=True)[label]
    value = log_likelihood_history(bank, fn, beta, mesh)
    gaps = rescaled_gaps_history(bank, time_marginal(fn), beta,
                                 np.random.default_rng(SEED + 1000 + ORDER[label]))
    predicted = integrate_2d(fn(mesh[1][:, None], mesh[0][None, :]), mesh) + float(bank["A"] @ beta)
    return dict(n=int(len(s_in)), a=a_hc, nll=float(-value / WINDOW_YEARS), predicted=float(predicted),
                ks=float(ks_vs_exp1(gaps)), ks_p=float(kstest(gaps, "expon").pvalue))


def simulate_wing(fold, label, rng):
    """Generate one wing from the fold's own parameters: the base by thinning against its analytic bound,
    then offspring generation by generation (each event, each channel: Poisson(nu_m) children at lag
    ~ Exp(tau_m) and latitude offset ~ N(0, ell_m)); children outside the window or domain are dropped,
    exactly the truncation the closed-form compensator uses."""
    fn, a_hc, model, shared = wing_intensity(fold, label)
    bound = model.sup(a_hc, shared)
    area = (S_B - S_A) * LAM_MAX
    n_prop = rng.poisson(bound * area)
    ps, pl = rng.uniform(S_A, S_B, n_prop), rng.uniform(0.0, LAM_MAX, n_prop)
    acc = np.asarray(fn(pl, ps), dtype=float) / bound
    assert np.all(acc <= 1.0 + 1e-9)
    keep = rng.uniform(size=n_prop) < acc
    gen_l, gen_s = pl[keep], ps[keep]
    all_l, all_s = [gen_l], [gen_s]
    assert branching_ratio(fold["nu"]) < 1.0
    while len(gen_s):
        kids_l, kids_s = [], []
        for m, (j, k) in enumerate(CHANNELS):
            if fold["nu"][m] <= 0:
                continue
            nk = rng.poisson(fold["nu"][m], len(gen_s))
            pl_rep, ps_rep = np.repeat(gen_l, nk), np.repeat(gen_s, nk)
            cs = ps_rep + rng.exponential(TAUS[j], len(ps_rep))
            cl = pl_rep + rng.normal(0.0, ELLS[k], len(pl_rep))
            ok = (cs < S_B) & (cl >= 0.0) & (cl <= LAM_MAX)
            kids_l.append(cl[ok]); kids_s.append(cs[ok])
        gen_l = np.concatenate(kids_l) if kids_l else np.zeros(0)
        gen_s = np.concatenate(kids_s) if kids_s else np.zeros(0)
        all_l.append(gen_l); all_s.append(gen_s)
    return np.concatenate(all_l), np.concatenate(all_s)


def paired(a, b):
    """mean of (a - b) over wings; negative = a better (the Week 4 report's sign convention)."""
    labels = sorted(a)
    d = np.array([a[h] - b[h] for h in labels])
    return dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), median=float(np.median(d)),
                better=int((d < 0).sum()), of=len(d))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-extras", action="store_true",
                    help="champion + extended history bank only (no amplitude/latitude extras)")
    ap.add_argument("--nproc", type=int, default=int(os.environ.get("NPROC", "3")))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "hybrid_scoreboard1_report_ryan-gao.json"))
    ap.add_argument("--student", default=os.environ.get("BUTTERFLAI_STUDENT", "Ryan Gao"))
    args = ap.parse_args()
    started = time.time()
    extras = () if args.no_extras else BEST_EXTRAS
    spec = dict(CHAMPION_SPEC, extras=extras)
    assert protocol_fingerprint()["digest"] == "5e55384fbc54", "not the frozen Week 4 protocol"

    print("1/4 champion (Week 4 harness, run_variant) — the paired reference", flush=True)
    champ = run_variant(CHAMPION_SPEC)
    champ_rows = rows_of(champ)
    champ_nll = {h: float(champ_rows.loc[h, f"nll/yr ({HEADLINE})"]) for h in DEV_HEMICYCLES}
    print(f"    champion held-out {np.mean(list(champ_nll.values())):.4f} (director's machine: -29.0226)")

    print(f"2/4 in-sample base fit for the warm start: extras {extras or 'none'}", flush=True)
    q0, amp0, _ = in_sample_base(spec)

    print(f"3/4 nine fold fits: base + {N_CHANNELS}-channel history bank "
          f"(tau {TAU_DAYS} d x ell {ELL_DEG} deg, n < {N_CAP})", flush=True)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(args.nproc) as pool:
        folds = pool.starmap(fit_fold, [(spec, c, q0, amp0) for c in DEV_CYCLES])
    folds = {f["held_out"]: f for f in folds}
    for c, f in folds.items():
        print(f"    fold {c}: branching ratio {f['nu'].sum():.3f}, "
              f"top channels {sorted(zip(np.round(f['nu'], 3), CHANNEL_NAMES), reverse=True)[:3]}")

    print("4/4 held-out scoring on the frozen 201x241 mesh and on 401x481", flush=True)
    rows = {h: score_wing(folds[c], h) for c in DEV_CYCLES for h in CYCLE_UNITS[c]}
    fine = {h: score_wing(folds[c], h, FINE_MESH)["nll"] for c in DEV_CYCLES for h in CYCLE_UNITS[c]}
    nll = {h: r["nll"] for h, r in rows.items()}
    headline = float(np.mean(list(nll.values())))
    rng = np.random.default_rng(SEED + 400)
    plaus = []
    for h in CYCLE_UNITS[19]:
        lat_sim, s_sim = simulate_wing(folds[19], h, rng)
        plaus.append(dict(hemicycle=h, observed=rows[h]["n"], predicted=rows[h]["predicted"], simulated=len(s_sim)))
    count_error = float(np.mean([abs(100 * (p["predicted"] - p["observed"]) / p["observed"]) for p in plaus]))
    n_params = XModel(spec).n_params + N_CHANNELS
    report = dict(
        student=args.student,
        variant=variant_name(CHAMPION_SPEC) + ("+" + "+".join(extras) if extras else "")
        + f"+history_bank_{len(TAU_DAYS)}x{len(ELL_DEG)}",
        spec=dict(CHAMPION_SPEC, extras=list(extras),
                  history=dict(tau_days=list(TAU_DAYS), ell_deg=list(ELL_DEG), branching_cap=N_CAP,
                               parents="the scored wing's own strictly-past events, own hemisphere",
                               compensator="closed form")),
        question="champion + Week 6 history bank (channel set chosen on validation cycle 13 only)"
        + (" + two one-parameter base extras (r_mu, dur_q)" if extras else ""),
        kind="candidate (conditional intensity: uses the held-out wing's own past events)",
        fitted_parameters=int(n_params),
        held_out_nll_per_hemicycle_year=headline,
        between_hemicycle_spread=float(np.std(list(nll.values()), ddof=1)),
        per_hemicycle=nll,
        per_hemicycle_401x481=fine,
        held_out_nll_401x481=float(np.mean(list(fine.values()))),
        paired_vs_baseline=paired(nll, {h: float(rows_of(run_variant(BASELINE_SPEC)).loc[h, f"nll/yr ({HEADLINE})"])
                                        for h in DEV_HEMICYCLES}),
        paired_vs_champion=paired(nll, champ_nll),
        champion_per_hemicycle_this_machine=champ_nll,
        ks_median=float(np.median([r["ks"] for r in rows.values()])),
        ks_not_rejected=int(sum(r["ks_p"] > 0.05 for r in rows.values())),
        in_sample_nll=float(np.mean([f["in_nll"] for f in folds.values()])),
        in_sample_nll_note="mean over the 9 folds of the training-wing NLL per hemicycle-year (a history model has no single all-data fit)",
        fold_in_sample_nll={str(c): f["in_nll"] for c, f in folds.items()},
        branching_ratio={str(c): float(f["nu"].sum()) for c, f in folds.items()},
        count_error_percent=count_error,
        plausibility_cycle_19=plaus,
        protocol=dict(
            held_out_unit_contributed=["its own time origin",
                                       "its own strictly-past events (history term, own hemisphere)"],
            amplitude_source=HEADLINE,
            folds="leave-one-cycle-out over cycles 12-23 except 16, 20 and 22",
            withheld_cycles_touched=False),
        fingerprint=protocol_fingerprint(),
        seconds=float(time.time() - started))
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    pc = report["paired_vs_champion"]
    print(f"\nheld-out NLL {headline:.4f} nats per hemicycle-year (401x481: {report['held_out_nll_401x481']:.4f})")
    print(f"paired vs champion {-pc['mean']:+.4f} ± {pc['se']:.4f}, better in {pc['better']}/{pc['of']}; "
          f"KS median {report['ks_median']:.4f}; count error {count_error:.1f}% on cycle 19")
    print("report written to", args.out)


if __name__ == "__main__":
    main()
