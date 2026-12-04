#!/usr/bin/env python3
"""ButterflAI 2.0 · Scoreboard 1 (Week 4 protocol) · classical best model · Ryan Gao (ryansgao)

Reproduces, from the course data alone, the held-out score of the director's Week 4 champion with a few extra
one-number knobs (Part 2), under the Week 4 protocol unchanged: 9 leave-one-cycle-out folds over cycles
12-23 except the withheld 16, 20 and 22, 18 held-out hemicycles, area-record amplitude, frozen 201 x 241 mesh,
fingerprint 5e55384fbc54.

    python classical_best_model.py --repo /path/to/butterflai2 [--out DIR] [--no-champion]

--repo  a checkout of github.com/SwRI-IDEA-Lab/butterflai2 (reads data/ and legacy/ only, writes nothing there)
--out   where the caches and the report go (default: ./classical_out)

Part 1 is the director's harness, verbatim from weeks/week_04/04b_knob_proposals.solution.ipynb cells 4-21
(constants, data, amplitude, clock, loss, catalog, resolver, fitter, fingerprint, loco_v2, run_variant,
paired stats). Part 2 is the model. Part 3 fits it exactly as run_variant fits a candidate (3 sweeps in sample
warm-started from the baseline's amplitudes, then loco_v2 with 2 sweeps per fold), re-runs the director's
champion with his own run_variant for the paired comparison, and writes a Week 4-style report.
Runtime on a CPU without a GPU: about 20-35 minutes in total (one core is enough).
"""
import argparse
import os
import sys
import random
import subprocess
import pickle
from pathlib import Path

_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_parser.add_argument("--repo", required=True, help="a checkout of SwRI-IDEA-Lab/butterflai2")
_parser.add_argument("--out", default="classical_out", help="caches and the report go here")
_parser.add_argument("--no-champion", action="store_true", help="skip the champion re-run (no paired column)")
ARGS = _parser.parse_args()

import matplotlib
matplotlib.use("Agg")
REPO = Path(ARGS.repo).resolve()
DATA = REPO / "data"
DERIVED = Path(ARGS.out).resolve()
DERIVED.mkdir(parents=True, exist_ok=True)
LEGACY = REPO / "legacy"
sys.path.insert(0, str(LEGACY))
SEED = 42
random.seed(SEED)
import numpy as np
np.random.seed(SEED)

# =====================================================================================================
# Part 1 · the director's harness, verbatim (04b_knob_proposals.solution.ipynb cells 4-21)
# =====================================================================================================

# ==== 04b cell 4 ====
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

CACHE = DERIVED / "cache"   # its own cache: the student board must not see these
CACHE.mkdir(parents=True, exist_ok=True)

print(f"window s in [{S_A:+.1f}, {S_B:+.1f}] yr · domain |lat| in [0, {LAM_MAX:.0f}] deg · "
      f"mesh {N_S_2D} x {N_LAM_2D} · cache {CACHE}")

# ==== 04b cell 5 ====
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

# ==== 04b cell 6 ====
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

# ==== 04b cell 7 ====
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

# ==== 04b cell 8 ====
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

# ==== 04b cell 9 ====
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

# ==== 04b cell 10 ====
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

# ==== 04b cell 11 ====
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

# ==== 04b cell 12 ====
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

# ==== 04b cell 13 ====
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

# ==== 04b cell 14 ====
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

# ==== 04b cell 15 ====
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

# ==== 04b cell 16 ====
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

# ==== 04b cell 17 ====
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

# ==== 04b cell 18 ====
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

# ==== 04b cell 19 ====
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
            a_map = float(np.exp(amplitude_design([label], area_amplitude, amplitude_map) @ beta)[0])  # [0]: numpy>=2.5 refuses float() of a 1-element array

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

# ==== 04b cell 20 ====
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

# ==== 04b cell 21 ====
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

# =====================================================================================================
# Part 2 · the model: the director's champion plus 5 one-number knobs
# =====================================================================================================
# Every knob is one shared real number, fitted on training wings only, that is exactly 0 in the champion.
# Each is a function of the wing's own predicted amplitude a_h (L = ln(a_h / a_ref)) or of the belt's own
# latitude mu(s). Nothing reads the held-out wing's events beyond its own time origin (as in the protocol),
# and nothing reads the other hemisphere (decision #8).
#   r_mu    asymmetry slope in latitude: r(mu) = r * exp(a * z),  z = (mu(s) - 15) / 15
#   dur_q   amplitude-dependent envelope duration: g and the gate see x / (a_h / a_ref)^q
#   r_mu2   asymmetry curvature in latitude: r(mu) gains exp(b * z^2)
#   mua_q   amplitude-dependent drift start latitude: mu_a,h = mu_a * (a_h / a_ref)^q
#   r_q     amplitude-dependent asymmetry: r gains (a_h / a_ref)^q
CHAMPION_SPEC = dict(BASELINE_SPEC, shift="from_amplitude_1p", profile="asymmetric",
                     width="instantaneous", gate="tanh_x")
KNOBS = ('r_mu', 'dur_q', 'r_mu2', 'mua_q', 'r_q')
BEST_SPEC = dict(CHAMPION_SPEC, extras=KNOBS)


class BestModel(Model):
    """The champion's resolver, with the knobs appended to the shared vector (start 0 = the champion)."""

    def __init__(self, spec):
        super().__init__(spec)
        self.extras = tuple(spec.get("extras", ()))
        self.at_extra = {e: self.n_q + j for j, e in enumerate(self.extras)}
        self.n_q += len(self.extras)
        self.n_params = self.n_q + (len(self.wing_idx) + 1) * 18 + 1

    def unpack(self, q, c=1.0, a_ref=1.0):
        out = super().unpack(q, c, a_ref)
        out["extras"] = {e: float(q[self.at_extra[e]]) for e in self.extras}
        return out

    def intensity(self, label, a_hc, shared, wing_z=None):
        ex = shared["extras"]
        shape_p = list(self.shape_params(shared, label, wing_z))
        p, c, a_ref = shared["stages"], shared["c"], shared["a_ref"]
        shape_fn = self.shape["fn"]
        drift_fn, profile_fn = self.stage["drift"]["fn"], self.stage["profile"]["fn"]
        width_fn, gate_fn = self.stage["width"]["fn"], self.stage["gate"]["fn"]
        emit, shift_fn = self.stage["emission"]["fn"], self.stage["shift"]["fn"]
        tau = shift_fn(a_hc, a_ref, p["shift"])
        L = float(np.log(a_hc / a_ref))
        stretch = np.exp(ex["dur_q"] * L)          # envelope duration: weak wings run longer
        drift_p = list(p["drift"])
        drift_p[0] = drift_p[0] * np.exp(ex["mua_q"] * L)   # drift scale with amplitude

        def intensity_fn(abs_lat, s):
            s = np.asarray(s, dtype=float)
            x = s - tau - S_A
            g = shape_fn(x / stretch, shape_p)
            mu = drift_fn(s, drift_p)
            w = width_fn(mu, np.clip(a_hc * g, a_ref * 1e-4, None), p["width"], a_ref)
            z = (mu - 15.0) / 15.0
            r = p["profile"][0] * np.exp(ex["r_q"] * L) * np.exp(ex["r_mu"] * z) * np.exp(ex["r_mu2"] * z ** 2)
            prof = profile_fn(np.asarray(abs_lat, dtype=float) - mu, w, [r])
            field = a_hc * g * prof * gate_fn(mu, s, a_hc, p["gate"], x / stretch)
            return emit(field, c)

        return intensity_fn

    def sup(self, a_hc, shared):
        # every factor is still <= 1 at the peak of g, on the track, at profile 1: the champion's bound holds
        return self.stage["emission"]["sup"](a_hc, shared["c"])


# =====================================================================================================
# Part 3 · fit, score, compare, report
# =====================================================================================================
import unicodedata
from scipy.integrate import trapezoid

BEST_NAME = variant_name(CHAMPION_SPEC) + "__extras-" + "+".join(KNOBS)


def run_best(spec, name, question="", sweeps_in=3, sweeps_fold=2, mesh=MESH_2D):
    """run_variant, line for line, with BestModel in place of Model (run_variant builds Model(spec) itself)."""
    path = CACHE / f"{name}.json"
    if path.exists():
        with open(path) as handle:
            return json.load(handle)
    model = BestModel(spec)
    started = time.time()
    in_fit = fit_pooled_v2(EVENTS, DEV_HEMICYCLES, model, sweeps=sweeps_in,
                           amp_start=BASE_FIT["amplitudes"], mesh=mesh)
    held, fold_params = loco_v2(RAW_EVENTS, CYCLE_UNITS, T0_START, AREA_AMPLITUDE, model,
                                DEV_HEMICYCLES, q_start=in_fit["q"], amp_start=in_fit["amplitudes"],
                                sweeps=sweeps_fold, mesh=mesh, amplitude_map=spec.get("amplitude_map", "logA"))
    result = dict(
        name=name, spec={k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()},
        question=question, kind="candidate", conditional=model.conditional,
        n_q=model.n_q, n_params=model.n_params,
        in_sample=float(-in_fit["nll"] / (len(DEV_HEMICYCLES) * WINDOW_YEARS)),
        shared=dict(shape={str(k): float(v) for k, v in in_fit["shared"]["shape_shared"].items()},
                    stages={k: [float(x) for x in v] for k, v in in_fit["shared"]["stages"].items()},
                    extras={k: float(v) for k, v in in_fit["shared"]["extras"].items()},
                    c=float(in_fit["shared"]["c"]), a_ref=float(in_fit["shared"]["a_ref"])),
        amplitudes={h: float(v) for h, v in in_fit["amplitudes"].items()},
        q=[float(v) for v in in_fit["q"]],
        rows=held.reset_index().to_dict("records"), fold_params=fold_params,
        seconds=float(time.time() - started), fingerprint=protocol_fingerprint())
    with open(path, "w") as handle:
        json.dump(result, handle, indent=1)
    return result


def plausible(result, cycle, model_cls, seed_offset=400, mesh=MESH_2D):
    """Week 4 Task 42: the held-out fold's own intensity -> predicted count, latitude centroid and spread."""
    rows = []
    held_rows = rows_of(result)
    spec = dict(result["spec"])
    if "extras" in spec:
        spec["extras"] = tuple(spec["extras"])
    model = model_cls(spec)
    fold = result["fold_params"][str(cycle)]
    shared = model.unpack(np.array(fold["q"]), fold["c"], fold["a_ref"])
    for label in CYCLE_UNITS[cycle]:
        a_hc = float(held_rows.loc[label][f"a ({HEADLINE})"])
        intensity_fn = model.intensity(label, a_hc, shared, None)
        bound = model.sup(a_hc, shared)
        assert bound >= float(intensity_fn(mesh[1][:, None], mesh[0][None, :]).max()) - 1e-9
        lat_obs, s_obs = EVENTS[label]
        surface = intensity_fn(LAM_2D[:, None], S_2D[None, :])
        weight = trapezoid(surface, S_2D, axis=1)
        total = float(trapezoid(weight, LAM_2D))
        centroid = float(trapezoid(weight * LAM_2D, LAM_2D) / total)
        spread = float(np.sqrt(trapezoid(weight * (LAM_2D - centroid) ** 2, LAM_2D) / total))
        rows.append(dict(hemicycle=label, observed=len(lat_obs), predicted=total,
                         centroid_obs=float(np.mean(lat_obs)), centroid_model=centroid,
                         spread_obs=float(np.std(lat_obs, ddof=1)), spread_model=spread))
    return pd.DataFrame(rows).set_index("hemicycle")


def write_report(result, student, plausible_table, baseline, champion=None):
    """Week 4 Task 43's report, same keys, plus a paired column against the director's champion."""
    if result["fingerprint"]["digest"] != protocol_fingerprint()["digest"]:
        raise ValueError("scored under a different protocol than the frozen one")
    rows = rows_of(result)
    stats = paired_stats(result, baseline)
    count_error = 100 * (plausible_table["predicted"] - plausible_table["observed"]) / plausible_table["observed"]
    report = dict(
        student=student, variant=result["name"], spec=result["spec"], question=result["question"],
        kind=result["kind"], fitted_parameters=result["n_params"],
        held_out_nll_per_hemicycle_year=float(rows[f"nll/yr ({HEADLINE})"].mean()),
        between_hemicycle_spread=float(rows[f"nll/yr ({HEADLINE})"].std(ddof=1)),
        per_hemicycle={h: float(v) for h, v in rows[f"nll/yr ({HEADLINE})"].items()},
        paired_vs_baseline=dict(mean=stats["mean"], se=stats["se"], median=stats["median"],
                                better=stats["better"], of=stats["n"]),
        ks_median=float(rows[f"ks ({HEADLINE})"].median()),
        ks_not_rejected=int((rows[f"ks_p ({HEADLINE})"] > 0.05).sum()),
        in_sample_nll=-result["in_sample"],
        count_error_percent=float(count_error.abs().mean()),
        protocol=dict(held_out_unit_contributed=["its own time origin"], amplitude_source=HEADLINE,
                      folds="leave-one-cycle-out over cycles 12-23 except 16, 20 and 22",
                      withheld_cycles_touched=False),
        fingerprint=result["fingerprint"], seconds=result["seconds"])
    if champion is not None:
        ch = paired_stats(result, champion)
        report["paired_vs_champion"] = dict(
            champion=champion["name"], champion_held_out=float(rows_of(champion)[f"nll/yr ({HEADLINE})"].mean()),
            mean=ch["mean"], se=ch["se"], median=ch["median"], better=ch["better"], of=ch["n"],
            per_hemicycle={h: float(v) for h, v in ch["differences"].items()})
    report["fitted_values"] = dict(result["shared"])
    return report


if __name__ == "__main__":
    QUESTION = ("does the belt's asymmetry change with its latitude, and does a weak cycle's envelope last "
                "longer, once the champion is in?")
    baseline = run_variant(BASELINE_SPEC)
    champion = None if ARGS.no_champion else run_variant(CHAMPION_SPEC)
    best = run_best(BEST_SPEC, BEST_NAME, QUESTION)
    table = plausible(best, 19, BestModel)
    report = write_report(best, "Ryan Gao", table, baseline, champion)
    path = DERIVED / "classical_scoreboard1_report_ryan-gao.json"
    with open(path, "w") as handle:
        json.dump(report, handle, indent=1)
    print(f"\n{BEST_NAME}")
    print(f"   fitted parameters : {report['fitted_parameters']} (shared {best['n_q']} + 18 amplitudes + c)")
    print(f"   knobs             : " + ", ".join(f"{k} = {v:+.4f}" for k, v in best['shared']['extras'].items()))
    print(f"   held-out NLL      : {report['held_out_nll_per_hemicycle_year']:.4f} nats per hemicycle-year")
    print(f"   in-sample NLL     : {report['in_sample_nll']:.4f}")
    print(f"   KS median         : {report['ks_median']:.4f}, not rejected in {report['ks_not_rejected']} of 18")
    print(f"   count error       : {report['count_error_percent']:.1f}% on held-out cycle 19")
    if champion is not None:
        pc = report["paired_vs_champion"]
        print(f"   champion re-run   : {pc['champion_held_out']:.4f} (director's machine: -29.0226)")
        print(f"   paired vs champion: {-pc['mean']:+.4f} +/- {pc['se']:.4f} nats/yr, better on {pc['better']} of {pc['of']}")
    print(f"   fingerprint       : {report['fingerprint']['digest']}")
    print(f"   report            : {path}")
