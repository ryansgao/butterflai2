"""Judge's independent checks on the hybrid winner (fold 19 only, to keep it short):
1. future-leak probe: deleting a held-out wing's events after a cut must not change any earlier event's
   history row or log intensity;
2. finer-mesh rescore at 801x961 for the fold-19 wings;
3. physical plausibility on cycle 19 over 20 simulated draws: count, latitude centroid, latitude spread."""
import importlib.util, sys, json
import numpy as np

spec_ = importlib.util.spec_from_file_location("hyb", sys.argv[1])
H = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(H)

spec = dict(H.CHAMPION_SPEC, extras=H.BEST_EXTRAS)
q0, amp0, _ = H.in_sample_base(spec)
fold = H.fit_fold(spec, 19, q0, amp0)
out = dict(nu_sum=float(fold["nu"].sum()))

# 1. future-leak probe
probe = {}
for h in H.CYCLE_UNITS[19]:
    lat, s = H.held_events(h, fold["mu_b"])
    o = np.argsort(s, kind="stable"); lat, s = lat[o], s[o]
    Hfull = H.history_bank(lat, s)
    worst = 0.0
    fn, a_hc, _, _ = H.wing_intensity(fold, h)
    beta = H.beta_of(fold["nu"])
    lam_full = fn(lat, s) + Hfull @ beta
    for frac in (0.25, 0.5, 0.75):
        cut = s[int(frac * len(s))]
        keep = s < cut
        Hcut = H.history_bank(lat[keep], s[keep])
        lam_cut = fn(lat[keep], s[keep]) + Hcut @ beta
        worst = max(worst, float(np.max(np.abs(Hcut - Hfull[keep]))),
                    float(np.max(np.abs(lam_cut - lam_full[keep]))))
    probe[h] = worst
out["future_leak_max_abs_change"] = probe

# 2. finer mesh
fine2 = (np.linspace(H.S_A, H.S_B, 801), np.linspace(0.0, H.LAM_MAX, 961))
out["mesh"] = {h: dict(m201=H.score_wing(fold, h)["nll"], m401=H.score_wing(fold, h, H.FINE_MESH)["nll"],
                       m801=H.score_wing(fold, h, fine2)["nll"]) for h in H.CYCLE_UNITS[19]}

# 3. plausibility, 20 draws
rng = np.random.default_rng(H.SEED + 777)
pl = {}
for h in H.CYCLE_UNITS[19]:
    lat_o, s_o = H.held_events(h, fold["mu_b"])
    n, c, w = [], [], []
    for _ in range(20):
        l, s = H.simulate_wing(fold, h, rng)
        n.append(len(s)); c.append(float(np.mean(l))); w.append(float(np.std(l)))
    pl[h] = dict(observed_n=int(len(s_o)), sim_n_mean=float(np.mean(n)), sim_n_sd=float(np.std(n)),
                 observed_centroid=float(np.mean(lat_o)), sim_centroid=float(np.mean(c)),
                 observed_spread=float(np.std(lat_o)), sim_spread=float(np.mean(w)))
out["plausibility_19"] = pl
print("JUDGE", json.dumps(out, indent=1), flush=True)
