import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

sys.path.insert(0, "downloads")
sys.path.insert(0, "artifacts/file_generation/ttl=63d/intermediate")
import core, rom
import run_p0_fixes_v25 as p0

OUT_DIR = p0.OUT_DIR
t0 = time.perf_counter()

# 1. Extract exact frozen-cov MCMC + FOM RW stats from already-saved v25_mcmc_draws.npz
npz = np.load(os.path.join(OUT_DIR, "v25_mcmc_draws.npz"))
pooled, draws_rw, w_norm = npz["pooled"], npz["draws_rw"], npz["w_norm"]
mu_nls, wald_ci_same = npz["mu_nls"], npz["wald_ci_same"]
chains_3d = pooled.reshape(4, -1, 5)
rhats, b_ess, t_ess = p0.vehtari_diagnostics(chains_3d)
ess_is = float(1.0 / np.sum(w_norm ** 2))
kl_emp = float(-np.mean(np.log(np.maximum(len(w_norm) * w_norm, 1e-300))))
tv_emp = float(0.5 * np.sum(np.abs(w_norm - 1.0 / len(w_norm))))
max_w = float(np.max(w_norm))

pkeys = ["kappa", "theta", "sigma", "rho", "log_sig_eps"]
p_mc, shifts = {}, []
for i, k in enumerate(pkeys):
    em_m, em_s = float(pooled[:, i].mean()), float(pooled[:, i].std(ddof=1))
    rw_m = float(np.sum(w_norm * draws_rw[:, i]))
    rw_v = float(np.sum(w_norm * (draws_rw[:, i] - rw_m) ** 2) / max(1.0 - np.sum(w_norm ** 2), 1e-12))
    rw_s = float(np.sqrt(rw_v))
    sh = abs(rw_m - em_m) / em_s
    if i < 4:
        shifts.append(sh)
    p_mc[k] = {
        "em_mean": em_m, "em_sd": em_s,
        "em_cri95": [float(np.percentile(pooled[:, i], 2.5)), float(np.percentile(pooled[:, i], 97.5))],
        "fom_rw_mean": rw_m, "fom_rw_sd": rw_s,
        "split_rhat": float(rhats[i]), "bulk_ess": float(b_ess[i]), "tail_ess": float(t_ess[i]),
        "shift_in_sd": float(sh),
    }
print(f"Loaded v25_mcmc_draws.npz: max Rhat={max(rhats):.4f}, min bulk={min(b_ess):.0f}, min tail={min(t_ess):.0f}, "
      f"ESS_IS={ess_is:.1f}/160 ({100*ess_is/160:.1f}%), KL={kl_emp:.3f}, TV={tv_emp:.3f}, max_w={max_w:.4f}, max_shift={max(shifts):.3f} SD")

# 2. DCE Empirical P0 Upgrades
df = pd.read_csv("artifacts/file_generation/ttl=63d/intermediate/dce_soymeal_2024_clean_puts.csv")
dce_npz = np.load("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v8/dce_futures_opt_surrogate_data_v8.npz")
Phi_dce, _ = p0.build_pod_svd((dce_npz["A_tr"] - dce_npz["E_tr"]).T, m=16)
a_tr_d = (dce_npz["A_tr"] - dce_npz["E_tr"]) @ (p0.W_VEC[:, None] * Phi_dce)
a_va_d = (dce_npz["A_va"] - dce_npz["E_va"]) @ (p0.W_VEC[:, None] * Phi_dce)
psi_tr_d, psi_va_d = dce_npz["X_tr"][:, 0], dce_npz["X_va"][:, 0]
dce_bounds = (np.array([0.0, 0.5, 0.02, 0.15, -0.60]), np.array([1.0, 4.0, 0.08, 0.90, 0.60]))
dce_bundle = rom.train_mlp(
    dce_npz["X_tr"], a_tr_d / psi_tr_d[:, None], dce_npz["X_va"], a_va_d / psi_va_d[:, None],
    col_weights=np.ones(16), seed=42, hidden=(64, 64), adam_epochs=450, lr=3e-3,
    lbfgs_max_iter=180, reg=1e-9, input_bounds=dce_bounds,
    sample_weights=psi_tr_d ** 2, val_sample_weights=psi_va_d ** 2,
)
dce_lo = np.array([0.01, 0.5, 0.02, 0.15, -0.60])
dce_hi = np.array([0.25, 4.0, 0.08, 0.90, 0.60])
dce_x0 = np.array([0.045, 1.8, 0.04, 0.45, 0.05])
Phi_dce_2d = Phi_dce.reshape(len(p0.V_ROI), len(p0.X_ROI), 16)
dce_interps = [RegularGridInterpolator((p0.V_ROI, p0.X_ROI), Phi_dce_2d[:, :, k], method="linear", bounds_error=False, fill_value=None) for k in range(16)]

def eval_dce_rom(xi, sub_df, european_only=False):
    v0, k, th, s, rh = xi
    mu = (float(k), float(th), float(s), float(rh))
    preds = np.zeros(len(sub_df))
    taus, xs, Ks = sub_df["tau"].values, sub_df["x"].values, sub_df["K"].values
    for tau_u in np.unique(taus):
        mask = (taus == tau_u)
        x_u = xs[mask]
        eu_u = core.surface(np.array([v0]), x_u, float(tau_u), mu, r=0.02, q=0.02, cutoff=180.0, order=24).ravel()
        if european_only:
            preds[mask] = Ks[mask] * eu_u
        else:
            eta = float(tau_u) / 0.50
            xq = np.array([[eta, k, th, s, rh]])
            a_hat = eta * rom.predict_mlp(dce_bundle, xq)[0]
            pts_q = np.column_stack([np.full(len(x_u), v0), x_u])
            phi_q = np.column_stack([interp(pts_q) for interp in dce_interps])
            preds[mask] = Ks[mask] * np.maximum(eu_u + phi_q @ a_hat, np.maximum(1.0 - np.exp(x_u), 0.0))
    return preds

dates = sorted(df["date"].unique())
idx24 = np.linspace(0, len(dates) - 1, 24, dtype=int)
eu_rmses, am_rmses, fl_rmses = [], [], []
for di in idx24:
    sub = df[df["date"] == dates[di]].copy()
    y_m = sub["opt_settle"].values
    r_am = least_squares(lambda xi: eval_dce_rom(xi, sub, False) - y_m, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=45)
    r_eu = least_squares(lambda xi: eval_dce_rom(xi, sub, True) - y_m, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=45)
    am_rmses.append(float(np.sqrt(np.mean(r_am.fun ** 2))))
    eu_rmses.append(float(np.sqrt(np.mean(r_eu.fun ** 2))))
    sub_fl = sub[sub["opt_settle"] >= 2.0]
    if len(sub_fl) >= 15:
        r_fl = least_squares(lambda xi: eval_dce_rom(xi, sub_fl, False) - sub_fl["opt_settle"].values, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=45)
        fl_rmses.append(float(np.sqrt(np.mean(r_fl.fun ** 2))))

days_3exp = [d for d in dates if df[df["date"] == d]["tau"].nunique() >= 3]
idx_loeo = np.linspace(0, len(days_3exp) - 1, 24, dtype=int)
loeo_rom, loeo_eu = [], []
for di in idx_loeo:
    sub = df[df["date"] == days_3exp[di]].copy()
    taus_u = sorted(sub["tau"].unique())
    hold_tau = taus_u[len(taus_u) // 2]
    tr_sub, te_sub = sub[sub["tau"] != hold_tau], sub[sub["tau"] == hold_tau]
    opt_l = least_squares(lambda xi: eval_dce_rom(xi, tr_sub, False) - tr_sub["opt_settle"].values, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=45)
    loeo_rom.append(float(np.sqrt(np.mean((eval_dce_rom(opt_l.x, te_sub, False) - te_sub["opt_settle"].values) ** 2))))
    loeo_eu.append(float(np.sqrt(np.mean((eval_dce_rom(opt_l.x, te_sub, True) - te_sub["opt_settle"].values) ** 2))))

idx_nd = np.linspace(0, len(dates) - 2, 24, dtype=int)
nd_is, nd_oos = [], []
for di in idx_nd:
    sub0, sub1 = df[df["date"] == dates[di]].copy(), df[df["date"] == dates[di + 1]].copy()
    opt_0 = least_squares(lambda xi: eval_dce_rom(xi, sub0, False) - sub0["opt_settle"].values, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=45)
    nd_is.append(float(np.sqrt(np.mean(opt_0.fun ** 2))))
    nd_oos.append(float(np.sqrt(np.mean((eval_dce_rom(opt_0.x, sub1, False) - sub1["opt_settle"].values) ** 2))))

# Bounded-Prior Bayesian MCMC on 2024-03-15 (4x1,500 draws -> fast & valid at boundaries!)
sub_mar15 = df[df["date"] == "2024-03-15"].copy()
if len(sub_mar15) == 0:
    sub_mar15 = df[df["date"] == 20240315].copy()
y_m15 = sub_mar15["opt_settle"].values
opt_m15 = least_squares(lambda xi: eval_dce_rom(xi, sub_mar15, False) - y_m15, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=80)
sig_m15_init = float(np.sqrt(np.mean(opt_m15.fun ** 2)))
rng_m15 = np.random.default_rng(20240315)
m15_chains = []
for c in range(4):
    th = np.append(opt_m15.x, np.log(sig_m15_init))
    th[:5] = np.clip(th[:5] + np.array([0.002, 0.2, 0.002, 0.03, 0.04]) * rng_m15.standard_normal(5), dce_lo + 1e-4, dce_hi - 1e-4)
    p = eval_dce_rom(th[:5], sub_mar15, False)
    ll = p0.log_lik_gauss(p, y_m15, th[5])
    step_sd = np.array([0.0012, 0.35, 0.0025, 0.04, 0.05, 0.08])
    ch = np.zeros((1500, 6))
    for it in range(1500):
        pr = th + step_sd * rng_m15.standard_normal(6)
        if np.all(pr[:5] >= dce_lo) and np.all(pr[:5] <= dce_hi) and (-2.0 <= pr[5] <= 3.0):
            pp = eval_dce_rom(pr[:5], sub_mar15, False)
            llp = p0.log_lik_gauss(pp, y_m15, pr[5])
            if np.log(rng_m15.random()) < (llp - ll):
                th, ll = pr, llp
        ch[it] = th
    m15_chains.append(ch[500:])
m15_3d = np.stack(m15_chains, axis=0)
m15_rh, m15_be, _ = p0.vehtari_diagnostics(m15_3d)
m15_pool = m15_3d.reshape(-1, 6)
m15_names = ["v0", "kappa", "theta", "sigma", "rho", "log_sig_mkt"]
m15_stats = {
    nm: {
        "mean": float(m15_pool[:, i].mean()), "sd": float(m15_pool[:, i].std(ddof=1)),
        "cri95": [float(np.percentile(m15_pool[:, i], 2.5)), float(np.percentile(m15_pool[:, i], 97.5))],
        "rhat": float(m15_rh[i]), "bulk_ess": float(m15_be[i]),
    } for i, nm in enumerate(m15_names)
}
print(f"DCE 24d: Am ROM={np.mean(am_rmses):.3f} vs Pure-Eu={np.mean(eu_rmses):.3f} | Floor>=2.0={np.mean(fl_rmses):.3f}")
print(f"DCE LOEO (24d): mean={np.mean(loeo_rom):.3f} (med={np.median(loeo_rom):.3f}) | Next-Day OOS (24d): IS={np.mean(nd_is):.3f} -> OOS={np.mean(nd_oos):.3f} (med={np.median(nd_oos):.3f})")
print(f"DCE Mar15 Bounded-Prior MCMC max Rhat={max(m15_rh):.4f}")
for nm in m15_names[:5]:
    print(f"  {nm:5s}: mean={m15_stats[nm]['mean']:.4f}, 95% CrI=[{m15_stats[nm]['cri95'][0]:.4f}, {m15_stats[nm]['cri95'][1]:.4f}]")

out_json = os.path.join(OUT_DIR, "v25_p0_fixes.json")
res = json.load(open(out_json)) if os.path.exists(out_json) else {}
res["mcmc_frozen_and_rw"] = {
    "ess_is": ess_is, "ess_ratio_pct": 100.0 * ess_is / 160.0,
    "kl_emp": kl_emp, "tv_emp": tv_emp, "max_w": max_w,
    "max_shift_sd": float(max(shifts)),
    "nls_same_y_obs": {"mu_nls": mu_nls.tolist(), "wald_ci95_t59": wald_ci_same.tolist()},
    "params": p_mc,
}
res["dce_p0_upgrades"] = {
    "am_vs_eu_24d": {"am_rom_mean_rmse": float(np.mean(am_rmses)), "pure_eu_mean_rmse": float(np.mean(eu_rmses)), "floor_ge2_mean_rmse": float(np.mean(fl_rmses))},
    "loeo_24d": {"rom_mean_rmse": float(np.mean(loeo_rom)), "rom_median_rmse": float(np.median(loeo_rom)), "eu_mean_rmse": float(np.mean(loeo_eu))},
    "next_day_oos_24d": {"in_sample_mean_rmse": float(np.mean(nd_is)), "next_day_oos_mean_rmse": float(np.mean(nd_oos)), "next_day_oos_median_rmse": float(np.median(nd_oos))},
    "mar15_bounded_mcmc": {"n_quotes": int(len(sub_mar15)), "max_rhat": float(max(m15_rh)), "params": m15_stats},
}
with open(out_json, "w") as f:
    json.dump(res, f, indent=2)
print(f"Stage DCE done in {time.perf_counter()-t0:.1f}s -> {out_json}")
