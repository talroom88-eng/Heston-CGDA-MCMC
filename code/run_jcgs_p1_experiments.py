"""
JCGS P1 Experiments:
1. 2024 DCE Box-Bound Sensitivity Audit (Nominal vs. Expanded Box on exact analytic
   European Heston futures-option model across the matched 24-day In-Sample, LOEO,
   and Next-Day OOS protocols — zero surrogate extrapolation bias).
2. JCGS Graphical Highlight: 2D (sigma, rho) Posterior Conformal-Gate Spatial Map
   & Gate-Ratio Density Diagnostic (fig_jcgs_p1_gate_map.pdf).
"""
import os
import json
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import DATA_DIR, FIG_DIR, RESULTS_DIR, ROOT_DIR, ensure_dirs
import core
import rom
import run_p0_fixes_v25 as p0

ensure_dirs()
t0 = time.perf_counter()

# ==============================================================================
# PART 1: DCE BOX-BOUND SENSITIVITY AUDIT (Nominal vs. Expanded Box)
# ==============================================================================
df = pd.read_csv(DATA_DIR / "dce_soymeal_2024_clean_puts.csv")
dates = sorted(df["date"].unique())
idx24 = np.linspace(0, len(dates) - 1, 24, dtype=int)
days_3exp = [d for d in dates if df[df["date"] == d]["tau"].nunique() >= 3]
idx_loeo = np.linspace(0, len(days_3exp) - 1, 24, dtype=int)
idx_nd = np.linspace(0, len(dates) - 2, 24, dtype=int)

box_nom = (np.array([0.01, 0.5, 0.02, 0.15, -0.60]), np.array([0.25, 4.0, 0.08, 0.90, 0.60]))
box_exp = (np.array([0.005, 0.05, 0.005, 0.05, -0.95]), np.array([0.40, 12.0, 0.25, 2.50, 0.95]))
x0 = np.array([0.045, 1.8, 0.04, 0.45, 0.05])


def eval_eu_dce(xi, sub_df):
    v0, k, th, s, rh = xi
    mu = (float(k), float(th), float(s), float(rh))
    preds = np.zeros(len(sub_df))
    taus, xs, Ks = sub_df["tau"].values, sub_df["x"].values, sub_df["K"].values
    for tau_u in np.unique(taus):
        mask = taus == tau_u
        eu_u = core.surface(np.array([v0]), xs[mask], float(tau_u), mu, r=0.02, q=0.02, cutoff=180.0, order=24).ravel()
        preds[mask] = Ks[mask] * eu_u
    return preds


def run_box_audit(bounds, name):
    lo, hi = bounds
    is_rmses, hits = [], np.zeros(5, dtype=int)
    for di in idx24:
        sub = df[df["date"] == dates[di]]
        y_m = sub["opt_settle"].values
        opt = least_squares(lambda xi: eval_eu_dce(xi, sub) - y_m, x0, bounds=(lo, hi), max_nfev=60)
        is_rmses.append(float(np.sqrt(np.mean(opt.fun ** 2))))
        tol = 1e-3 * (hi - lo)
        hits += ((opt.x <= lo + tol) | (opt.x >= hi - tol)).astype(int)

    loeo_rmses = []
    for di in idx_loeo:
        sub = df[df["date"] == days_3exp[di]]
        taus_u = sorted(sub["tau"].unique())
        hold_tau = taus_u[len(taus_u) // 2]
        tr_sub, te_sub = sub[sub["tau"] != hold_tau], sub[sub["tau"] == hold_tau]
        opt = least_squares(lambda xi: eval_eu_dce(xi, tr_sub) - tr_sub["opt_settle"].values, x0, bounds=(lo, hi), max_nfev=60)
        loeo_rmses.append(float(np.sqrt(np.mean((eval_eu_dce(opt.x, te_sub) - te_sub["opt_settle"].values) ** 2))))

    nd_is, nd_oos = [], []
    for di in idx_nd:
        sub0, sub1 = df[df["date"] == dates[di]], df[df["date"] == dates[di + 1]]
        opt = least_squares(lambda xi: eval_eu_dce(xi, sub0) - sub0["opt_settle"].values, x0, bounds=(lo, hi), max_nfev=60)
        nd_is.append(float(np.sqrt(np.mean(opt.fun ** 2))))
        nd_oos.append(float(np.sqrt(np.mean((eval_eu_dce(opt.x, sub1) - sub1["opt_settle"].values) ** 2))))

    pnames = ["v0", "kappa", "theta", "sigma", "rho"]
    out = {
        "bounds_lo": lo.tolist(),
        "bounds_hi": hi.tolist(),
        "in_sample_24d_mean_rmse": float(np.mean(is_rmses)),
        "in_sample_24d_median_rmse": float(np.median(is_rmses)),
        "bound_hit_pct": {pnames[j]: float(100.0 * hits[j] / 24.0) for j in range(5)},
        "loeo_24d_mean_rmse": float(np.mean(loeo_rmses)),
        "loeo_24d_median_rmse": float(np.median(loeo_rmses)),
        "next_day_is_mean_rmse": float(np.mean(nd_is)),
        "next_day_oos_mean_rmse": float(np.mean(nd_oos)),
        "next_day_oos_median_rmse": float(np.median(nd_oos)),
    }
    print(
        f"[DCE {name:8s}] IS={out['in_sample_24d_mean_rmse']:.3f} | LOEO={out['loeo_24d_mean_rmse']:.3f} "
        f"(med {out['loeo_24d_median_rmse']:.3f}) | Next-Day OOS={out['next_day_oos_mean_rmse']:.3f} "
        f"(med {out['next_day_oos_median_rmse']:.3f}) | hits={out['bound_hit_pct']}",
        flush=True,
    )
    return out


dce_p1 = {
    "nominal_box": run_box_audit(box_nom, "Nominal"),
    "expanded_box": run_box_audit(box_exp, "Expanded"),
}
with open(RESULTS_DIR / "v29_jcgs_p1_dce_box.json", "w") as f:
    json.dump(dce_p1, f, indent=2)

# ==============================================================================
# PART 2: JCGS GRAPHICAL HIGHLIGHT — 2D (sigma, rho) CONFORMAL GATE DIAGNOSTIC
# ==============================================================================
p0_json = json.load(open(RESULTS_DIR / "v28_jcgs_p0_mcmc.json"))
q_rms_95 = p0_json["setup"]["q_rms_95"]
phys_scale = p0_json["setup"]["phys_scale"]
chains = np.load(RESULTS_DIR / "v28_jcgs_p0_chains.npz")

cg_draws = chains["cg_da_4.4"].reshape(-1, 5)
cg_wconf = chains["cg_da_wconf"].reshape(-1)
cg_byp = chains["cg_da_bypass"].reshape(-1)
fom_draws = chains["direct_fom"].reshape(-1, 5)

# Rebuild the exact N_tr=32 ensemble to evaluate the 2D (sigma, rho) conformal field
npz_path = ROOT_DIR.parent / "artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz"
data4d = np.load(npz_path)
n_pos, n_tr = 10, 32
X_tr = data4d["X_tr"][: n_tr * n_pos]
A_tr = data4d["A_tr"][: n_tr * n_pos]
E_tr = data4d["E_tr"][: n_tr * n_pos]
Phi_eu, _ = p0.build_pod_svd((A_tr - E_tr).T, m=16)
eu_ens = [
    p0.fit_eu_anchored(X_tr, A_tr, E_tr, data4d["X_va"], data4d["A_va"], data4d["E_va"], Phi_eu, seed=42 + 100 * m)
    for m in range(5)
]

kap_fix, th_fix = float(np.mean(fom_draws[:, 0])), float(np.mean(fom_draws[:, 1]))
sig_grid = np.linspace(0.485, 0.520, 26)
rho_grid = np.linspace(-0.848, -0.785, 26)
S_g, R_g = np.meshgrid(sig_grid, rho_grid)
C_ratio = np.zeros_like(S_g)
for i in range(S_g.shape[0]):
    for j in range(S_g.shape[1]):
        _, sd = p0.eval_eu_quotes_ens(eu_ens, np.array([kap_fix, th_fix, S_g[i, j], R_g[i, j]]))
        w_c2 = q_rms_95 * float(np.sqrt(np.mean(sd ** 2)))
        C_ratio[i, j] = w_c2 / phys_scale

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.8,
    "axes.titlesize": 9.2,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65), dpi=300)
fig.subplots_adjust(wspace=0.30, bottom=0.16, top=0.88, left=0.07, right=0.97)

# Panel (a): 2D (sigma, rho) conformal-ratio field + gate contours + MCMC draws
cf = ax1.contourf(S_g, R_g, C_ratio, levels=16, cmap="YlOrRd", alpha=0.72)
cbar = fig.colorbar(cf, ax=ax1, pad=0.02, fraction=0.048)
cbar.set_label(r"$w_{\mathrm{conf},2}(\mu) / (\sigma_\varepsilon / \sqrt{n})$", fontsize=8.0)

cs = ax1.contour(S_g, R_g, C_ratio, levels=[4.10, 4.40], colors=["#0b6623", "#111111"], linestyles=["--", "-"], linewidths=[1.5, 1.3])
ax1.clabel(cs, fmt={4.10: r"$c_{\mathrm{gate}}=4.10$", 4.40: r"$4.40$"}, fontsize=7.2, inline=True)

m_da = ~cg_byp
m_bp = cg_byp
ax1.scatter(cg_draws[m_da, 2], cg_draws[m_da, 3], s=14, c="#1f77b4", alpha=0.65, edgecolors="white", linewidths=0.25, label=r"$G=1$ (DA-screened)", zorder=4)
ax1.scatter(cg_draws[m_bp, 2], cg_draws[m_bp, 3], s=18, c="#d62728", marker="^", alpha=0.85, edgecolors="black", linewidths=0.3, label=r"$G=0$ (FOM bypass)", zorder=5)
ax1.scatter([0.51], [-0.82], s=70, c="gold", marker="*", edgecolors="black", linewidths=0.7, label=r"True $\mu_{\mathrm{FV}}$", zorder=6)

ax1.set_xlabel(r"Vol-of-vol $\sigma$")
ax1.set_ylabel(r"Spot--variance correlation $\rho$")
ax1.set_title(r"(a) 2D $(\sigma,\rho)$ conformal gate map & MCMC transitions")
ax1.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1)

# Panel (b): Physical-scale ratio distribution along chain + surgical tail bypass
ratios = cg_wconf / phys_scale
bins = np.linspace(3.95, 4.95, 24)
ax2.hist(ratios[m_da], bins=bins, color="#1f77b4", alpha=0.65, edgecolor="white", label=r"$G=1$ (DA-screened draws)")
ax2.hist(ratios[m_bp], bins=bins, color="#d62728", alpha=0.72, edgecolor="white", label=r"$G=0$ (Exact FOM bypass)")
ax2.axvline(4.10, color="#0b6623", ls="--", lw=1.4, label=r"Peak gate $c_{\mathrm{gate}}=4.10$")
ax2.axvline(4.40, color="#111111", ls="-", lw=1.3, label=r"Logged chain gate $c_{\mathrm{gate}}=4.40$")
ax2.set_xlabel(r"Physical-scale conformal ratio $w_{\mathrm{conf},2}(\mu_t) / (\sigma_\varepsilon / \sqrt{n})$")
ax2.set_ylabel("Post-burn-in draw count")
ax2.set_title(r"(b) Surgical isolation of high-uncertainty tail ($G=0$)")
ax2.grid(True, ls=":", alpha=0.45)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

out_pdf = FIG_DIR / "fig_jcgs_p1_gate_map.pdf"
out_png = "/tmp/fig_jcgs_p1_gate_map.png"
fig.savefig(out_pdf, bbox_inches="tight")
fig.savefig(out_png, bbox_inches="tight", dpi=180)
print(f"Saved {out_pdf} and v29_jcgs_p1_dce_box.json in {time.perf_counter()-t0:.1f}s!", flush=True)
