import os, json, time, math
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "code"))

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import beta as beta_dist

import reference
import core
from paths import RESULTS_DIR, DATA_DIR

out = {}

# Helper: interpolate solution onto ROI evaluation grid (payoff-consistent lifting)
v_roi = np.linspace(0.01, 0.25, 25)
x_roi = np.linspace(-0.40, 0.40, 81)
VV, XX = np.meshgrid(v_roi, x_roi, indexing="ij")
pts = np.stack([VV.ravel(), XX.ravel()], axis=-1)
g_roi = reference.payoff(XX)

def eval_on_roi(res):
    op, saved, logs = res
    v, x = op.v, op.x
    U = saved[0.25]
    g_h = reference.payoff(x)[None, :]
    prem = U - g_h
    interp = RegularGridInterpolator((v, x), prem, bounds_error=False, fill_value=None)
    prem_roi = interp(pts).reshape(VV.shape)
    U_roi = g_roi + prem_roi
    # Monotonicity checks on native grid inside ROI
    vmask = (v >= 0.01) & (v <= 0.25)
    xmask = (x >= -0.40) & (x <= 0.40)
    U_sub = U[np.ix_(vmask, xmask)]
    g_sub = reference.payoff(x[xmask])[None, :]
    obst_viol = float(np.max(np.maximum(g_sub - U_sub, 0.0)))
    # Put price must be non-increasing in x (i.e. dU/dx <= 0)
    mono_x_viol = float(np.max(np.maximum(np.diff(U_sub, axis=1), 0.0)))
    return U_roi, obst_viol, mono_x_viol

# -------------------------------------------------------------------------
# 1. FOM Numerical Reliability Audit (Feller-violating, high correlation)
# -------------------------------------------------------------------------
mu_fv = (1.0, 0.03, 0.55, -0.75)  # 2*k*th = 0.06 << sigma^2 = 0.3025
t0 = time.perf_counter()

# 1a. Spatial convergence: (16,64), (32,128), (64,256) at dt=0.0025
res_16 = reference.solve(mu_fv, g=reference.Grid(nv=16, nx=64), T=0.25, dt=0.0025, outputs=[0.25], r=0.04, q=0.0)
res_32 = reference.solve(mu_fv, g=reference.Grid(nv=32, nx=128), T=0.25, dt=0.0025, outputs=[0.25], r=0.04, q=0.0)
res_64 = reference.solve(mu_fv, g=reference.Grid(nv=64, nx=256), T=0.25, dt=0.0025, outputs=[0.25], r=0.04, q=0.0)

U16, ov16, mv16 = eval_on_roi(res_16)
U32, ov32, mv32 = eval_on_roi(res_32)
U64, ov64, mv64 = eval_on_roi(res_64)

def errs(A, B):
    diff = A - B
    l2_abs = float(np.sqrt(np.mean(diff**2)))
    l2_rel = float(np.sqrt(np.mean(diff**2)) / np.sqrt(np.mean(B**2)))
    linf = float(np.max(np.abs(diff)))
    return dict(l2_abs=l2_abs, l2_rel=l2_rel, linf=linf)

# 1b. Temporal convergence on fixed (32,128): dt = 0.005, 0.0025, 0.00125
res_dt5 = reference.solve(mu_fv, g=reference.Grid(nv=32, nx=128), T=0.25, dt=0.005, outputs=[0.25], r=0.04, q=0.0)
res_dt125 = reference.solve(mu_fv, g=reference.Grid(nv=32, nx=128), T=0.25, dt=0.00125, outputs=[0.25], r=0.04, q=0.0)
U_dt5, _, _ = eval_on_roi(res_dt5)
U_dt125, _, _ = eval_on_roi(res_dt125)

# 1c. Domain truncation invariance: (vmax=1.0, x in [-1.5,1.5]) vs (vmax=1.5, x in [-2.0,2.0])
res_dom_big = reference.solve(mu_fv, g=reference.Grid(nv=48, nx=192, vmax=1.5, xmin=-2.0, xmax=2.0), T=0.25, dt=0.0025, outputs=[0.25], r=0.04, q=0.0)
U_big, ov_big, mv_big = eval_on_roi(res_dom_big)

out["fom_reliability_audit"] = {
    "mu_feller_violating": list(mu_fv),
    "feller_ratio_2kth_over_sig2": float(2 * 1.0 * 0.03 / 0.55**2),
    "spatial_16x64_vs_64x256": errs(U16, U64),
    "spatial_32x128_vs_64x256": errs(U32, U64),
    "temporal_dt005_vs_dt00125": errs(U_dt5, U_dt125),
    "temporal_dt0025_vs_dt00125": errs(U32, U_dt125),
    "domain_default_vs_expanded": errs(U32, U_big),
    "obstacle_violation_32x128": ov32,
    "mono_x_violation_32x128": mv32,
    "obstacle_violation_64x256": ov64,
    "mono_x_violation_64x256": mv64,
    "wall_s": time.perf_counter() - t0,
}

# -------------------------------------------------------------------------
# 2. Exact Clopper-Pearson 95% CIs for Conformal Coverage & Break-even Math
# -------------------------------------------------------------------------
def cp_ci(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo * 100, hi * 100]

out["conformal_binomial_cis"] = {
    "linf_112_of_120": {"pct": 112 / 120 * 100, "cp95_pct": cp_ci(112, 120)},
    "l2_113_of_120": {"pct": 113 / 120 * 100, "cp95_pct": cp_ci(113, 120)},
}

# Exact break-even & Prop 4(i) numerical curvature
d11 = json.loads((RESULTS_DIR / "v11_p0_upgrades_20261203.json").read_text())
smin_med = d11["calibration_identifiability"]["sigma_min_median"]
c_sc_est = smin_med ** 2  # local Gauss-Newton curvature sigma_min(J)^2
eps_test = 1.055e-4
R_F_typ = 63**0.5 * 5e-5  # noise-level residual norm ~ 3.97e-4
delta_F = eps_test * R_F_typ + 0.5 * eps_test**2
prop4_bound_correct = math.sqrt(4.0 * delta_F / c_sc_est)

out["arithmetic_and_prop4_audit"] = {
    "breakeven_table2_tau025": 100.19 / (1.22627 - 0.00590),
    "breakeven_20case_all_tau": 100.19 / (0.751965 - 0.006234),
    "ratio_of_medians_20case": 751.965 / 6.234,
    "dce_mae_pct_of_tick": 0.03747 / 0.5 * 100,
    "dce_p95_pct_of_tick": 0.10474 / 0.5 * 100,
    "panelB_fom_reduction_vs_direct_fom_pct": (1.0 - 69 / 139) * 100,
    "panelB_fom_reduction_vs_150_steps_pct": (1.0 - 69 / 150) * 100,
    "prop4_sigma_min_median": smin_med,
    "prop4_c_sc_gauss_newton": c_sc_est,
    "prop4_cond_median": d11["calibration_identifiability"]["cond_median"],
    "prop4_bound_corrected_4deltaF": prop4_bound_correct,
}

# -------------------------------------------------------------------------
# 3. DCE Empirical Early-Exercise Premium vs 0.5-CNY Tick Distribution
# -------------------------------------------------------------------------
import pandas as pd
df_dce = pd.read_csv(DATA_DIR / "dce_soymeal_2024_clean_puts.csv")
print("DCE clean puts columns:", list(df_dce.columns), "rows:", len(df_dce))
if "eep_cny" in df_dce.columns:
    eep = df_dce["eep_cny"].values
    out["dce_eep_tick_stats"] = {
        "n_quotes": int(len(eep)),
        "mean": float(np.mean(eep)),
        "median": float(np.median(eep)),
        "pct_gt_half_tick_025": float(np.mean(eep > 0.25) * 100),
        "pct_gt_one_tick_050": float(np.mean(eep > 0.50) * 100),
    }

with open(RESULTS_DIR / "v26_audit_fixes.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
