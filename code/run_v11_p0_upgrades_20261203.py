import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
"""
v11 (20261203) P0 & P1 Upgrades Script:
  1. P1-1: Extended POD rank projection tail (m in {4, 8, 16, 24, 32, 48}).
  2. P0-4 & P0-5: Synthetic calibration Jacobian identifiability (SVD, sigma_min, kappa),
     synthetic quote noise robustness (4 noise levels x 50 cases), and multi-start robustness (5 starts x 10 cases).
  3. P1-4: Exercise-boundary threshold sensitivity ({1e-4, 2e-4, 5e-4}).
  4. P0-2: Near-expiry training window sensitivity (tau_min in {0.025, 0.0125, 0.00625}, 3 seeds each).
  5. P0-6, P0-7 & P1-6: Matched-date 6-day empirical timing comparison (exact same 6 dates as direct FOM),
     exact DCE data attrition funnel & monthly distribution, and daily calibrated parameter boundary-hit rates.
  6. Generates publication figure: fig_20261203_v11/identifiability_noise_20261203_v11.png.
"""
import os, sys, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.path.insert(0, "downloads")
sys.path.insert(0, "artifacts/file_generation/ttl=63d/intermediate")

import core, reference, rom

OUT_DIR = "artifacts/file_generation/ttl=63d/intermediate/exp_20261203_v11"
FIG_DIR = "artifacts/file_generation/ttl=63d/intermediate/fig_20261203_v11"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

V_ROI = np.linspace(0.01, 0.25, 25)
X_ROI = np.linspace(-0.35, 0.35, 71)
VV, XX = np.meshgrid(V_ROI, X_ROI, indexing="ij")
PTS = np.column_stack([VV.ravel(), XX.ravel()])
W_VEC = rom.trapezoid_weights_nonuniform(V_ROI, X_ROI)
W_SQRT = np.sqrt(W_VEC)
G_ROI_2D = np.tile(np.maximum(1.0 - np.exp(X_ROI), 0.0), (len(V_ROI), 1))
G_ROI = G_ROI_2D.ravel()

BOX_4D = np.array([[0.9, 1.4], [0.025, 0.045], [0.38, 0.52], [-0.85, -0.25]])
BOX_LO, BOX_HI = BOX_4D[:, 0], BOX_4D[:, 1]
BOX_W = BOX_HI - BOX_LO
T_MAX = 0.25

CAL_TAUS = np.array([0.0625, 0.1375, 0.25])
CAL_VS = np.array([0.03, 0.06, 0.12])
CAL_XS = np.array([-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10])
CAL_V_IDX = [int(np.argmin(np.abs(V_ROI - v))) for v in CAL_VS]
CAL_X_IDX = [int(np.argmin(np.abs(X_ROI - x))) for x in CAL_XS]
CAL_NODE_IDX = [iv * len(X_ROI) + ix for iv in CAL_V_IDX for ix in CAL_X_IDX]


def norm_w(z):
    return np.sqrt(np.sum((z ** 2) * W_VEC, axis=-1))


def rel_w(pred, ref):
    return norm_w(pred - ref) / norm_w(ref)


def build_pod_svd(S, m=16):
    # S shape: (M, N)
    Sw = S * W_SQRT[:, None]
    U, s, _ = np.linalg.svd(Sw, full_matrices=False)
    Phi = U[:, :m] / W_SQRT[:, None]
    return Phi, s


def fit_eu_anchored(X_tr, A_tr, E_tr, X_va, A_va, E_va, Phi, reg=1e-9, seed=42, lbfgs_iter=180):
    # X_tr[:, 0] is already eta = tau / 0.25
    a_tr = (A_tr - E_tr) @ (W_VEC[:, None] * Phi)
    a_va = (A_va - E_va) @ (W_VEC[:, None] * Phi)
    psi_tr = X_tr[:, 0]
    psi_va = X_va[:, 0]
    b_tr = a_tr / psi_tr[:, None]
    b_va = a_va / psi_va[:, None]
    bounds = (
        np.array([0.0, BOX_LO[0], BOX_LO[1], BOX_LO[2], BOX_LO[3]]),
        np.array([1.0, BOX_HI[0], BOX_HI[1], BOX_HI[2], BOX_HI[3]]),
    )
    bundle = rom.train_mlp(
        X_tr, b_tr, X_va, b_va,
        col_weights=np.ones(Phi.shape[1]),
        seed=seed, hidden=(64, 64),
        adam_epochs=450, lr=3e-3, lbfgs_max_iter=lbfgs_iter,
        reg=reg, input_bounds=bounds,
        sample_weights=psi_tr ** 2,
        val_sample_weights=psi_va ** 2,
    )
    return {"bundle": bundle, "Phi": Phi}


def eval_eu_quotes(mod, mu):
    Phi_q = mod["Phi"][CAL_NODE_IDX, :]
    out = []
    for tau in CAL_TAUS:
        eta = float(tau) / T_MAX
        xq = np.array([[eta, mu[0], mu[1], mu[2], mu[3]]])
        a_hat = eta * rom.predict_mlp(mod["bundle"], xq)[0]
        res_q = Phi_q @ a_hat
        eu_q, _ = core.converged_surface(CAL_VS, CAL_XS, float(tau), tuple(mu), r=0.04, q=0.0, tol=2e-8)
        out.append(eu_q.ravel() + res_q)
    return np.concatenate(out)


def solve_extra_near_expiry(args):
    idx, mu = args
    taus = [0.00625, 0.0125]
    g = reference.Grid(nv=32, nx=128)
    op, saved, _ = reference.solve(tuple(mu), g, T=0.0125, dt=0.0025, outputs=taus, tol=1e-9)
    g_native = np.tile(reference.payoff(op.x), (len(op.v), 1))
    A_list, E_list = [], []
    for t in taus:
        diff_interp = RegularGridInterpolator(
            (op.v, op.x), saved[t] - g_native, method="linear"
        )(PTS).reshape(VV.shape)
        a = (G_ROI_2D + diff_interp).ravel()
        e, _ = core.converged_surface(V_ROI, X_ROI, float(t), tuple(mu), r=0.04, q=0.0, tol=2e-8)
        A_list.append(a)
        E_list.append(e.ravel())
    return idx, np.array(A_list), np.array(E_list)


def extract_boundary(u_field, thresh=2e-4):
    excess = u_field - G_ROI_2D
    S_star = np.full(len(V_ROI), np.nan)
    neg_idx = np.where(X_ROI < 0.0)[0]
    for iv in range(len(V_ROI)):
        row = excess[iv, neg_idx]
        hits = np.where(row > thresh)[0]
        if len(hits) > 0 and hits[0] > 0:
            k = hits[0]
            e0, e1 = row[k - 1], row[k]
            x0, x1 = X_ROI[neg_idx[k - 1]], X_ROI[neg_idx[k]]
            frac = (thresh - e0) / max(e1 - e0, 1e-15)
            S_star[iv] = np.exp(x0 + frac * (x1 - x0))
    return S_star


def main():
    t0_all = time.time()
    results = {}

    d4 = np.load("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz")
    p_tr, p_te = d4["p_tr"], d4["p_te"]
    X_tr, A_tr, E_tr = d4["X_tr"], d4["A_tr"], d4["E_tr"]
    X_va, A_va, E_va = d4["X_va"], d4["A_va"], d4["E_va"]
    X_te, A_te, E_te = d4["X_te"], d4["A_te"], d4["E_te"]
    X_ex, A_ex, E_ex = d4["X_ex"], d4["A_ex"], d4["E_ex"]

    print("X_tr[:,0] unique (eta):", np.unique(np.round(X_tr[:, 0], 4)))
    print("X_te[:,0] unique (eta):", np.unique(np.round(X_te[:, 0], 4)))

    # =========================================================================
    # PART 1: P1-1 Extended POD Rank Projection Tail (m in {4, 8, 16, 24, 32, 48})
    # =========================================================================
    print("[1/5] Computing extended POD rank projection tail (m=4..48)...")
    A_tr48, E_tr48 = A_tr[:480], E_tr[:480]
    Phi_eu48, _ = build_pod_svd((A_tr48 - E_tr48).T, m=48)
    Phi_pf48, _ = build_pod_svd((A_tr48 - G_ROI[None, :]).T, m=48)
    Phi_fp48, _ = build_pod_svd(A_tr48.T, m=48)

    Y_eu_te = A_te - E_te
    Y_pf_te = A_te - G_ROI[None, :]
    Y_fp_te = A_te
    A_te_norm = norm_w(A_te)
    Y_eu_ex = A_ex - E_ex
    A_ex_norm = norm_w(A_ex)

    rank_tail = {}
    for m in [4, 8, 16, 24, 32, 48]:
        def proj_stats(Y, Phi_m, denom):
            coef = Y @ (W_VEC[:, None] * Phi_m)
            rec = coef @ Phi_m.T
            errs = norm_w(Y - rec) / denom
            return {
                "rms": float(np.sqrt(np.mean(errs ** 2))),
                "mean": float(np.mean(errs)),
                "p90": float(np.percentile(errs, 90)),
                "max": float(np.max(errs)),
            }
        rank_tail[str(m)] = {
            "full_in": proj_stats(Y_fp_te, Phi_fp48[:, :m], A_te_norm),
            "payoff_in": proj_stats(Y_pf_te, Phi_pf48[:, :m], A_te_norm),
            "eu_in": proj_stats(Y_eu_te, Phi_eu48[:, :m], A_te_norm),
            "eu_out": proj_stats(Y_eu_ex, Phi_eu48[:, :m], A_ex_norm),
        }
    results["pod_rank_tail"] = rank_tail
    print("  m=4..48 EU in-box RMS:", {m: f"{rank_tail[str(m)]['eu_in']['rms']:.3e}" for m in [4, 8, 16, 24, 32, 48]})

    # =========================================================================
    # PART 2: P0-4 & P0-5 Calibration Identifiability, Quote Noise, Multi-Start
    # =========================================================================
    print("[2/5] Training 200-traj EU-anchored surrogate & running P0-4/P0-5 calibration diagnostics...")
    Phi_eu200, _ = build_pod_svd((A_tr - E_tr).T, m=16)
    mod200 = fit_eu_anchored(X_tr, A_tr, E_tr, X_va, A_va, E_va, Phi_eu200, reg=1e-9, seed=42, lbfgs_iter=180)

    # Exact 63 FOM quotes for first 50 test trajectories (note X_te[:,0] is eta = tau/0.25)
    quotes_50 = []
    for ic in range(50):
        sl = slice(ic * 11, (ic + 1) * 11)
        eta_case = X_te[sl, 0]
        A_case = A_te[sl]
        q_list = []
        for tau in CAL_TAUS:
            it = int(np.argmin(np.abs(eta_case - tau / T_MAX)))
            q_list.append(A_case[it, CAL_NODE_IDX])
        quotes_50.append(np.concatenate(q_list))
    quotes_50 = np.array(quotes_50)

    # 2a. Scaled Jacobian SVD & condition number across 50 cases
    smin_list, smax_list, cond_list, v_min_abs = [], [], [], []
    eps_j = 1e-4
    for ic in range(50):
        mu_star = p_te[ic].copy()
        J = np.zeros((63, 4))
        for j in range(4):
            h = eps_j * BOX_W[j]
            mp = mu_star.copy(); mp[j] = min(BOX_HI[j], mu_star[j] + h)
            mm = mu_star.copy(); mm[j] = max(BOX_LO[j], mu_star[j] - h)
            J[:, j] = (eval_eu_quotes(mod200, mp) - eval_eu_quotes(mod200, mm)) / (mp[j] - mm[j])
        Js = J * BOX_W[None, :]
        _, sv, Vt = np.linalg.svd(Js, full_matrices=False)
        smin_list.append(float(sv[-1]))
        smax_list.append(float(sv[0]))
        cond_list.append(float(sv[0] / sv[-1]))
        v_min_abs.append(np.abs(Vt[-1]).tolist())

    v_min_mean = np.mean(v_min_abs, axis=0)
    ident_stats = {
        "n_cases": 50,
        "sigma_min_median": float(np.median(smin_list)),
        "sigma_min_p10": float(np.percentile(smin_list, 10)),
        "sigma_min_min": float(np.min(smin_list)),
        "sigma_min_max": float(np.max(smin_list)),
        "cond_median": float(np.median(cond_list)),
        "cond_p90": float(np.percentile(cond_list, 90)),
        "cond_min": float(np.min(cond_list)),
        "cond_max": float(np.max(cond_list)),
        "weakest_dir_mean_abs_weights": {
            "kappa": float(v_min_mean[0]),
            "theta": float(v_min_mean[1]),
            "sigma": float(v_min_mean[2]),
            "rho": float(v_min_mean[3]),
        },
        "cond_all": cond_list,
        "smin_all": smin_list,
    }
    print(f"  Jacobian cond median={ident_stats['cond_median']:.1f}, P90={ident_stats['cond_p90']:.1f}, max={ident_stats['cond_max']:.1f}")
    print(f"  sigma_min median={ident_stats['sigma_min_median']:.4e}, weakest dir={ident_stats['weakest_dir_mean_abs_weights']}")

    # 2b. Synthetic quote noise robustness (4 noise levels x 50 cases)
    noise_levels = [0.0, 5e-5, 1e-4, 2.5e-4]
    rng = np.random.default_rng(20261203)
    mu0 = np.array([1.15, 0.035, 0.45, -0.55])
    noise_results = {}
    clean_case_errs = None
    for nl in noise_levels:
        perrs, comp_errs, qrmses = [], [], []
        for ic in range(50):
            q_obs = quotes_50[ic] + (rng.normal(0.0, nl, size=63) if nl > 0 else 0.0)
            res = least_squares(lambda m: eval_eu_quotes(mod200, m) - q_obs, mu0, bounds=(BOX_LO, BOX_HI), xtol=1e-9, ftol=1e-9)
            rel_c = np.abs(res.x - p_te[ic]) / np.abs(p_te[ic])
            perrs.append(float(np.mean(rel_c) * 100.0))
            comp_errs.append((rel_c * 100.0).tolist())
            qrmses.append(float(np.sqrt(np.mean(res.fun ** 2))))
        if nl == 0.0:
            clean_case_errs = perrs
        comp_arr = np.array(comp_errs)
        noise_results[f"{nl:.1e}"] = {
            "noise_std": nl,
            "mean_pct": float(np.mean(perrs)),
            "median_pct": float(np.median(perrs)),
            "p90_pct": float(np.percentile(perrs, 90)),
            "max_pct": float(np.max(perrs)),
            "quote_rmse_mean": float(np.mean(qrmses)),
            "per_param_mean_pct": {
                "kappa": float(np.mean(comp_arr[:, 0])),
                "theta": float(np.mean(comp_arr[:, 1])),
                "sigma": float(np.mean(comp_arr[:, 2])),
                "rho": float(np.mean(comp_arr[:, 3])),
            },
        }
        print(f"  Noise {nl:.1e}: mean={np.mean(perrs):.2f}%, med={np.median(perrs):.2f}%, P90={np.percentile(perrs, 90):.2f}%, [k,th,sig,rho]={np.round(comp_arr.mean(0), 2)}")

    # 2c. Multi-start robustness (5 starts x 10 cases, clean + 1e-4 noise)
    starts = [
        mu0,
        BOX_LO + 0.15 * BOX_W,
        BOX_LO + 0.85 * BOX_W,
        np.array([BOX_LO[0] + 0.2 * BOX_W[0], BOX_LO[1] + 0.8 * BOX_W[1], BOX_LO[2] + 0.2 * BOX_W[2], BOX_LO[3] + 0.8 * BOX_W[3]]),
        np.array([BOX_LO[0] + 0.8 * BOX_W[0], BOX_LO[1] + 0.2 * BOX_W[1], BOX_LO[2] + 0.8 * BOX_W[2], BOX_LO[3] + 0.2 * BOX_W[3]]),
    ]
    ms_spreads_clean, ms_spreads_noisy = [], []
    rng_ms = np.random.default_rng(999)
    for ic in range(10):
        sols_c, sols_n = [], []
        q_noisy = quotes_50[ic] + rng_ms.normal(0.0, 1e-4, size=63)
        for st in starts:
            rc = least_squares(lambda m: eval_eu_quotes(mod200, m) - quotes_50[ic], st, bounds=(BOX_LO, BOX_HI), xtol=1e-9, ftol=1e-9)
            rn = least_squares(lambda m: eval_eu_quotes(mod200, m) - q_noisy, st, bounds=(BOX_LO, BOX_HI), xtol=1e-9, ftol=1e-9)
            sols_c.append(rc.x)
            sols_n.append(rn.x)
        sols_c, sols_n = np.array(sols_c), np.array(sols_n)
        ms_spreads_clean.append(float(np.max((sols_c.max(0) - sols_c.min(0)) / BOX_W)))
        ms_spreads_noisy.append(float(np.max((sols_n.max(0) - sols_n.min(0)) / BOX_W)))

    results["calibration_identifiability"] = ident_stats
    results["calibration_identifiability"]["clean_case_errs_pct"] = clean_case_errs
    results["calibration_noise"] = noise_results
    results["calibration_multistart"] = {
        "n_cases": 10, "n_starts": 5,
        "clean_max_box_spread_max": float(np.max(ms_spreads_clean)),
        "clean_max_box_spread_median": float(np.median(ms_spreads_clean)),
        "noisy1e4_max_box_spread_max": float(np.max(ms_spreads_noisy)),
        "noisy1e4_max_box_spread_median": float(np.median(ms_spreads_noisy)),
    }
    print(f"  Multi-start box spread: clean med={np.median(ms_spreads_clean):.2e} max={np.max(ms_spreads_clean):.2e}, noisy(1e-4) med={np.median(ms_spreads_noisy):.2e} max={np.max(ms_spreads_noisy):.2e}")

    # =========================================================================
    # PART 3: P1-4 Exercise-boundary threshold sensitivity ({1e-4, 2e-4, 5e-4})
    # =========================================================================
    print("[3/5] Computing exercise-boundary threshold sensitivity...")
    preds_132 = E_te[:132] + (X_te[:132, 0:1] * rom.predict_mlp(mod200["bundle"], X_te[:132])) @ Phi_eu200.T
    bdry_sens = {}
    for th in [1e-4, 2e-4, 5e-4]:
        diffs, valid_fom, valid_both = [], 0, 0
        for i in range(132):
            bf = extract_boundary(A_te[i].reshape(25, 71), thresh=th)
            bp = extract_boundary(preds_132[i].reshape(25, 71), thresh=th)
            mf = ~np.isnan(bf)
            mb = mf & (~np.isnan(bp))
            valid_fom += int(mf.sum())
            valid_both += int(mb.sum())
            if mb.any():
                diffs.extend((bp[mb] - bf[mb]).tolist())
        bdry_sens[f"{th:.0e}"] = {
            "threshold": th,
            "rms": float(np.sqrt(np.mean(np.array(diffs) ** 2))),
            "mae": float(np.mean(np.abs(diffs))),
            "coverage_pct": float(100.0 * valid_both / max(valid_fom, 1)),
        }
    results["boundary_threshold_sensitivity"] = bdry_sens
    print("  Boundary RMS by threshold:", {k: f"{v['rms']:.3e} (cov {v['coverage_pct']:.1f}%)" for k, v in bdry_sens.items()})

    # =========================================================================
    # PART 4: P0-2 Near-expiry training window sensitivity (tau_min = 0.025, 0.0125, 0.00625)
    # =========================================================================
    print("[4/5] Running P0-2 near-expiry training window sensitivity (48 traj)...")
    with ProcessPoolExecutor(max_workers=4) as ex:
        extra_res = list(ex.map(solve_extra_near_expiry, [(i, p_tr[i]) for i in range(48)]))
    extra_res.sort(key=lambda z: z[0])
    A_ext = np.array([z[1] for z in extra_res])
    E_ext = np.array([z[2] for z in extra_res])
    X_ext_006 = np.column_stack([np.full(48, 0.00625 / T_MAX), p_tr[:48]])
    X_ext_012 = np.column_stack([np.full(48, 0.0125 / T_MAX), p_tr[:48]])

    X_tr48, A_tr48, E_tr48 = X_tr[:480], A_tr[:480], E_tr[:480]
    X_va8, A_va8, E_va8 = X_va[:88], A_va[:88], E_va[:88]
    X_te12, A_te12, E_te12 = X_te[:132], A_te[:132], E_te[:132]
    near_mask = np.isclose(X_te12[:, 0], 0.0125 / T_MAX)

    configs = {
        "tau_min_0.025": (X_tr48, A_tr48, E_tr48),
        "tau_min_0.0125": (
            np.vstack([X_tr48, X_ext_012]),
            np.vstack([A_tr48, A_ext[:, 1, :]]),
            np.vstack([E_tr48, E_ext[:, 1, :]]),
        ),
        "tau_min_0.00625": (
            np.vstack([X_tr48, X_ext_012, X_ext_006]),
            np.vstack([A_tr48, A_ext[:, 1, :], A_ext[:, 0, :]]),
            np.vstack([E_tr48, E_ext[:, 1, :], E_ext[:, 0, :]]),
        ),
    }

    near_exp_res = {}
    for cname, (Xt, At, Et) in configs.items():
        Phi_c, _ = build_pod_svd((At - Et).T, m=16)
        scaled_norm = norm_w(At - Et) / Xt[:, 0]
        seed_all, seed_near = [], []
        for sd in [42, 142, 242]:
            mc = fit_eu_anchored(Xt, At, Et, X_va8, A_va8, E_va8, Phi_c, reg=1e-9, seed=sd, lbfgs_iter=180)
            a_hat = X_te12[:, 0:1] * rom.predict_mlp(mc["bundle"], X_te12)
            pred = E_te12 + a_hat @ Phi_c.T
            errs = rel_w(pred, A_te12)
            seed_all.append(float(np.mean(errs)))
            seed_near.append(float(np.mean(errs[near_mask])))
        near_exp_res[cname] = {
            "n_snapshots": int(len(Xt)),
            "max_scaled_res_norm": float(np.max(scaled_norm)),
            "all_mean": float(np.mean(seed_all)),
            "all_sd": float(np.std(seed_all, ddof=1)),
            "tau00125_mean": float(np.mean(seed_near)),
            "tau00125_sd": float(np.std(seed_near, ddof=1)),
        }
        print(f"  {cname}: all={np.mean(seed_all):.3e}±{np.std(seed_all,ddof=1):.2e}, tau=0.0125={np.mean(seed_near):.3e}, max||p_h/eta||={np.max(scaled_norm):.3e}")
    results["near_expiry_window"] = near_exp_res

    # =========================================================================
    # PART 5: P0-6, P0-7 & P1-6 Matched-Date 6-Day DCE Timing + Data Funnel + Param Stability
    # =========================================================================
    print("[5/5] Running P0-6 matched-date DCE timing, P0-7 data funnel, and P1-6 daily parameter stability...")
    import run_empirical_dce_20261129_v8 as dce_mod

    df_clean = pd.read_csv("artifacts/file_generation/ttl=63d/intermediate/dce_soymeal_2024_clean_puts.csv")
    day_counts = df_clean.groupby("date").agg(n_q=("opt_settle", "size"), n_mat=("tau", "nunique"))
    valid_days = day_counts[(day_counts["n_q"] >= 25) & (day_counts["n_mat"] >= 2)].index.tolist()
    df_final = df_clean[df_clean["date"].isin(valid_days)].copy()
    df_final["month"] = df_final["date"].str.slice(0, 7)
    monthly_counts = df_final.groupby("month").agg(days=("date", "nunique"), quotes=("opt_settle", "size")).to_dict(orient="index")

    results["dce_data_funnel"] = {
        "raw_option_records": 74584,
        "raw_option_days": 242,
        "futures_settlement_records": 1684,
        "after_liquidity_moneyness_intrinsic": int(len(df_clean)),
        "after_liquidity_days": int(df_clean["date"].nunique()),
        "final_multimaturity_quotes": int(len(df_final)),
        "final_multimaturity_days": int(df_final["date"].nunique()),
        "monthly_distribution": monthly_counts,
    }

    with open("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v8/empirical_dce_20261129_v8.json") as f:
        dce_json = json.load(f)
    fom_cases = dce_json["empirical_calibration"]["direct_fom_12m"]["cases"]
    six_dates = [c["date"] for c in fom_cases]
    fom_times = {c["date"]: c["wall_s"] for c in fom_cases}
    fom_rmses = {c["date"]: c["rmse_cny"] for c in fom_cases}

    ddce = np.load("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v8/dce_futures_opt_surrogate_data_v8.npz")
    X_dtr, A_dtr, E_dtr = ddce["X_tr"], ddce["A_tr"], ddce["E_tr"]
    X_dva, A_dva, E_dva = ddce["X_va"], ddce["A_va"], ddce["E_va"]
    Phi_d_fp, _ = dce_mod.build_pod_svd(A_dtr, m=16)
    Phi_d_pf, _ = dce_mod.build_pod_svd(A_dtr - G_ROI[None, :], m=16)
    Phi_d_eu, _ = dce_mod.build_pod_svd(A_dtr - E_dtr, m=16)

    dce_bounds = (
        np.array([0.0, 0.5, 0.02, 0.15, -0.60]),
        np.array([1.0, 4.0, 0.08, 0.90, 0.60]),
    )
    dce_models = {}
    for mname, Phi_m, reg_m in [("full", Phi_d_fp, 1e-7), ("payoff_anchor", Phi_d_pf, 0.0), ("european_anchor", Phi_d_eu, 1e-9)]:
        if mname == "full":
            c_tr, c_va, anchored = 0.0, 0.0, False
        elif mname == "payoff_anchor":
            c_tr, c_va, anchored = G_ROI[None, :], G_ROI[None, :], True
        else:
            c_tr, c_va, anchored = E_dtr, E_dva, True
        a_tr_d = (A_dtr - c_tr) @ (W_VEC[:, None] * Phi_m)
        a_va_d = (A_dva - c_va) @ (W_VEC[:, None] * Phi_m)
        psi_tr_d = X_dtr[:, 0] if anchored else np.ones(len(X_dtr))
        psi_va_d = X_dva[:, 0] if anchored else np.ones(len(X_dva))
        b_tr_d = a_tr_d / psi_tr_d[:, None]
        b_va_d = a_va_d / psi_va_d[:, None]
        bundle_m = dce_mod.train_seed_worker((X_dtr, b_tr_d, X_dva, b_va_d, 42, reg_m, dce_bounds, psi_tr_d, psi_va_d, 16))
        dce_models[mname] = {"bundle": bundle_m, "Phi": Phi_m, "Phi_grid": Phi_m.reshape(len(V_ROI), len(X_ROI), 16), "anchored": anchored}

    DCE_LO = np.array([0.01, 0.5, 0.02, 0.15, -0.60])
    DCE_HI = np.array([0.25, 4.0, 0.08, 0.90, 0.60])

    def run_day_calib(mod, mname, sub):
        K_arr = sub["K"].to_numpy()
        P_mkt = sub["opt_settle"].to_numpy()
        taus = sub["tau"].to_numpy()
        xs = sub["x"].to_numpy()
        taus_u = np.unique(taus)
        x_groups, order_idx = [], []
        for t in taus_u:
            idx_t = np.where(taus == t)[0]
            x_groups.append(xs[idx_t])
            order_idx.append(idx_t)
        order_idx = np.concatenate(order_idx)
        K_ord, P_ord = K_arr[order_idx], P_mkt[order_idx]
        v0_init = float(np.clip(np.median(sub["iv"].to_numpy()) ** 2, 0.015, 0.20))
        xi0 = np.array([v0_init, 2.0, v0_init, 0.45, 0.0])

        def resid(xi):
            u_hat = dce_mod.eval_surrogate_quotes(mod, mname, xi[0], xi[1:], taus_u, x_groups)
            return u_hat * K_ord - P_ord

        t0 = time.perf_counter()
        res = least_squares(resid, xi0, bounds=(DCE_LO, DCE_HI), xtol=1e-7, ftol=1e-7, max_nfev=80)
        elapsed = time.perf_counter() - t0
        rmse = float(np.sqrt(np.mean(res.fun ** 2)))
        return res.x, rmse, elapsed, int(res.nfev)

    sub0 = df_final[df_final["date"] == six_dates[0]]
    for mname in dce_models:
        run_day_calib(dce_models[mname], mname, sub0)

    matched_6day = []
    for dt in six_dates:
        sub = df_final[df_final["date"] == dt]
        row = {"date": dt, "n_quotes": int(len(sub)), "fom_time_s": float(fom_times[dt]), "fom_rmse_cny": float(fom_rmses[dt])}
        for mname in ["full", "payoff_anchor", "european_anchor"]:
            ts = []
            for _ in range(3):
                _, rm, el, _ = run_day_calib(dce_models[mname], mname, sub)
                ts.append(el)
            med_t = float(np.median(ts))
            row[f"{mname}_time_s"] = med_t
            row[f"{mname}_surr_rmse_cny"] = rm
            row[f"{mname}_speedup"] = float(fom_times[dt] / med_t)
        matched_6day.append(row)

    eu_speedups = [r["european_anchor_speedup"] for r in matched_6day]
    eu_times_6 = [r["european_anchor_time_s"] for r in matched_6day]
    fom_times_6 = [r["fom_time_s"] for r in matched_6day]
    results["dce_matched_6day"] = {
        "cases": matched_6day,
        "fom_mean_time_s": float(np.mean(fom_times_6)),
        "eu_mean_time_s": float(np.mean(eu_times_6)),
        "ratio_of_means_speedup": float(np.mean(fom_times_6) / np.mean(eu_times_6)),
        "per_day_speedup_mean": float(np.mean(eu_speedups)),
        "per_day_speedup_median": float(np.median(eu_speedups)),
        "per_day_speedup_min": float(np.min(eu_speedups)),
        "per_day_speedup_max": float(np.max(eu_speedups)),
    }
    print(f"  Matched 6-day speedup (EU vs FOM): mean={np.mean(eu_speedups):.1f}x, med={np.median(eu_speedups):.1f}x, min={np.min(eu_speedups):.1f}x, ratio_of_means={np.mean(fom_times_6)/np.mean(eu_times_6):.1f}x")

    all_dates = sorted(df_final["date"].unique())
    daily_params = []
    for dt in all_dates:
        sub = df_final[df_final["date"] == dt]
        px, _, _, _ = run_day_calib(dce_models["european_anchor"], "european_anchor", sub)
        daily_params.append(px)
    daily_params = np.array(daily_params)

    pnames = ["v0", "kappa", "theta", "sigma", "rho"]
    param_stab = {}
    for j, pn in enumerate(pnames):
        w_j = DCE_HI[j] - DCE_LO[j]
        at_lo = np.mean(daily_params[:, j] <= DCE_LO[j] + 0.01 * w_j) * 100.0
        at_hi = np.mean(daily_params[:, j] >= DCE_HI[j] - 0.01 * w_j) * 100.0
        param_stab[pn] = {
            "mean": float(np.mean(daily_params[:, j])),
            "median": float(np.median(daily_params[:, j])),
            "p10": float(np.percentile(daily_params[:, j], 10)),
            "p90": float(np.percentile(daily_params[:, j], 90)),
            "at_lower_pct": float(at_lo),
            "at_upper_pct": float(at_hi),
            "at_either_bound_pct": float(at_lo + at_hi),
        }
    results["dce_daily_param_stability"] = param_stab
    for pn in pnames:
        s = param_stab[pn]
        print(f"  DCE {pn:5s}: med={s['median']:.4f} [P10={s['p10']:.4f}, P90={s['p90']:.4f}], bound hits={s['at_either_bound_pct']:.1f}% (lo {s['at_lower_pct']:.1f}%, hi {s['at_upper_pct']:.1f}%)")

    out_json = os.path.join(OUT_DIR, "v11_p0_upgrades_20261203.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_json} in {time.time() - t0_all:.1f}s")

    # Publication Figure: identifiability_noise_20261203_v11.png
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.8,
        "axes.grid": True, "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=300)

    ax = axes[0]
    nls = [0.0, 5e-5, 1e-4, 2.5e-4]
    x_ticks_lbl = ["0\n(clean)", "0.5e-4\n(0.3 tick)", "1.0e-4\n(0.6 tick)", "2.5e-4\n(1.5 ticks)"]
    xpos = np.arange(len(nls))
    means = [noise_results[f"{n:.1e}"]["mean_pct"] for n in nls]
    meds = [noise_results[f"{n:.1e}"]["median_pct"] for n in nls]
    p90s = [noise_results[f"{n:.1e}"]["p90_pct"] for n in nls]
    ax.plot(xpos, means, "o-", color="#1f77b4", lw=1.8, ms=6, label="Mean error [%]")
    ax.plot(xpos, meds, "s--", color="#2ca02c", lw=1.6, ms=5.5, label="Median error [%]")
    ax.plot(xpos, p90s, "^:", color="#d62728", lw=1.6, ms=6, label="P90 error [%]")
    for xi, mv in zip(xpos, means):
        ax.annotate(f"{mv:.2f}%", (xi, mv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color="#1f77b4")
    ax.set_xticks(xpos)
    ax.set_xticklabels(x_ticks_lbl)
    ax.set_xlabel("Additive Gaussian quote noise $\\sigma_\\epsilon$ (normalized)")
    ax.set_ylabel("Mean relative parameter error [%]")
    ax.set_title("(a) Synthetic calibration under quote noise (50 cases)")
    ax.legend(loc="upper left", frameon=True)

    ax = axes[1]
    sc = ax.scatter(cond_list, clean_case_errs, c=smin_list, cmap="viridis_r", s=34, alpha=0.85, edgecolors="k", linewidths=0.35)
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"Smallest singular value $\sigma_{\min}(J_s)$", fontsize=8)
    ax.set_xlabel(r"Scaled Jacobian condition number $\kappa(J_s)$")
    ax.set_ylabel("Clean calibration parameter error [%]")
    ax.set_title("(b) Local identifiability vs. recovery error (50 cases)")
    ax.axvline(ident_stats["cond_median"], color="#555555", ls="--", lw=1.1, label=f"Median $\\kappa(J_s)$ = {ident_stats['cond_median']:.1f}")
    ax.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "identifiability_noise_20261203_v11.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure {fig_path}")


if __name__ == "__main__":
    main()
