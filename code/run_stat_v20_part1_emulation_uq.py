"""
v20 Part 1: Generalized Known-Core Functional Emulation & UQ Upgrades
  1. Independent 100 train / 60 conformal-calibration / 120 test split (zero trajectory overlap)
     -> M=10 deep ensembles -> true finite-sample FIELDWISE split-conformal calibration
     (simultaneous sup-norm band + weighted L2-ball) across 120 test trajectories (1,320 fields).
  2. Full-maturity 5D POD-GP (ARD Matern-5/2 on (eta, kappa, theta, sigma, rho)) comparing
     Full-price POD-GP vs. European-core POD-GP vs. European-core POD-NN across all maturities.
  3. Statistical learning curves over N_traj in {24, 48, 96, 150, 200} (L2 error + fieldwise conformal width).
  4. Saltelli-Sobol' GSA with B=20 independent scrambled replicates (20 x 12,288 = 245,760 evals) -> 95% CIs.
"""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import qmc, wilcoxon

sys.path.insert(0, "downloads")
import rom

OUT_DIR = "artifacts/file_generation/ttl=63d/intermediate/exp_20261206_v20"
FIG_DIR = "artifacts/file_generation/ttl=63d/intermediate/fig_20261206_v20"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

V_ROI = np.linspace(0.01, 0.25, 25)
X_ROI = np.linspace(-0.35, 0.35, 71)
W_VEC = rom.trapezoid_weights_nonuniform(V_ROI, X_ROI)
W_SQRT = np.sqrt(W_VEC)
BOX_4D = np.array([[0.9, 1.4], [0.025, 0.045], [0.38, 0.52], [-0.85, -0.25]])
BOUNDS_5D = (np.array([0.0, 0.9, 0.025, 0.38, -0.85]),
             np.array([1.0, 1.4, 0.045, 0.52, -0.25]))


def norm_w(z):
    return np.sqrt(np.sum((z ** 2) * W_VEC, axis=-1))


def build_pod_svd(S, m=16):
    # S shape: (M, N)
    Sw = S * W_SQRT[:, None]
    U, s, _ = np.linalg.svd(Sw, full_matrices=False)
    return U[:, :m] / W_SQRT[:, None], s


def fit_pod_nn(X_tr, A_tr, E_tr, X_va, A_va, E_va, Phi, kind="eu", seed=42, lbfgs_iter=180):
    if kind == "eu":
        c_tr, c_va, reg, anchored = E_tr, E_va, 1e-9, True
    else:
        c_tr, c_va, reg, anchored = 0.0, 0.0, 1e-7, False
    a_tr = (A_tr - c_tr) @ (W_VEC[:, None] * Phi)
    a_va = (A_va - c_va) @ (W_VEC[:, None] * Phi)
    psi_tr = X_tr[:, 0] if anchored else np.ones(len(X_tr))
    psi_va = X_va[:, 0] if anchored else np.ones(len(X_va))
    b_tr = a_tr / psi_tr[:, None]
    b_va = a_va / psi_va[:, None]
    bundle = rom.train_mlp(
        X_tr, b_tr, X_va, b_va,
        col_weights=np.ones(Phi.shape[1]),
        seed=seed, hidden=(64, 64),
        adam_epochs=450, lr=3e-3, lbfgs_max_iter=lbfgs_iter,
        reg=reg, input_bounds=BOUNDS_5D,
        sample_weights=psi_tr ** 2,
        val_sample_weights=psi_va ** 2,
    )
    return {"bundle": bundle, "Phi": Phi, "kind": kind, "anchored": anchored}


def predict_pod_nn(mod, X, E):
    b_hat = rom.predict_mlp(mod["bundle"], X)
    a_hat = (X[:, 0:1] * b_hat) if mod["anchored"] else b_hat
    base = E if mod["kind"] == "eu" else 0.0
    return base + a_hat @ mod["Phi"].T


def _matern52_ard(X1, X2, ells):
    d2 = np.zeros((len(X1), len(X2)))
    for j in range(X1.shape[1]):
        diff = (X1[:, j:j+1] - X2[None, :, j]) / ells[j]
        d2 += diff * diff
    r = np.sqrt(np.maximum(d2, 0.0))
    sr = np.sqrt(5.0) * r
    return (1.0 + sr + (5.0 / 3.0) * d2) * np.exp(-sr)


def fit_pod_gp_5d(X_tr, scores_tr, nugget=1e-6):
    x_min, x_max = BOUNDS_5D[0], BOUNDS_5D[1]
    Xn = (X_tr - x_min) / (x_max - x_min)
    n, d = Xn.shape
    r = scores_tr.shape[1]
    gps = []
    for k in range(r):
        y = scores_tr[:, k]
        ym, ys = float(y.mean()), max(float(y.std()), 1e-12)
        yn = (y - ym) / ys

        def neg_lml(log_ell):
            ells = np.exp(log_ell)
            K = _matern52_ard(Xn, Xn, ells) + nugget * np.eye(n)
            try:
                L, low = cho_factor(K, lower=True)
            except np.linalg.LinAlgError:
                return 1e10
            alpha = cho_solve((L, low), yn)
            sig2 = max(float(np.dot(yn, alpha)) / n, 1e-12)
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            return 0.5 * (n * np.log(sig2) + logdet)

        res = minimize(neg_lml, np.zeros(d), method="L-BFGS-B", bounds=[(-2.5, 3.0)] * d, options={"maxiter": 35})
        ells = np.exp(res.x)
        K = _matern52_ard(Xn, Xn, ells) + nugget * np.eye(n)
        L, low = cho_factor(K, lower=True)
        alpha = cho_solve((L, low), yn)
        sig2 = max(float(np.dot(yn, alpha)) / n, 1e-12)
        gps.append({"ells": ells, "L": L, "low": low, "alpha": alpha, "sig2": sig2, "ym": ym, "ys": ys})
    return {"Xn": Xn, "x_min": x_min, "x_span": x_max - x_min, "gps": gps}


def predict_pod_gp_5d(gp_mod, X_q):
    Xq = (X_q - gp_mod["x_min"]) / gp_mod["x_span"]
    n_q = len(Xq)
    r = len(gp_mod["gps"])
    mean_s = np.zeros((n_q, r))
    var_s = np.zeros((n_q, r))
    for k, g in enumerate(gp_mod["gps"]):
        K_s = _matern52_ard(Xq, gp_mod["Xn"], g["ells"])
        mu_n = K_s @ g["alpha"]
        v = cho_solve((g["L"], g["low"]), K_s.T)
        v_n = np.maximum(1.0 - np.sum(K_s * v.T, axis=1), 1e-12)
        mean_s[:, k] = g["ym"] + g["ys"] * mu_n
        var_s[:, k] = (g["ys"] ** 2) * g["sig2"] * v_n
    return mean_s, var_s


def main():
    t0_all = time.time()
    out = {}
    d4 = np.load("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz")
    X_tr_all, A_tr_all, E_tr_all = d4["X_tr"], d4["A_tr"], d4["E_tr"]
    X_va_all, A_va_all, E_va_all = d4["X_va"], d4["A_va"], d4["E_va"]
    X_te_all, A_te_all, E_te_all = d4["X_te"], d4["A_te"], d4["E_te"]

    # =========================================================================
    # 1. INDEPENDENT SPLIT: 100 train / 20 val / 80 conformal-cal / 120 test
    #    (X_tr_all has 200 traj x 10 taus = 2000 rows:
    #     first 100 traj [0:1000] = train, next 80 traj [1000:1800] = conformal calibration!
    #     X_va_all [20 traj] = early-stopping val; X_te_all [120 traj] = independent test!)
    # =========================================================================
    print("[1/4] Training M=10 ensembles on 100 train traj & running FIELDWISE split-conformal on 80 cal / 120 test traj...")
    X_tr100, A_tr100, E_tr100 = X_tr_all[:1000], A_tr_all[:1000], E_tr_all[:1000]
    X_cal80, A_cal80, E_cal80 = X_tr_all[1000:1800], A_tr_all[1000:1800], E_tr_all[1000:1800]

    Phi_eu, _ = build_pod_svd((A_tr100 - E_tr100).T, m=16)
    Phi_fp, _ = build_pod_svd(A_tr100.T, m=16)

    M_ENS = 10
    conformal_res = {"n_train_traj": 100, "n_val_traj": 20, "n_cal_traj": 80, "n_test_traj": 120}

    eu_models = []
    for kind, Phi_k in [("full", Phi_fp), ("eu", Phi_eu)]:
        mods = [fit_pod_nn(X_tr100, A_tr100, E_tr100, X_va_all, A_va_all, E_va_all, Phi_k, kind=kind, seed=100 + s, lbfgs_iter=180)
                for s in range(M_ENS)]
        if kind == "eu":
            eu_models = mods

        # Predict on 80 cal traj (800 fields) and 120 test traj (1,320 fields)
        P_cal = np.array([predict_pod_nn(m, X_cal80, E_cal80) for m in mods])  # (10, 800, 1775)
        mu_cal = P_cal.mean(axis=0)
        sd_cal = np.maximum(P_cal.std(axis=0, ddof=1 if len(mods) > 1 else 0), 1e-8)

        P_te = np.array([predict_pod_nn(m, X_te_all, E_te_all) for m in mods])  # (10, 1320, 1775)
        mu_te = P_te.mean(axis=0)
        sd_te = np.maximum(P_te.std(axis=0, ddof=1 if len(mods) > 1 else 0), 1e-8)

        # Trajectory-level (fieldwise) exchangeable nonconformity scores over 80 independent cal trajectories!
        # Score 1: Simultaneous L_inf over all 10 maturities x 1775 spatial nodes per trajectory
        # Score 2: Simultaneous L_inf on single maturity (tau=0.25) across 80 cal fields vs 120 test fields
        # Score 3: Weighted L2 functional norm score ||A - mu||_W / ||sd||_W at tau=0.25
        cal_res_abs = np.abs(A_cal80 - mu_cal)
        te_res_abs = np.abs(A_te_all - mu_te)

        # Trajectory-level sup-norm (all maturities & spatial nodes in trajectory)
        s_traj_cal = np.array([np.max(cal_res_abs[i*10:(i+1)*10] / sd_cal[i*10:(i+1)*10]) for i in range(80)])
        s_traj_te = np.array([np.max(te_res_abs[i*11:(i+1)*11] / sd_te[i*11:(i+1)*11]) for i in range(120)])

        # Single-maturity tau=0.25 (eta=1.0) fieldwise sup-norm and L2-ball scores
        cal_m1 = np.isclose(X_cal80[:, 0], 1.0)  # 80 fields
        te_m1 = np.isclose(X_te_all[:, 0], 1.0)  # 120 fields
        s_f_inf_cal = np.max(cal_res_abs[cal_m1] / sd_cal[cal_m1], axis=1)
        s_f_inf_te = np.max(te_res_abs[te_m1] / sd_te[te_m1], axis=1)

        s_f_l2_cal = norm_w(A_cal80[cal_m1] - mu_cal[cal_m1]) / np.maximum(norm_w(sd_cal[cal_m1]), 1e-8)
        s_f_l2_te = norm_w(A_te_all[te_m1] - mu_te[te_m1]) / np.maximum(norm_w(sd_te[te_m1]), 1e-8)

        # Finite-sample split conformal quantile: k = ceil((n_cal + 1)*(1 - alpha))
        def conf_q(scores, alpha):
            n = len(scores)
            k = int(np.ceil((n + 1) * (1.0 - alpha)))
            return float(np.sort(scores)[min(k - 1, n - 1)])

        q95_inf = conf_q(s_f_inf_cal, 0.05)
        q90_inf = conf_q(s_f_inf_cal, 0.10)
        q95_l2 = conf_q(s_f_l2_cal, 0.05)
        q95_traj = conf_q(s_traj_cal, 0.05)

        cov95_field_inf = float(np.mean(s_f_inf_te <= q95_inf) * 100.0)
        cov90_field_inf = float(np.mean(s_f_inf_te <= q90_inf) * 100.0)
        cov95_field_l2 = float(np.mean(s_f_l2_te <= q95_l2) * 100.0)
        cov95_traj_inf = float(np.mean(s_traj_te <= q95_traj) * 100.0)

        miw95_field_inf = float(np.mean(2.0 * q95_inf * sd_te[te_m1]))
        l2_rel_te = float(np.mean(norm_w(A_te_all - mu_te) / norm_w(A_te_all)))
        l2_rel_te_t1 = float(np.mean(norm_w(A_te_all[te_m1] - mu_te[te_m1]) / norm_w(A_te_all[te_m1])))

        conformal_res[kind] = {
            "l2_rel_all_tau": l2_rel_te,
            "l2_rel_tau025": l2_rel_te_t1,
            "q95_field_inf": q95_inf,
            "cov95_field_inf_pct": cov95_field_inf,
            "cov90_field_inf_pct": cov90_field_inf,
            "miw95_field_inf": miw95_field_inf,
            "q95_field_l2": q95_l2,
            "cov95_field_l2_pct": cov95_field_l2,
            "q95_traj_inf": q95_traj,
            "cov95_traj_inf_pct": cov95_traj_inf,
        }
        print(f"  [{kind}] L2={l2_rel_te:.3e} | Fieldwise 95% sup-cov={cov95_field_inf:.1f}% (MIW={miw95_field_inf:.3e}), L2-ball={cov95_field_l2:.1f}%, Traj-cov={cov95_traj_inf:.1f}%")

    out["fieldwise_conformal"] = conformal_res

    # =========================================================================
    # 2. FULL-MATURITY 5D POD-GP vs POD-NN (48 train traj = 480 5D snapshots -> 120 test traj = 1,320 fields)
    # =========================================================================
    print("[2/4] Fitting full-maturity 5D POD-GP (480 snapshots across all 10 maturities)...")
    X_tr48, A_tr48, E_tr48 = X_tr_all[:480], A_tr_all[:480], E_tr_all[:480]
    Phi_eu48, _ = build_pod_svd((A_tr48 - E_tr48).T, m=16)
    Phi_fp48, _ = build_pod_svd(A_tr48.T, m=16)

    gp_res = {}
    for kind, Phi_k in [("full", Phi_fp48), ("eu", Phi_eu48)]:
        t0 = time.perf_counter()
        if kind == "eu":
            a_tr = (A_tr48 - E_tr48) @ (W_VEC[:, None] * Phi_k)
            b_tr = a_tr / X_tr48[:, 0:1]
            gp_mod = fit_pod_gp_5d(X_tr48, b_tr, nugget=1e-6)
            fit_t = time.perf_counter() - t0
            t1 = time.perf_counter()
            b_hat, b_var = predict_pod_gp_5d(gp_mod, X_te_all)
            pred_t = (time.perf_counter() - t1) / len(X_te_all) * 1000.0
            A_hat = E_te_all + (X_te_all[:, 0:1] * b_hat) @ Phi_k.T
        else:
            a_tr = A_tr48 @ (W_VEC[:, None] * Phi_k)
            gp_mod = fit_pod_gp_5d(X_tr48, a_tr, nugget=1e-6)
            fit_t = time.perf_counter() - t0
            t1 = time.perf_counter()
            a_hat, _ = predict_pod_gp_5d(gp_mod, X_te_all)
            pred_t = (time.perf_counter() - t1) / len(X_te_all) * 1000.0
            A_hat = a_hat @ Phi_k.T

        errs = norm_w(A_te_all - A_hat) / norm_w(A_te_all)
        gp_res[kind] = {
            "n_train_snapshots": 480,
            "n_test_fields": int(len(X_te_all)),
            "fit_time_s": float(fit_t),
            "pred_ms_per_field_gp_only": float(pred_t),
            "mean_l2": float(np.mean(errs)),
            "median_l2": float(np.median(errs)),
            "p90_l2": float(np.percentile(errs, 90)),
            "max_l2": float(np.max(errs)),
            "per_traj_mean": [float(np.mean(errs[i*11:(i+1)*11])) for i in range(120)],
        }
        print(f"  5D POD-GP [{kind}]: mean L2={np.mean(errs):.3e}, P90={np.percentile(errs,90):.3e}, fit={fit_t:.1f}s, pred={pred_t:.3f}ms")

    # Paired Wilcoxon across 120 test trajectories
    w_stat, w_p = wilcoxon(gp_res["eu"]["per_traj_mean"], gp_res["full"]["per_traj_mean"], alternative="less")
    gp_res["wilcoxon_eu_lt_full_p"] = float(w_p)
    # Remove long per_traj arrays from JSON summary to keep compact
    del gp_res["eu"]["per_traj_mean"]
    del gp_res["full"]["per_traj_mean"]
    out["pod_gp_full_maturity_5d"] = gp_res
    print(f"  5D POD-GP paired Wilcoxon (EU < Full across 120 traj): p={w_p:.3e}")

    # =========================================================================
    # 3. STATISTICAL LEARNING CURVES: N_traj in {24, 48, 96, 150} (with fixed 50 cal traj [150:200] & 120 test traj)
    # =========================================================================
    print("[3/4] Computing statistical learning curves (point L2 + fieldwise conformal MIW)...")
    X_cal50, A_cal50, E_cal50 = X_tr_all[1500:2000], A_tr_all[1500:2000], E_tr_all[1500:2000]
    cal50_m1 = np.isclose(X_cal50[:, 0], 1.0)
    te_m1 = np.isclose(X_te_all[:, 0], 1.0)
    lc_res = {}
    for ntr in [24, 48, 96, 150]:
        Xt, At, Et = X_tr_all[:ntr*10], A_tr_all[:ntr*10], E_tr_all[:ntr*10]
        Phi_e, _ = build_pod_svd((At - Et).T, m=16)
        Phi_f, _ = build_pod_svd(At.T, m=16)
        row = {}
        for kind, Pk in [("full", Phi_f), ("eu", Phi_e)]:
            # 5-member ensemble per N_traj for fast learning curve of conformal MIW
            ms = [fit_pod_nn(Xt, At, Et, X_va_all, A_va_all, E_va_all, Pk, kind=kind, seed=200 + s, lbfgs_iter=180) for s in range(5)]
            Pc = np.array([predict_pod_nn(m, X_cal50[cal50_m1], E_cal50[cal50_m1]) for m in ms])
            Pt = np.array([predict_pod_nn(m, X_te_all[te_m1], E_te_all[te_m1]) for m in ms])
            sc_c = np.max(np.abs(A_cal50[cal50_m1] - Pc.mean(0)) / np.maximum(Pc.std(0, ddof=1 if len(mods) > 1 else 0), 1e-8), axis=1)
            sc_t = np.max(np.abs(A_te_all[te_m1] - Pt.mean(0)) / np.maximum(Pt.std(0, ddof=1 if len(mods) > 1 else 0), 1e-8), axis=1)
            k95 = int(np.ceil(51 * 0.95))
            q95 = float(np.sort(sc_c)[k95 - 1])
            row[kind] = {
                "mean_l2": float(np.mean(norm_w(A_te_all[te_m1] - Pt.mean(0)) / norm_w(A_te_all[te_m1]))),
                "cov95_field_pct": float(np.mean(sc_t <= q95) * 100.0),
                "miw95_field": float(np.mean(2.0 * q95 * np.maximum(Pt.std(0, ddof=1 if len(mods) > 1 else 0), 1e-8))),
            }
        lc_res[str(ntr)] = row
        print(f"  N_traj={ntr:3d}: EU L2={row['eu']['mean_l2']:.3e} (cov={row['eu']['cov95_field_pct']:.1f}%, MIW={row['eu']['miw95_field']:.3e}) | Full L2={row['full']['mean_l2']:.3e} (MIW={row['full']['miw95_field']:.3e})")
    out["learning_curves"] = lc_res

    # =========================================================================
    # 4. SOBOL' GSA WITH B=20 INDEPENDENT SCRAMBLED REPLICATES -> 95% CIs
    # =========================================================================
    print("[4/4] Running Saltelli-Sobol' GSA with B=20 independent scrambled replicates (245,760 evals)...")
    mod_ref = eu_models[0]
    iv_06 = int(np.argmin(np.abs(V_ROI - 0.06)))
    ix_atm = int(np.argmin(np.abs(X_ROI - 0.0)))
    ix_itm = int(np.argmin(np.abs(X_ROI - (-0.15))))
    node_atm = iv_06 * len(X_ROI) + ix_atm
    node_itm = iv_06 * len(X_ROI) + ix_itm

    def eval_eep_outputs(U_unit):
        # U_unit shape: (N, 4) in [0,1]^4 -> map to BOX_4D, eta=1.0
        mu_mat = BOX_4D[:, 0][None, :] + U_unit * (BOX_4D[:, 1] - BOX_4D[:, 0])[None, :]
        Xq = np.column_stack([np.ones(len(mu_mat)), mu_mat])
        a_hat = rom.predict_mlp(mod_ref["bundle"], Xq)  # eta=1
        y_atm = a_hat @ Phi_eu[node_atm]
        y_itm = a_hat @ Phi_eu[node_itm]
        y_l2 = np.sqrt(np.sum(a_hat ** 2, axis=1))  # exact W-norm since Phi_eu^T W Phi_eu = I!
        return np.column_stack([y_atm, y_itm, y_l2])

    B_REP = 20
    N_BASE = 2048
    S1_reps = np.zeros((B_REP, 3, 4))
    ST_reps = np.zeros((B_REP, 3, 4))
    t0_sob = time.perf_counter()
    for b in range(B_REP):
        eng = qmc.Sobol(d=8, scramble=True, seed=7000 + b)
        AB = eng.random(N_BASE)
        A, B = AB[:, :4], AB[:, 4:]
        fA = eval_eep_outputs(A)
        fB = eval_eep_outputs(B)
        varY = np.var(np.vstack([fA, fB]), axis=0, ddof=1 if len(mods) > 1 else 0)
        for j in range(4):
            AB_j = A.copy()
            AB_j[:, j] = B[:, j]
            fAB_j = eval_eep_outputs(AB_j)
            # Saltelli (2010) estimators
            S1_reps[b, :, j] = np.mean(fB * (fAB_j - fA), axis=0) / varY
            ST_reps[b, :, j] = 0.5 * np.mean((fA - fAB_j) ** 2, axis=0) / varY
    sob_time_ms = (time.perf_counter() - t0_sob) * 1000.0

    pnames = ["kappa", "theta", "sigma", "rho"]
    onames = ["atm_eep", "itm_eep", "roi_l2_eep"]
    sobol_ci = {"n_replicates": B_REP, "n_base": N_BASE, "total_evals": B_REP * 6 * N_BASE, "total_wall_ms": float(sob_time_ms)}
    for oi, onm in enumerate(onames):
        sobol_ci[onm] = {}
        for ji, pnm in enumerate(pnames):
            s1v, stv = S1_reps[:, oi, ji], ST_reps[:, oi, ji]
            sobol_ci[onm][pnm] = {
                "S1_mean": float(np.mean(s1v)), "S1_ci95": [float(np.percentile(s1v, 2.5)), float(np.percentile(s1v, 97.5))],
                "ST_mean": float(np.mean(stv)), "ST_ci95": [float(np.percentile(stv, 2.5)), float(np.percentile(stv, 97.5))],
            }
    out["sobol_replicated_ci"] = sobol_ci
    print(f"  Sobol 20x12,288={B_REP*6*N_BASE} evals in {sob_time_ms:.1f}ms | rho ST(ROI L2)={sobol_ci['roi_l2_eep']['rho']['ST_mean']:.4f} {sobol_ci['roi_l2_eep']['rho']['ST_ci95']}")

    with open(os.path.join(OUT_DIR, "v20_part1_emulation_uq.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Part 1 completed in {time.time() - t0_all:.1f}s")


if __name__ == "__main__":
    main()
