"""Compute exact P0 audit additions for Quantitative Finance v4:
1. Disjoint 4-way DCE split (80 train / 12 val / 12 conformal cal / 12 independent test)
   on the cached 116-trajectory DCE futures-option archive, plus B=5 conformal q_panel on N_cal=12.
2. Same-sample six-date (244 quotes) European-core POD-NN MAE and P95 directly comparable
   to the naive lower-bound floor baseline A_floor in Table 11 and Figure 9(b).
"""
import json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

ROOT = Path("/working_dir/c_1e7bbf29cb89c5c2/Heston_KnownCore_CGDAMCMC_STCO_20261212")
sys.path.insert(0, str(ROOT / "code"))

from reference import Grid, solve, payoff
from rom import predict_mlp
from run_empirical_dce_20261129_v8 import (
    ROI_V, ROI_X, W, G_R, R_RATE, Q_RATE, BOUNDS_DCE,
    build_pod_svd, rel_w, train_seed_worker, european_futures_put_points, eval_surrogate_quotes,
)

DATA_CACHE = Path("/working_dir/c_1e7bbf29cb89c5c2/artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v8/dce_futures_opt_surrogate_data_v8.npz")
OUT_JSON = ROOT / "data/results_json/qf_v4_p0_fixes.json"


def main():
    t0 = time.perf_counter()
    z = np.load(DATA_CACHE, allow_pickle=False)
    X_tr, A_tr, E_tr = z["X_tr"], z["A_tr"], z["E_tr"]
    X_va, A_va, E_va = z["X_va"], z["A_va"], z["E_va"]
    X_te_all, A_te_all, E_te_all = z["X_te"], z["A_te"], z["E_te"]

    n_slices = len(X_te_all) // 24
    assert len(X_te_all) == 24 * n_slices

    # Disjoint 4-way split: 80 train / 12 val / 12 cal / 12 test
    half = 12 * n_slices
    X_cal, A_cal, E_cal = X_te_all[:half], A_te_all[:half], E_te_all[:half]
    X_te, A_te, E_te = X_te_all[half:], A_te_all[half:], E_te_all[half:]

    Phi_eur, _ = build_pod_svd(A_tr - E_tr, m=16)
    bounds_mlp = (np.r_[0.0, BOUNDS_DCE[:, 0]], np.r_[1.0, BOUNDS_DCE[:, 1]])
    a_tr = (A_tr - E_tr) @ (W[:, None] * Phi_eur)
    a_va = (A_va - E_va) @ (W[:, None] * Phi_eur)
    psi_tr = X_tr[:, 0]
    psi_va = X_va[:, 0]

    seeds = (42, 142, 242, 342, 442)
    jobs = [(X_tr, a_tr / psi_tr[:, None], X_va, a_va / psi_va[:, None], s, 1e-9, bounds_mlp, psi_tr, psi_va, 16) for s in seeds]
    with ProcessPoolExecutor(max_workers=2) as ex:
        bundles = list(ex.map(train_seed_worker, jobs))

    indep_test_errs, cal_set_errs, all24_errs = [], [], []
    for b in bundles:
        for Xs, As, Es, lst in [
            (X_te, A_te, E_te, indep_test_errs),
            (X_cal, A_cal, E_cal, cal_set_errs),
            (X_te_all, A_te_all, E_te_all, all24_errs),
        ]:
            a_hat = predict_mlp(b, Xs) * Xs[:, 0:1]
            pred = Es + a_hat @ Phi_eur.T
            lst.append(float(rel_w(pred, As).mean()))

    print(f"All 24-traj rel L2 (3 seeds): mean={np.mean(all24_errs[:3]):.6e}, sd={np.std(all24_errs[:3], ddof=1):.6e}")
    print(f"Disjoint 12-traj indep test (3 seeds): mean={np.mean(indep_test_errs[:3]):.6e}, sd={np.std(indep_test_errs[:3], ddof=1):.6e}")
    print(f"Disjoint 12-traj cal set (3 seeds): mean={np.mean(cal_set_errs[:3]):.6e}")

    # Conformal q_panel on N_cal = 12 disjoint calibration trajectories (B=5 ensemble)
    eps_s = 1e-12
    cal_scores = []
    for ti in range(12):
        sl = slice(ti * n_slices, (ti + 1) * n_slices)
        Xs, As, Es = X_cal[sl], A_cal[sl], E_cal[sl]
        preds = np.stack([
            np.maximum(Es + (predict_mlp(b, Xs) * Xs[:, 0:1]) @ Phi_eur.T, np.maximum(G_R.ravel()[None, :], Es))
            for b in bundles
        ], axis=0)
        mean_p = preds.mean(axis=0)
        std_p = preds.std(axis=0, ddof=1)
        rms_err = float(np.sqrt(np.mean((As - mean_p) ** 2)))
        rms_std = max(float(np.sqrt(np.mean(std_p ** 2))), eps_s)
        cal_scores.append(rms_err / rms_std)
    q_panel_12_max = float(np.max(cal_scores))
    print(f"Disjoint N_cal=12 B=5 panel score max={q_panel_12_max:.4f}, median={np.median(cal_scores):.4f}")

    # Same-sample 6-date (244 quotes) European-core POD-NN MAE & P95
    with open(ROOT / "data/results_json/qf_v3_empirical_suite.json") as f:
        v3 = json.load(f)
    cp = pd.read_csv(ROOT / "data/dce_soymeal_2024_clean_puts.csv")
    cp["date"] = pd.to_datetime(cp["date"]).dt.strftime("%Y-%m-%d")

    mod_single = dict(name="european_anchor", Phi=Phi_eur, bundle=bundles[0], anchored=True)
    mods_ens = [dict(name="european_anchor", Phi=Phi_eur, bundle=b, anchored=True) for b in bundles]

    g = Grid()
    err_single_list, err_ens_list, eep_list = [], [], []
    per_date = []
    for dinfo in v3["matched_6_dates_eep_and_floor"]["date_summaries"]:
        dt = dinfo["date"]
        phi_A = np.array(dinfo["phi_A"])
        sub = cp[cp["date"] == dt].sort_values(["tau", "x"])
        taus_u = sorted(sub["tau"].unique())
        x_grps = [sub[sub["tau"] == t]["x"].values for t in taus_u]
        K_arr = np.concatenate([sub[sub["tau"] == t]["K"].values for t in taus_u])

        op, saved, _ = solve(phi_A[1:], g, r=R_RATE, q=Q_RATE, T=max(taus_u) + 1e-6, dt=0.005, outputs=taus_u, tol=1e-9)
        u_fom_list, u_eu_list = [], []
        for t, xg in zip(taus_u, x_grps):
            interp = RegularGridInterpolator((op.v, op.x), saved[t], method="linear", bounds_error=False, fill_value=None)
            pts = np.column_stack([np.full_like(xg, phi_A[0]), xg])
            u_fom_list.append(interp(pts))
            u_eu_list.append(european_futures_put_points(np.full_like(xg, phi_A[0]), xg, t, phi_A[1:], r=R_RATE, q=Q_RATE))
        u_fom = np.concatenate(u_fom_list)
        u_eu = np.concatenate(u_eu_list)
        u_pod_single = eval_surrogate_quotes(mod_single, "european_anchor", phi_A[0], phi_A[1:], taus_u, x_grps)
        u_pod_ens = np.mean([eval_surrogate_quotes(m, "european_anchor", phi_A[0], phi_A[1:], taus_u, x_grps) for m in mods_ens], axis=0)

        es = np.abs(u_pod_single - u_fom) * K_arr
        ee = np.abs(u_pod_ens - u_fom) * K_arr
        eeps = (u_fom - u_eu) * K_arr / 0.50

        err_single_list.append(es)
        err_ens_list.append(ee)
        eep_list.append(eeps)
        per_date.append({
            "date": dt, "n_quotes": int(len(K_arr)),
            "single_podnn_mae_cny": float(np.mean(es)),
            "single_podnn_p95_cny": float(np.percentile(es, 95)),
            "ens5_podnn_mae_cny": float(np.mean(ee)),
            "ens5_podnn_p95_cny": float(np.percentile(ee, 95)),
        })
        print(f"  {dt} (n={len(K_arr):2d}): single MAE={np.mean(es):.4f}, P95={np.percentile(es,95):.4f} | ens5 MAE={np.mean(ee):.4f}")

    err_single = np.concatenate(err_single_list)
    err_ens = np.concatenate(err_ens_list)
    eeps = np.concatenate(eep_list)
    print(f"\nSAME-SAMPLE 6-DATE (n={len(err_single)}):")
    print(f"  Single POD-NN: MAE={np.mean(err_single):.4f} CNY/ton, P95={np.percentile(err_single, 95):.4f}, Max={np.max(err_single):.4f}")
    print(f"  Ens-5  POD-NN: MAE={np.mean(err_ens):.4f} CNY/ton, P95={np.percentile(err_ens, 95):.4f}, Max={np.max(err_ens):.4f}")

    buckets = [
        ("Negative (<0)", eeps < 0),
        ("[0, 0.5) ticks", (eeps >= 0) & (eeps < 0.5)),
        ("[0.5, 1.0) ticks", (eeps >= 0.5) & (eeps < 1.0)),
        ("[1.0, 2.0) ticks", (eeps >= 1.0) & (eeps < 2.0)),
        (">= 2.0 ticks", eeps >= 2.0),
    ]
    bucket_res = []
    for bname, mask in buckets:
        es = err_single[mask]
        ee = err_ens[mask]
        bucket_res.append({
            "bucket": bname, "n": int(mask.sum()),
            "single_podnn_mae_cny": float(np.mean(es)),
            "single_podnn_p95_cny": float(np.percentile(es, 95)),
            "ens5_podnn_mae_cny": float(np.mean(ee)),
            "ens5_podnn_p95_cny": float(np.percentile(ee, 95)),
        })
        print(f"  Bucket {bname:18s} (n={int(mask.sum()):3d}): single MAE={np.mean(es):.4f} | ens5 MAE={np.mean(ee):.4f}")

    out = {
        "dce_4way_split_80_12_12_12": {
            "n_train": 80, "n_val": 12, "n_cal": 12, "n_test": 12,
            "indep_test_12_mean_3seeds": float(np.mean(indep_test_errs[:3])),
            "indep_test_12_sd_3seeds": float(np.std(indep_test_errs[:3], ddof=1)),
            "cal_12_mean_3seeds": float(np.mean(cal_set_errs[:3])),
            "all_24_mean_3seeds": float(np.mean(all24_errs[:3])),
            "q_panel_disjoint_12_max": q_panel_12_max,
            "q_panel_disjoint_12_median": float(np.median(cal_scores)),
        },
        "same_sample_6d_podnn_244": {
            "n_quotes": int(len(err_single)),
            "single_podnn_mae_cny": float(np.mean(err_single)),
            "single_podnn_p95_cny": float(np.percentile(err_single, 95)),
            "single_podnn_max_cny": float(np.max(err_single)),
            "ens5_podnn_mae_cny": float(np.mean(err_ens)),
            "ens5_podnn_p95_cny": float(np.percentile(err_ens, 95)),
            "ens5_podnn_max_cny": float(np.max(err_ens)),
            "per_date": per_date,
            "buckets": bucket_res,
        },
        "wall_s": float(time.perf_counter() - t0),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_JSON} in {out['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
