"""
Extended-Chain Exact-Target 6D CG-DA-MCMC on Real 2024-03-15 DCE Options (4 x 3,000)
====================================================================================
Runs 4 chains x 3,000 iterations (300 burn-in/chain -> 10,800 post-burn-in draws)
targeting exact pi_FOM on the 63 settlement quotes of 15 March 2024.
Outputs: data/results_json/qf_long_dce_mar15_cgda.json
"""
import os
import sys
import json
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
WORKSPACE_DIR = os.path.dirname(ROOT_DIR)
sys.path.insert(0, CODE_DIR)

import rom
import run_p0_fixes_v25 as p0
import run_stco_dce_mar15_cgda as dce_mod


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(os.path.join(ROOT_DIR, "data", "dce_soymeal_2024_clean_puts.csv"))
    dce_npz = np.load(
        os.path.join(
            WORKSPACE_DIR,
            "artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v8/dce_futures_opt_surrogate_data_v8.npz",
        )
    )

    Phi_dce, _ = p0.build_pod_svd((dce_npz["A_tr"] - dce_npz["E_tr"]).T, m=16)
    a_tr_d = (dce_npz["A_tr"] - dce_npz["E_tr"]) @ (p0.W_VEC[:, None] * Phi_dce)
    a_va_d = (dce_npz["A_va"] - dce_npz["E_va"]) @ (p0.W_VEC[:, None] * Phi_dce)
    psi_tr_d, psi_va_d = dce_npz["X_tr"][:, 0], dce_npz["X_va"][:, 0]
    dce_bounds = (np.array([0.0, 0.5, 0.02, 0.15, -0.60]), np.array([1.0, 4.0, 0.08, 0.90, 0.60]))
    dce_ens = []
    for b in range(5):
        bdl = rom.train_mlp(
            dce_npz["X_tr"], a_tr_d / psi_tr_d[:, None], dce_npz["X_va"], a_va_d / psi_va_d[:, None],
            col_weights=np.ones(16), seed=42 + 100 * b, hidden=(64, 64), adam_epochs=450, lr=3e-3,
            lbfgs_max_iter=180, reg=1e-9, input_bounds=dce_bounds,
            sample_weights=psi_tr_d ** 2, val_sample_weights=psi_va_d ** 2,
        )
        dce_ens.append(bdl)

    X_cal, A_cal, E_cal = dce_npz["X_te"], dce_npz["A_te"], dce_npz["E_te"]
    n_cal_traj = 24
    n_pos_dce = len(X_cal) // n_cal_traj
    scores_rms = []
    for traj in range(n_cal_traj):
        err_sq, sd_sq = [], []
        for ti in range(n_pos_dce):
            row = traj * n_pos_dce + ti
            xq = X_cal[row : row + 1]
            eta = float(xq[0, 0])
            preds = np.array([E_cal[row] + eta * (Phi_dce @ rom.predict_mlp(bdl, xq)[0]) for bdl in dce_ens])
            err_sq.append((A_cal[row] - preds.mean(0)) ** 2)
            sd_sq.append(np.maximum(preds.std(0, ddof=1), 1e-10) ** 2)
        scores_rms.append(float(np.sqrt(np.mean(np.concatenate(err_sq))) / np.sqrt(np.mean(np.concatenate(sd_sq)))))
    q_rms_95 = float(np.sort(scores_rms)[min(int(np.ceil((n_cal_traj + 1) * 0.95)) - 1, n_cal_traj - 1)])

    sub_mar15 = df[df["date"] == "2024-03-15"].copy()
    if len(sub_mar15) == 0:
        sub_mar15 = df[df["date"] == 20240315].copy()
    sub_mar15 = sub_mar15.sort_values(["tau", "x"]).reset_index(drop=True)
    taus_unique = sorted(float(t) for t in sub_mar15["tau"].unique())
    x_groups, K_groups, y_groups = [], [], []
    for tau_u in taus_unique:
        part = sub_mar15[np.isclose(sub_mar15["tau"].values, tau_u)]
        x_groups.append(part["x"].values.astype(float))
        K_groups.append(part["K"].values.astype(float))
        y_groups.append(part["opt_settle"].values.astype(float))
    y_obs = np.concatenate(y_groups)
    n_quotes = len(y_obs)

    Phi_dce_2d = Phi_dce.reshape(len(p0.V_ROI), len(p0.X_ROI), 16)
    dce_interps = [
        RegularGridInterpolator((p0.V_ROI, p0.X_ROI), Phi_dce_2d[:, :, k], method="linear", bounds_error=False, fill_value=None)
        for k in range(16)
    ]

    opt_nls = least_squares(
        lambda xi: dce_mod.eval_dce_ens_quotes(xi, dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms_95)[0] - y_obs,
        dce_mod.DCE_X0, bounds=(dce_mod.DCE_LO, dce_mod.DCE_HI), max_nfev=80,
    )
    sig_hat_mkt = float(np.sqrt(np.mean(opt_nls.fun ** 2)))
    pred_nls, wconf_nls, _ = dce_mod.eval_dce_ens_quotes(
        opt_nls.x, dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms_95
    )
    fom_nls = dce_mod.eval_fom_dce_quotes(opt_nls.x[0], opt_nls.x[1:5], taus_unique, x_groups, K_groups)
    rom_fom_mae_nls = float(np.mean(np.abs(pred_nls - fom_nls)))

    phys_scale = sig_hat_mkt / np.sqrt(float(n_quotes))
    c_gate = 4.10
    tau_gate = c_gate * phys_scale

    # Fast 4x4,000 emulator AM-MCMC pilot for proposal covariance
    rng_em = np.random.default_rng(20240315)
    em_chains = []
    init_step = np.diag(np.array([0.0010, 0.28, 0.0020, 0.035, 0.04, 0.07]) ** 2)
    for c in range(4):
        th = np.append(opt_nls.x, np.log(sig_hat_mkt))
        th[:5] = np.clip(
            th[:5] + np.array([0.0015, 0.20, 0.0015, 0.025, 0.03]) * rng_em.standard_normal(5),
            dce_mod.DCE_LO + 1e-4, dce_mod.DCE_HI - 1e-4,
        )
        p_c, _, _ = dce_mod.eval_dce_ens_quotes(th[:5], dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms_95)
        ll_c = dce_mod.logpost_gauss(p_c, y_obs, th[5])
        ch = np.zeros((4000, 6))
        chol_am = np.linalg.cholesky(init_step)
        for it in range(4000):
            if it in (400, 800, 1200, 1500):
                emp_c = np.cov(ch[max(0, it - 400):it].T) + 1e-10 * np.eye(6)
                chol_am = np.linalg.cholesky((2.38 ** 2 / 6.0) * emp_c)
            pr = th + chol_am @ rng_em.standard_normal(6)
            if dce_mod.in_dce_box(pr):
                p_p, _, _ = dce_mod.eval_dce_ens_quotes(pr[:5], dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms_95)
                ll_p = dce_mod.logpost_gauss(p_p, y_obs, pr[5])
                if np.log(rng_em.random()) < (ll_p - ll_c):
                    th, ll_c = pr, ll_p
            ch[it] = th
        em_chains.append(ch[1500:])
    em_3d = np.stack(em_chains, axis=0)
    em_pool = em_3d.reshape(-1, 6)
    em_cov = np.cov(em_pool.T) + 1e-10 * np.eye(6)
    chol_prop = np.linalg.cholesky((2.38 ** 2 / 6.0) * em_cov)

    n_chains = 4
    n_steps = 3000
    burn_in = 300
    rng_init = np.random.default_rng(20261212)
    pick_idx = rng_init.choice(len(em_pool), size=n_chains, replace=False)
    states = [{"cached": False, "w_cur": em_pool[idx].copy()} for idx in pick_idx]

    print(f"[DCE Long 4x{n_steps}] Offline ready in {time.perf_counter()-t0:.1f}s, starting MCMC...", flush=True)
    t_cg = time.perf_counter()
    tasks = [
        (20261217 + 100 * c, n_steps, states[c], chol_prop, y_obs,
         dce_ens, Phi_dce, taus_unique, x_groups, K_groups, q_rms_95, tau_gate)
        for c in range(n_chains)
    ]
    with ProcessPoolExecutor(max_workers=2) as ex:
        outs = list(ex.map(dce_mod.run_dce_cgda_worker, tasks))
    wall_cg = time.perf_counter() - t_cg

    ch_3d = np.stack([o["chain"][burn_in:] for o in outs], axis=0)
    rh, be, te = p0.vehtari_diagnostics(ch_3d)
    pooled = ch_3d.reshape(-1, 6)
    wconf_all = np.concatenate([o["wconf_trace"][burn_in:] for o in outs])

    tot_steps = n_chains * n_steps
    tot_fom = sum(o["fom_calls"] for o in outs)
    tot_inb = sum(o["in_bounds"] for o in outs)
    tot_byp = sum(o["gate_bypass"] for o in outs)
    tot_s1 = sum(o["s1_pass"] for o in outs)
    tot_s2 = sum(o["s2_acc"] for o in outs)
    tot_acc = sum(o["total_acc"] for o in outs)

    names = ["v0", "kappa", "theta", "sigma", "rho", "log_sig_mkt"]
    param_summary = {}
    for i, nm in enumerate(names):
        cg_m = float(pooled[:, i].mean())
        cg_s = float(pooled[:, i].std(ddof=1))
        em_m = float(em_pool[:, i].mean())
        param_summary[nm] = {
            "cgda_mean": cg_m,
            "cgda_sd": cg_s,
            "cgda_cri95": [float(np.percentile(pooled[:, i], 2.5)), float(np.percentile(pooled[:, i], 97.5))],
            "em_mean": em_m,
            "shift_in_sd": float(abs(cg_m - em_m) / max(cg_s, 1e-12)),
            "split_rhat": float(rh[i]),
            "bulk_ess": float(be[i]),
            "tail_ess": float(te[i]),
        }

    out = {
        "date": "2024-03-15",
        "n_quotes": int(n_quotes),
        "n_chains": n_chains,
        "n_steps_per_chain": n_steps,
        "burn_in": burn_in,
        "post_burnin_draws": int(pooled.shape[0]),
        "q_rms_95": q_rms_95,
        "sig_hat_mkt_nls": sig_hat_mkt,
        "c_gate": c_gate,
        "tau_gate": tau_gate,
        "wconf2_post_median": float(np.median(wconf_all)),
        "wconf2_post_max": float(np.max(wconf_all)),
        "rom_fom_mae_nls_cny": rom_fom_mae_nls,
        "wall_s_2core": float(wall_cg),
        "fom_calls": int(tot_fom),
        "in_bounds": int(tot_inb),
        "fom_reduction_pct_vs_inbox": float(100.0 * (1.0 - (tot_byp + tot_s1) / max(tot_inb, 1))),
        "fom_reduction_pct_vs_direct": float(100.0 * (1.0 - tot_fom / (tot_steps + n_chains))),
        "in_bounds_pct": float(100.0 * tot_inb / tot_steps),
        "gate_bypass_pct": float(100.0 * tot_byp / max(tot_inb, 1)),
        "s1_pass_pct": float(100.0 * tot_s1 / max(tot_inb - tot_byp, 1)),
        "s2_acc_pct": float(100.0 * tot_s2 / max(tot_s1, 1)),
        "overall_acc_pct": float(100.0 * tot_acc / tot_steps),
        "max_split_rhat": float(max(rh)),
        "min_bulk_ess": float(min(be)),
        "mean_bulk_ess": float(np.mean(be)),
        "min_tail_ess": float(min(te)),
        "params": param_summary,
    }
    out_path = os.path.join(ROOT_DIR, "data", "results_json", "qf_long_dce_mar15_cgda.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[DCE Long 4x{n_steps} DONE] wall={wall_cg:.1f}s | FOM={tot_fom} | maxRhat={max(rh):.4f} | minBulkESS={min(be):.1f} | minTailESS={min(te):.1f}", flush=True)


if __name__ == "__main__":
    main()
