"""
Online Exact-Target 6D CG-DA-MCMC on Real 2024-03-15 DCE Soybean-Meal Options
==============================================================================
Closes the real-market exact-target MCMC loop on 15 March 2024 (63 American put quotes):
- Trains a B=5 European-core POD-NN ensemble on the 80/12 train/val split of the
  116-trajectory DCE futures-option archive (T=0.50, dt=0.005, r=q=0.02).
- Calibrates RMS split-conformal quantile q_0.95^(2) on the 24 disjoint held-out
  trajectories in normalized price space (mapped to CNY/ton via strike K).
- Runs a converged 4x4,000 Adaptive Metropolis pilot on the fast emulator to obtain
  a well-conditioned 6D correlated proposal covariance Sigma_prop = (2.38^2/6) Sigma_em.
- Executes online exact pi_FOM-invariant 6D CG-DA-MCMC (4 chains x 650 steps,
  automatically extending by +250 steps/chain if max split-Rhat >= 1.09) using the
  fixed chain-independent offline NLS noise plug-in sigma_hat_mkt and c_gate = 4.10.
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

import core
import rom
from reference import Grid, solve, payoff
import run_p0_fixes_v25 as p0

R_RATE = 0.02
Q_RATE = 0.02
DT_FOM = 0.005
DCE_LO = np.array([0.01, 0.5, 0.02, 0.15, -0.60], dtype=float)
DCE_HI = np.array([0.25, 4.0, 0.08, 0.90, 0.60], dtype=float)
DCE_X0 = np.array([0.045, 1.8, 0.04, 0.45, 0.05], dtype=float)
LOG_SIG_LO, LOG_SIG_HI = -2.0, 3.0


def eval_fom_dce_quotes(v0, mu, taus_unique, x_groups, K_groups):
    g = Grid(nv=32, nx=128)
    T_need = float(max(taus_unique))
    op, saved, _ = solve(
        tuple(float(v) for v in mu), g, r=R_RATE, q=Q_RATE,
        T=T_need, dt=DT_FOM, outputs=taus_unique, tol=1e-9,
    )
    g_nat = np.tile(payoff(op.x), (len(op.v), 1))
    out = []
    for tau, xs, Ks in zip(taus_unique, x_groups, K_groups):
        pts = np.c_[np.full_like(xs, v0), xs]
        diff = RegularGridInterpolator((op.v, op.x), saved[float(tau)] - g_nat, method="linear")(pts)
        out.append(Ks * (payoff(xs) + diff))
    return np.concatenate(out)


def eval_dce_ens_quotes(xi, dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms):
    v0, k, th, s, rh = [float(v) for v in xi]
    mu = (k, th, s, rh)
    B = len(dce_ens)
    n_tot = sum(len(xg) for xg in x_groups)
    preds_b = np.zeros((B, n_tot), dtype=float)
    pos = 0
    for tau_u, x_u, K_u in zip(taus_unique, x_groups, K_groups):
        m_len = len(x_u)
        eu_u = core.surface(np.array([v0]), x_u, float(tau_u), mu, r=R_RATE, q=Q_RATE, cutoff=180.0, order=24).ravel()
        eta = float(tau_u) / 0.50
        xq = np.array([[eta, k, th, s, rh]])
        pts_q = np.column_stack([np.full(m_len, v0), x_u])
        phi_q = np.column_stack([interp(pts_q) for interp in dce_interps])
        floor_u = np.maximum(1.0 - np.exp(x_u), 0.0)
        for b, bdl in enumerate(dce_ens):
            a_hat = eta * rom.predict_mlp(bdl, xq)[0]
            preds_b[b, pos : pos + m_len] = K_u * np.maximum(eu_u + phi_q @ a_hat, floor_u)
        pos += m_len
    mean_p = preds_b.mean(axis=0)
    sd_p = np.maximum(preds_b.std(axis=0, ddof=1), 1e-10)
    s_rms = float(np.sqrt(np.mean(sd_p ** 2)))
    return mean_p, q_rms * s_rms, s_rms


def logpost_gauss(pred, y_obs, log_sig):
    sig = float(np.exp(log_sig))
    r = y_obs - pred
    n = len(y_obs)
    return -0.5 * n * np.log(2.0 * np.pi * sig * sig) - 0.5 * float(np.dot(r, r)) / (sig * sig)


def in_dce_box(w):
    return (
        np.all(w[:5] >= DCE_LO)
        and np.all(w[:5] <= DCE_HI)
        and (LOG_SIG_LO <= w[5] <= LOG_SIG_HI)
    )


def run_dce_cgda_worker(args):
    (seed, n_steps, state_init, chol_prop, y_obs,
     dce_ens, Phi_dce, taus_unique, x_groups, K_groups, q_rms, tau_gate) = args
    Phi_dce_2d = Phi_dce.reshape(len(p0.V_ROI), len(p0.X_ROI), 16)
    dce_interps = [
        RegularGridInterpolator((p0.V_ROI, p0.X_ROI), Phi_dce_2d[:, :, k], method="linear", bounds_error=False, fill_value=None)
        for k in range(16)
    ]
    rng = np.random.default_rng(seed)

    if state_init["cached"]:
        w_cur = state_init["w_cur"].copy()
        lp_fom_cur = float(state_init["lp_fom_cur"])
        lp_em_cur = float(state_init["lp_em_cur"])
        wconf_cur = float(state_init["wconf_cur"])
        fom_calls = 0
    else:
        w_cur = state_init["w_cur"].copy()
        fom_cur = eval_fom_dce_quotes(w_cur[0], w_cur[1:5], taus_unique, x_groups, K_groups)
        lp_fom_cur = logpost_gauss(fom_cur, y_obs, w_cur[5])
        pred_cur, wconf_cur, _ = eval_dce_ens_quotes(w_cur[:5], dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms)
        lp_em_cur = logpost_gauss(pred_cur, y_obs, w_cur[5])
        fom_calls = 1

    chain = np.zeros((n_steps, 6), dtype=float)
    wconf_trace = np.zeros(n_steps, dtype=float)
    in_bounds = 0
    gate_bypass = 0
    s1_pass = 0
    s2_acc = 0
    total_acc = 0

    for t in range(n_steps):
        w_prop = w_cur + chol_prop @ rng.standard_normal(6)
        if in_dce_box(w_prop):
            in_bounds += 1
            pred_prop, wconf_prop, _ = eval_dce_ens_quotes(
                w_prop[:5], dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms
            )
            lp_em_prop = logpost_gauss(pred_prop, y_obs, w_prop[5])

            if max(wconf_cur, wconf_prop) > tau_gate:
                gate_bypass += 1
                fom_prop = eval_fom_dce_quotes(w_prop[0], w_prop[1:5], taus_unique, x_groups, K_groups)
                fom_calls += 1
                lp_fom_prop = logpost_gauss(fom_prop, y_obs, w_prop[5])
                if np.log(rng.random()) < (lp_fom_prop - lp_fom_cur):
                    w_cur = w_prop
                    lp_fom_cur = lp_fom_prop
                    lp_em_cur = lp_em_prop
                    wconf_cur = wconf_prop
                    total_acc += 1
            else:
                if np.log(rng.random()) < (lp_em_prop - lp_em_cur):
                    s1_pass += 1
                    fom_prop = eval_fom_dce_quotes(w_prop[0], w_prop[1:5], taus_unique, x_groups, K_groups)
                    fom_calls += 1
                    lp_fom_prop = logpost_gauss(fom_prop, y_obs, w_prop[5])
                    log_a2 = (lp_fom_prop - lp_fom_cur) + (lp_em_cur - lp_em_prop)
                    if np.log(rng.random()) < log_a2:
                        w_cur = w_prop
                        lp_fom_cur = lp_fom_prop
                        lp_em_cur = lp_em_prop
                        wconf_cur = wconf_prop
                        s2_acc += 1
                        total_acc += 1

        chain[t] = w_cur
        wconf_trace[t] = wconf_cur

    return {
        "chain": chain,
        "wconf_trace": wconf_trace,
        "end_state": {
            "cached": True,
            "w_cur": w_cur,
            "lp_fom_cur": lp_fom_cur,
            "lp_em_cur": lp_em_cur,
            "wconf_cur": wconf_cur,
        },
        "fom_calls": int(fom_calls),
        "in_bounds": int(in_bounds),
        "gate_bypass": int(gate_bypass),
        "s1_pass": int(s1_pass),
        "s2_acc": int(s2_acc),
        "total_acc": int(total_acc),
    }


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(os.path.join(ROOT_DIR, "data", "dce_soymeal_2024_clean_puts.csv"))
    dce_npz = np.load(os.path.join(WORKSPACE_DIR, "artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v8/dce_futures_opt_surrogate_data_v8.npz"))

    # Train B=5 European-core ensemble on 80 train / 12 val trajectories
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

    # Split-conformal RMS calibration on the 24 disjoint held-out trajectories (X_te, A_te, E_te)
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

    # Extract 2024-03-15 quotes (63 quotes)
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

    # Offline NLS to anchor initial point & fixed chain-independent noise scale sigma_hat_mkt
    opt_nls = least_squares(
        lambda xi: eval_dce_ens_quotes(xi, dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms_95)[0] - y_obs,
        DCE_X0, bounds=(DCE_LO, DCE_HI), max_nfev=80,
    )
    sig_hat_mkt = float(np.sqrt(np.mean(opt_nls.fun ** 2)))
    pred_nls, wconf_nls, _ = eval_dce_ens_quotes(
        opt_nls.x, dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms_95
    )
    fom_nls = eval_fom_dce_quotes(opt_nls.x[0], opt_nls.x[1:5], taus_unique, x_groups, K_groups)
    rom_fom_mae_nls = float(np.mean(np.abs(pred_nls - fom_nls)))

    phys_scale = sig_hat_mkt / np.sqrt(float(n_quotes))
    c_gate = 4.10
    tau_gate = c_gate * phys_scale
    print(f"[DCE 2024-03-15] n={n_quotes}, q_rms_95={q_rms_95:.3f}, sig_hat_mkt={sig_hat_mkt:.3f} CNY/ton, "
          f"phys_scale={phys_scale:.4f}, tau_gate={tau_gate:.4f}, w_conf2(NLS)={wconf_nls:.4f}, ROM-FOM MAE={rom_fom_mae_nls:.4f} CNY/ton", flush=True)

    # Converged 4x4,000 Adaptive Metropolis pilot on fast emulator (freeze covariance after 1,500)
    rng_em = np.random.default_rng(20240315)
    em_chains = []
    init_step = np.diag(np.array([0.0010, 0.28, 0.0020, 0.035, 0.04, 0.07]) ** 2)
    for c in range(4):
        th = np.append(opt_nls.x, np.log(sig_hat_mkt))
        th[:5] = np.clip(th[:5] + np.array([0.0015, 0.20, 0.0015, 0.025, 0.03]) * rng_em.standard_normal(5), DCE_LO + 1e-4, DCE_HI - 1e-4)
        p_c, _, _ = eval_dce_ens_quotes(th[:5], dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms_95)
        ll_c = logpost_gauss(p_c, y_obs, th[5])
        ch = np.zeros((4000, 6))
        chol_am = np.linalg.cholesky(init_step)
        for it in range(4000):
            if it in (400, 800, 1200, 1500):
                emp_c = np.cov(ch[max(0, it - 400):it].T) + 1e-10 * np.eye(6)
                chol_am = np.linalg.cholesky((2.38 ** 2 / 6.0) * emp_c)
            pr = th + chol_am @ rng_em.standard_normal(6)
            if in_dce_box(pr):
                p_p, _, _ = eval_dce_ens_quotes(pr[:5], dce_ens, dce_interps, taus_unique, x_groups, K_groups, q_rms_95)
                ll_p = logpost_gauss(p_p, y_obs, pr[5])
                if np.log(rng_em.random()) < (ll_p - ll_c):
                    th, ll_c = pr, ll_p
            ch[it] = th
        em_chains.append(ch[1500:])
    em_3d = np.stack(em_chains, axis=0)
    em_pool = em_3d.reshape(-1, 6)
    em_cov = np.cov(em_pool.T) + 1e-10 * np.eye(6)
    chol_prop = np.linalg.cholesky((2.38 ** 2 / 6.0) * em_cov)
    em_rh, em_be, _ = p0.vehtari_diagnostics(em_3d)
    print(f"[DCE Emulator AM 4x4000] max Rhat={max(em_rh):.4f}, min bulk ESS={min(em_be):.1f}", flush=True)

    # Initialize 4 chains from well-dispersed draws of the converged emulator posterior
    n_chains = 4
    rng_init = np.random.default_rng(20261212)
    pick_idx = rng_init.choice(len(em_pool), size=n_chains, replace=False)
    states = [{"cached": False, "w_cur": em_pool[idx].copy()} for idx in pick_idx]

    # Run initial 4x600 = 2,400 steps; extend by +250/chain if max split-Rhat >= 1.09 (up to 4x1100)
    burn_in = 100
    chunk_schedule = [600, 250, 250]
    chains_acc = [[] for _ in range(n_chains)]
    wconf_acc = [[] for _ in range(n_chains)]
    tot_fom = tot_inb = tot_byp = tot_s1 = tot_s2 = tot_acc = 0
    total_steps_per_chain = 0
    t_cg = time.perf_counter()

    for stage_idx, n_chunk in enumerate(chunk_schedule):
        tasks = [
            (20261212 + 1000 * stage_idx + 100 * c, n_chunk, states[c], chol_prop, y_obs,
             dce_ens, Phi_dce, taus_unique, x_groups, K_groups, q_rms_95, tau_gate)
            for c in range(n_chains)
        ]
        with ProcessPoolExecutor(max_workers=2) as ex:
            outs = list(ex.map(run_dce_cgda_worker, tasks))

        for c in range(n_chains):
            chains_acc[c].append(outs[c]["chain"])
            wconf_acc[c].append(outs[c]["wconf_trace"])
            states[c] = outs[c]["end_state"]
            tot_fom += outs[c]["fom_calls"]
            tot_inb += outs[c]["in_bounds"]
            tot_byp += outs[c]["gate_bypass"]
            tot_s1 += outs[c]["s1_pass"]
            tot_s2 += outs[c]["s2_acc"]
            tot_acc += outs[c]["total_acc"]

        total_steps_per_chain += n_chunk
        full_chains = [np.vstack(chains_acc[c]) for c in range(n_chains)]
        ch_3d = np.stack([fc[burn_in:] for fc in full_chains], axis=0)
        rh, be, te = p0.vehtari_diagnostics(ch_3d)
        wall_so_far = time.perf_counter() - t_cg
        print(f"[DCE CG-DA Stage {stage_idx}] {n_chains}x{total_steps_per_chain}={n_chains*total_steps_per_chain} steps, "
              f"FOM={tot_fom}, max Rhat={max(rh):.4f}, min ESS={min(be):.1f}, mean ESS={np.mean(be):.1f}, wall={wall_so_far:.1f}s", flush=True)
        if max(rh) < 1.09:
            break

    wall_cg = time.perf_counter() - t_cg
    full_chains = [np.vstack(chains_acc[c]) for c in range(n_chains)]
    full_wconf = [np.concatenate(wconf_acc[c]) for c in range(n_chains)]
    ch_3d = np.stack([fc[burn_in:] for fc in full_chains], axis=0)
    rh, be, te = p0.vehtari_diagnostics(ch_3d)
    pooled = ch_3d.reshape(-1, 6)
    wconf_all = np.concatenate([fw[burn_in:] for fw in full_wconf])
    tot_steps = n_chains * total_steps_per_chain

    names = ["v0", "kappa", "theta", "sigma", "rho", "log_sig_mkt"]
    param_summary = {}
    for i, nm in enumerate(names):
        cg_m = float(pooled[:, i].mean())
        cg_s = float(pooled[:, i].std(ddof=1))
        em_m = float(em_pool[:, i].mean())
        em_s = float(em_pool[:, i].std(ddof=1))
        param_summary[nm] = {
            "cgda_mean": cg_m,
            "cgda_sd": cg_s,
            "cgda_cri95": [float(np.percentile(pooled[:, i], 2.5)), float(np.percentile(pooled[:, i], 97.5))],
            "em_mean": em_m,
            "em_sd": em_s,
            "shift_in_sd": float(abs(cg_m - em_m) / max(cg_s, 1e-12)),
            "split_rhat": float(rh[i]),
            "bulk_ess": float(be[i]),
            "tail_ess": float(te[i]),
        }

    out = {
        "date": "2024-03-15",
        "n_quotes": int(n_quotes),
        "n_chains": n_chains,
        "n_steps_per_chain": int(total_steps_per_chain),
        "burn_in": burn_in,
        "post_burnin_draws": int(pooled.shape[0]),
        "B_ensemble": 5,
        "n_cal_traj": n_cal_traj,
        "q_rms_95": q_rms_95,
        "sig_hat_mkt_nls": sig_hat_mkt,
        "phys_scale": phys_scale,
        "c_gate": c_gate,
        "tau_gate": tau_gate,
        "wconf2_nls": wconf_nls,
        "wconf2_post_median": float(np.median(wconf_all)),
        "wconf2_post_max": float(np.max(wconf_all)),
        "rom_fom_mae_nls_cny": rom_fom_mae_nls,
        "wall_s_2core": float(wall_cg),
        "total_wall_s": float(time.perf_counter() - t0),
        "fom_calls": int(tot_fom),
        "fom_reduction_pct_vs_direct": float(100.0 * (1.0 - tot_fom / (tot_steps + n_chains))),
        "in_bounds_pct": float(100.0 * tot_inb / tot_steps),
        "gate_bypass_pct": float(100.0 * tot_byp / max(tot_inb, 1)),
        "s1_pass_pct": float(100.0 * tot_s1 / max(tot_inb - tot_byp, 1)),
        "s2_acc_pct": float(100.0 * tot_s2 / max(tot_s1, 1)),
        "overall_acc_pct": float(100.0 * tot_acc / tot_steps),
        "max_split_rhat": float(max(rh)),
        "min_bulk_ess": float(min(be)),
        "mean_bulk_ess_6d": float(np.mean(be)),
        "ess_per_100_fom": float(100.0 * np.mean(be) / max(tot_fom, 1)),
        "params": param_summary,
    }
    out_path = os.path.join(ROOT_DIR, "data", "results_json", "stco_dce_mar15_cgda.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
