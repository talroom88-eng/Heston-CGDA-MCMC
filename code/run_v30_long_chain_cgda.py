#!/usr/bin/env python3
"""
Genuinely Converged Long-Chain Exact-Target CG-DA-MCMC Benchmark (v30.2)
========================================================================
Runs 4 independent chains x 500 MH steps (2,000 total steps, 100 burn-in per chain
-> 1,600 post-burn-in exact pi_FOM draws) on the canonical interior benchmark
mu* = (1.15, 0.035, 0.45, -0.55), sigma_eps = 5e-5, n = 63 quotes (exact same
y_obs as Table 5 and Table 6 Panel A), using:
  - Disjoint 100/20/80 Euro-core POD-NN ensemble (B = 5)
  - RMS quote-panel split-conformal half-width w_conf,2(mu) = q_0.95^(2) * s_rms(mu)
  - Fixed chain-independent noise plug-in sigma_hat = 5e-5, tau_gate = 4.10 * sigma_hat / sqrt(63)
  - Proposal covariance Sigma_prop = (2.38^2 / 5) * Sigma_em from fast offline emulator AM-MCMC
  - 2-worker parallel execution across chains (OMP/BLAS=1)

Outputs:
  data/results_json/v30_long_chain_cgda.json
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import rom
import run_p0_fixes_v25 as p0

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "data/results_json/v30_long_chain_cgda.json"
NPZ_PATH = ROOT.parent / "artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz"

MU_STAR = p0.MU_CANON.copy()
SIG_TRUE = 5.0e-5
N_QUOTES = 63
PHYS_SCALE = SIG_TRUE / np.sqrt(float(N_QUOTES))
C_GATE = 4.10
TAU_GATE = C_GATE * PHYS_SCALE


def in_box(w):
    mu, ls = w[:4], w[4]
    return (
        np.all(mu >= p0.BOX_LO)
        and np.all(mu <= p0.BOX_HI)
        and (p0.LOG_SIG_LO <= ls <= p0.LOG_SIG_HI)
    )


def logpost_from_pred(pred, y_obs, log_sig):
    sig = float(np.exp(log_sig))
    r = y_obs - pred
    return -0.5 * N_QUOTES * np.log(2.0 * np.pi * sig * sig) - 0.5 * float(np.dot(r, r)) / (sig * sig)


def eval_eu_rms(eu_ens, mu, q_rms):
    pred, sd = p0.eval_eu_quotes_ens(eu_ens, mu)
    s_rms = float(np.sqrt(np.mean(sd ** 2)))
    return pred, q_rms * s_rms, s_rms


def build_offline_em_cov(eu_ens, y_obs):
    """Fast 1-chain 3,000-step emulator-only AM-MCMC to get well-conditioned 5x5 Sigma_em."""
    rng = np.random.default_rng(20261212)
    w = np.concatenate([MU_STAR, [np.log(SIG_TRUE)]])
    pred, _ = p0.eval_eu_quotes_ens(eu_ens, w[:4])
    lp = logpost_from_pred(pred, y_obs, w[4])
    step_sd = np.array([0.012, 0.0006, 0.008, 0.009, 0.10])
    cov = np.diag(step_sd ** 2)
    chol = np.linalg.cholesky(cov)
    draws = []
    for t in range(3000):
        wp = w + chol @ rng.standard_normal(5)
        if in_box(wp):
            pp, _ = p0.eval_eu_quotes_ens(eu_ens, wp[:4])
            lpp = logpost_from_pred(pp, y_obs, wp[4])
            if np.log(rng.random()) < (lpp - lp):
                w, lp = wp, lpp
        draws.append(w.copy())
        if t in (300, 600, 1000, 1500):
            arr = np.array(draws[100:])
            cov = (2.38 ** 2 / 5.0) * (np.cov(arr.T) + 1e-12 * np.eye(5))
            chol = np.linalg.cholesky(cov)
    arr = np.array(draws[1000:])
    return np.cov(arr.T), arr.mean(axis=0), arr.std(axis=0, ddof=1)


def run_chain_worker(args):
    chain_id, seed, n_steps, burn_in, w_init, chol_prop, y_obs, eu_ens, q_rms, tau_gate = args
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    w_cur = w_init.copy()

    fom_cur = p0.eval_fom_63(w_cur[:4])
    lp_fom_cur = logpost_from_pred(fom_cur, y_obs, w_cur[4])
    pred_cur, wconf_cur, _ = eval_eu_rms(eu_ens, w_cur[:4], q_rms)
    lp_em_cur = logpost_from_pred(pred_cur, y_obs, w_cur[4])

    chain = np.zeros((n_steps, 5), dtype=float)
    fom_calls = 1
    in_bounds = 0
    gate_bypass = 0
    s1_pass = 0
    s2_acc = 0
    total_acc = 0

    for t in range(n_steps):
        w_prop = w_cur + chol_prop @ rng.standard_normal(5)
        if in_box(w_prop):
            in_bounds += 1
            pred_prop, wconf_prop, _ = eval_eu_rms(eu_ens, w_prop[:4], q_rms)
            lp_em_prop = logpost_from_pred(pred_prop, y_obs, w_prop[4])

            if max(wconf_cur, wconf_prop) > tau_gate:
                gate_bypass += 1
                fom_prop = p0.eval_fom_63(w_prop[:4])
                fom_calls += 1
                lp_fom_prop = logpost_from_pred(fom_prop, y_obs, w_prop[4])
                if np.log(rng.random()) < (lp_fom_prop - lp_fom_cur):
                    w_cur = w_prop
                    lp_fom_cur = lp_fom_prop
                    lp_em_cur = lp_em_prop
                    wconf_cur = wconf_prop
                    total_acc += 1
            else:
                if np.log(rng.random()) < (lp_em_prop - lp_em_cur):
                    s1_pass += 1
                    fom_prop = p0.eval_fom_63(w_prop[:4])
                    fom_calls += 1
                    lp_fom_prop = logpost_from_pred(fom_prop, y_obs, w_prop[4])
                    log_a2 = (lp_fom_prop - lp_fom_cur) + (lp_em_cur - lp_em_prop)
                    if np.log(rng.random()) < log_a2:
                        w_cur = w_prop
                        lp_fom_cur = lp_fom_prop
                        lp_em_cur = lp_em_prop
                        wconf_cur = wconf_prop
                        s2_acc += 1
                        total_acc += 1
        chain[t] = w_cur
        if (t + 1) % 100 == 0:
            print(
                f"  [Chain {chain_id}] step {t+1}/{n_steps} | FOM={fom_calls} | "
                f"S1={s1_pass} | S2={s2_acc} | Acc={total_acc} | Bypass={gate_bypass} | "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    return {
        "chain_id": chain_id,
        "chain": chain[burn_in:],
        "fom_calls": int(fom_calls),
        "in_bounds": int(in_bounds),
        "gate_bypass": int(gate_bypass),
        "s1_pass": int(s1_pass),
        "s2_acc": int(s2_acc),
        "total_acc": int(total_acc),
        "wall_s": float(time.perf_counter() - t0),
    }


def main():
    t_start = time.perf_counter()
    print("=== v30.2 Converged Long-Chain Exact-Target CG-DA-MCMC (4 x 500 steps) ===", flush=True)

    data = np.load(NPZ_PATH)
    X_tr_all, A_tr_all, E_tr_all = data["X_tr"], data["A_tr"], data["E_tr"]
    X_va_all, A_va_all, E_va_all = data["X_va"], data["A_va"], data["E_va"]
    n_pos = 10

    # Disjoint 100 train / 20 val / 80 cal split (matches Section 4.3 & Table 5)
    X_tr, A_tr, E_tr = X_tr_all[: 100 * n_pos], A_tr_all[: 100 * n_pos], E_tr_all[: 100 * n_pos]
    X_cal, A_cal, E_cal = (
        X_tr_all[100 * n_pos : 180 * n_pos],
        A_tr_all[100 * n_pos : 180 * n_pos],
        E_tr_all[100 * n_pos : 180 * n_pos],
    )
    Phi_eu, _ = p0.build_pod_svd((A_tr - E_tr).T, m=16)
    eu_ens = [
        p0.fit_eu_anchored(X_tr, A_tr, E_tr, X_va_all, A_va_all, E_va_all, Phi_eu, seed=42 + 100 * b)
        for b in range(5)
    ]

    # Calibrate RMS quote-panel split-conformal quantile on 80 disjoint trajectories
    Phi_q = Phi_eu[p0.CAL_NODE_IDX, :]
    scores_rms = []
    for traj in range(80):
        err_sq, sd_sq = [], []
        for ti in [2, 5, 9]:
            row = traj * n_pos + ti
            xq = X_cal[row : row + 1]
            eta = float(xq[0, 0])
            preds = np.array(
                [E_cal[row, p0.CAL_NODE_IDX] + eta * (Phi_q @ rom.predict_mlp(m["bundle"], xq)[0]) for m in eu_ens]
            )
            err_sq.append((A_cal[row, p0.CAL_NODE_IDX] - preds.mean(0)) ** 2)
            sd_sq.append(np.maximum(preds.std(0, ddof=1), 1e-10) ** 2)
        scores_rms.append(float(np.sqrt(np.mean(np.concatenate(err_sq))) / np.sqrt(np.mean(np.concatenate(sd_sq)))))
    q_rms_95 = float(np.sort(scores_rms)[min(int(np.ceil(81 * 0.95)) - 1, 79)])

    # Exact same y_obs as Table 5 and Table 6 Panel A
    p_true = p0.eval_fom_63(MU_STAR)
    y_obs = p_true + np.random.default_rng(4242).normal(0.0, SIG_TRUE, size=N_QUOTES)
    _, wconf_star, srms_star = eval_eu_rms(eu_ens, MU_STAR, q_rms_95)
    print(
        f"Offline ready in {time.perf_counter()-t_start:.1f}s | q_rms_95={q_rms_95:.3f} | "
        f"w_conf,2(mu*)={wconf_star:.3e} | tau_gate={TAU_GATE:.3e}",
        flush=True,
    )

    em_cov, em_mean, em_sd = build_offline_em_cov(eu_ens, y_obs)
    chol_prop = np.linalg.cholesky((2.38 ** 2 / 5.0) * em_cov)
    print(f"Emulator-only AM-MCMC mean={np.round(em_mean, 5)}, sd={np.round(em_sd, 5)}", flush=True)

    # 4 overdispersed starting points around emulator posterior mean
    rng_init = np.random.default_rng(777)
    n_chains, n_steps, burn_in = 4, 500, 100
    tasks = []
    for c in range(n_chains):
        w0 = em_mean + 1.2 * (np.linalg.cholesky(em_cov) @ rng_init.standard_normal(5))
        w0[:4] = np.clip(w0[:4], p0.BOX_LO + 1e-4, p0.BOX_HI - 1e-4)
        w0[4] = float(np.clip(w0[4], p0.LOG_SIG_LO + 0.1, p0.LOG_SIG_HI - 0.1))
        tasks.append((c + 1, 1000 + 37 * c, n_steps, burn_in, w0, chol_prop, y_obs, eu_ens, q_rms_95, TAU_GATE))

    t_mcmc = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as ex:
        outs = list(ex.map(run_chain_worker, tasks))
    wall_mcmc = time.perf_counter() - t_mcmc

    ch = np.stack([o["chain"] for o in outs], axis=0)  # (4, 400, 5)
    rh, be, te = p0.vehtari_diagnostics(ch)
    pooled = ch.reshape(-1, 5)
    mean_5d = pooled.mean(axis=0)
    sd_5d = pooled.std(axis=0, ddof=1)
    q025_5d = np.quantile(pooled, 0.025, axis=0)
    q975_5d = np.quantile(pooled, 0.975, axis=0)

    tot_steps = n_chains * n_steps
    tot_fom = sum(o["fom_calls"] for o in outs)
    tot_inb = sum(o["in_bounds"] for o in outs)
    tot_byp = sum(o["gate_bypass"] for o in outs)
    tot_s1 = sum(o["s1_pass"] for o in outs)
    tot_s2 = sum(o["s2_acc"] for o in outs)
    tot_acc = sum(o["total_acc"] for o in outs)

    res = {
        "n_chains": n_chains,
        "n_steps_per_chain": n_steps,
        "burn_in": burn_in,
        "post_burnin_draws": int(pooled.shape[0]),
        "q_rms_95": q_rms_95,
        "w_conf2_mu_star": wconf_star,
        "tau_gate": TAU_GATE,
        "c_gate": C_GATE,
        "wall_mcmc_s": float(wall_mcmc),
        "fom_calls": int(tot_fom),
        "fom_pct_of_steps": 100.0 * tot_fom / tot_steps,
        "fom_reduction_pct": 100.0 * (1.0 - tot_fom / (tot_steps + n_chains)),
        "gate_bypass_pct": 100.0 * tot_byp / max(tot_inb, 1),
        "s1_pass_pct": 100.0 * tot_s1 / max(tot_inb - tot_byp, 1),
        "s2_acc_pct": 100.0 * tot_s2 / max(tot_s1, 1),
        "overall_acc_pct": 100.0 * tot_acc / tot_steps,
        "param_names": ["kappa", "theta", "sigma", "rho", "log_sigma_eps"],
        "true_5d": [float(x) for x in np.concatenate([MU_STAR, [np.log(SIG_TRUE)]])],
        "post_mean_5d": [float(x) for x in mean_5d],
        "post_sd_5d": [float(x) for x in sd_5d],
        "cri_95_lo_5d": [float(x) for x in q025_5d],
        "cri_95_hi_5d": [float(x) for x in q975_5d],
        "split_rhat_5d": [float(x) for x in rh],
        "max_split_rhat": float(max(rh)),
        "bulk_ess_5d": [float(x) for x in be],
        "min_bulk_ess": float(min(be)),
        "mean_bulk_ess_4d": float(np.mean(be[:4])),
        "tail_ess_5d": [float(x) for x in te],
        "min_tail_ess": float(min(te)),
        "ess_per_100_fom_mean4d": 100.0 * float(np.mean(be[:4])) / max(tot_fom, 1),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print("\n=== FINAL CONVERGED LONG-CHAIN CG-DA-MCMC SUMMARY ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
