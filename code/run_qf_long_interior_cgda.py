"""
Extended-Chain Exact-Target Interior CG-DA-MCMC at mu* (4 x 2,500)
==================================================================
Runs 4 chains x 2,500 iterations (250 burn-in/chain -> 9,000 post-burn-in draws)
targeting exact pi_FOM at mu* = (1.15, 0.035, 0.45, -0.55), sigma_eps = 5e-5.
Outputs: data/results_json/qf_long_interior_cgda.json
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

import rom
import run_p0_fixes_v25 as p0
import run_v30_long_chain_cgda as v30


def main():
    t_start = time.perf_counter()
    data = np.load(v30.NPZ_PATH)
    X_tr_all, A_tr_all, E_tr_all = data["X_tr"], data["A_tr"], data["E_tr"]
    X_va_all, A_va_all, E_va_all = data["X_va"], data["A_va"], data["E_va"]
    n_pos = 10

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

    p_true = p0.eval_fom_63(v30.MU_STAR)
    y_obs = p_true + np.random.default_rng(4242).normal(0.0, v30.SIG_TRUE, size=v30.N_QUOTES)
    _, wconf_star, _ = v30.eval_eu_rms(eu_ens, v30.MU_STAR, q_rms_95)
    em_cov, em_mean, _ = v30.build_offline_em_cov(eu_ens, y_obs)
    chol_prop = np.linalg.cholesky((2.38 ** 2 / 5.0) * em_cov)

    n_chains, n_steps, burn_in = 4, 2500, 250
    rng_init = np.random.default_rng(777)
    tasks = []
    for c in range(n_chains):
        w0 = em_mean + 1.2 * (np.linalg.cholesky(em_cov) @ rng_init.standard_normal(5))
        w0[:4] = np.clip(w0[:4], p0.BOX_LO + 1e-4, p0.BOX_HI - 1e-4)
        w0[4] = float(np.clip(w0[4], p0.LOG_SIG_LO + 0.1, p0.LOG_SIG_HI - 0.1))
        tasks.append((c + 1, 2000 + 37 * c, n_steps, burn_in, w0, chol_prop, y_obs, eu_ens, q_rms_95, v30.TAU_GATE))

    print(f"[Interior Long 4x{n_steps}] Offline ready in {time.perf_counter()-t_start:.1f}s, starting MCMC...", flush=True)
    t_mcmc = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as ex:
        outs = list(ex.map(v30.run_chain_worker, tasks))
    wall_mcmc = time.perf_counter() - t_mcmc

    ch = np.stack([o["chain"] for o in outs], axis=0)
    rh, be, te = p0.vehtari_diagnostics(ch)
    pooled = ch.reshape(-1, 5)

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
        "tau_gate": v30.TAU_GATE,
        "c_gate": v30.C_GATE,
        "wall_mcmc_s": float(wall_mcmc),
        "fom_calls": int(tot_fom),
        "fom_pct_of_steps": 100.0 * tot_fom / tot_steps,
        "fom_reduction_pct": 100.0 * (1.0 - tot_fom / (tot_steps + n_chains)),
        "gate_bypass_pct": 100.0 * tot_byp / max(tot_inb, 1),
        "s1_pass_pct": 100.0 * tot_s1 / max(tot_inb - tot_byp, 1),
        "s2_acc_pct": 100.0 * tot_s2 / max(tot_s1, 1),
        "overall_acc_pct": 100.0 * tot_acc / tot_steps,
        "param_names": ["kappa", "theta", "sigma", "rho", "log_sigma_eps"],
        "true_5d": [float(x) for x in np.concatenate([v30.MU_STAR, [np.log(v30.SIG_TRUE)]])],
        "post_mean_5d": [float(x) for x in pooled.mean(axis=0)],
        "post_sd_5d": [float(x) for x in pooled.std(axis=0, ddof=1)],
        "cri_95_lo_5d": [float(x) for x in np.quantile(pooled, 0.025, axis=0)],
        "cri_95_hi_5d": [float(x) for x in np.quantile(pooled, 0.975, axis=0)],
        "split_rhat_5d": [float(x) for x in rh],
        "max_split_rhat": float(max(rh)),
        "bulk_ess_5d": [float(x) for x in be],
        "min_bulk_ess": float(min(be)),
        "mean_bulk_ess_4d": float(np.mean(be[:4])),
        "tail_ess_5d": [float(x) for x in te],
        "min_tail_ess": float(min(te)),
        "ess_per_100_fom_mean4d": 100.0 * float(np.mean(be[:4])) / max(tot_fom, 1),
    }

    out_path = ROOT / "data/results_json/qf_long_interior_cgda.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[Interior Long 4x{n_steps} DONE] wall={wall_mcmc:.1f}s | FOM={tot_fom} | maxRhat={max(rh):.4f} | minBulkESS={min(be):.1f}", flush=True)


if __name__ == "__main__":
    main()
