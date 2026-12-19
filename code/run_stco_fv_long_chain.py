"""
Converged Long-Chain Exact-Target Benchmark at Severe Feller-Violating Corner mu_FV
===================================================================================
Extends the four-method comparison at mu_FV = (0.94, 0.027, 0.51, -0.82)
(N_tr=32, B=5, N_cal=80, sigma_obs=1e-4, n=63) to 4x500 = 2,000 MH steps
(100 burn-in/chain -> 1,600 post-burn-in exact pi_FOM draws) so CG-DA-MCMC
achieves full multi-chain convergence (max split-Rhat < 1.10).
Checkpoints incrementally to data/results_json/stco_fv_long_chain.json.
"""
import argparse
import os
import sys
import json
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
WORKSPACE_DIR = os.path.dirname(ROOT_DIR)
sys.path.insert(0, CODE_DIR)

import rom
import run_p0_fixes_v25 as p0
import run_jcgs_p0_mcmc_suite as p0s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["cg_da", "ada_da", "plain_da", "direct_fom"])
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--burn", type=int, default=100)
    args = ap.parse_args()

    t0 = time.perf_counter()
    npz_path = os.path.join(WORKSPACE_DIR, "artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz")
    data = np.load(npz_path)
    X_tr_all, A_tr_all, E_tr_all = data["X_tr"], data["A_tr"], data["E_tr"]
    X_va_all, A_va_all, E_va_all = data["X_va"], data["A_va"], data["E_va"]
    n_pos, n_tr = 10, 32

    X_tr, A_tr, E_tr = X_tr_all[: n_tr * n_pos], A_tr_all[: n_tr * n_pos], E_tr_all[: n_tr * n_pos]
    X_cal, A_cal, E_cal = (
        X_tr_all[100 * n_pos : 180 * n_pos],
        A_tr_all[100 * n_pos : 180 * n_pos],
        E_tr_all[100 * n_pos : 180 * n_pos],
    )
    Phi_eu, _ = p0.build_pod_svd((A_tr - E_tr).T, m=16)
    eu_ens = [p0.fit_eu_anchored(X_tr, A_tr, E_tr, X_va_all, A_va_all, E_va_all, Phi_eu, seed=42 + 100 * m) for m in range(5)]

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

    fom_fv = p0.eval_fom_63(p0s.MU_FV)
    y_obs = fom_fv + np.random.default_rng(20261211).normal(0.0, p0s.SIG_OBS, size=p0s.N_QUOTES)

    gn_cov = p0s.build_local_gn_cov(eu_ens, p0s.MU_FV, p0s.SIG_OBS)
    chol_prop = np.linalg.cholesky((2.38 ** 2 / 5.0) * gn_cov)

    n_chains = 4
    n_steps = args.steps
    burn_in = args.burn
    tau_gate_410 = 4.10 * p0s.PHYS_SCALE

    rng_init = np.random.default_rng(20261212)
    sd_diag = np.sqrt(np.diag(gn_cov))
    inits = []
    for c in range(n_chains):
        w0 = np.append(p0s.MU_FV, np.log(p0s.SIG_OBS)) + 0.75 * sd_diag * rng_init.standard_normal(5)
        w0[:4] = np.clip(w0[:4], p0.BOX_LO + 1e-4, p0.BOX_HI - 1e-4)
        w0[4] = float(np.clip(w0[4], p0.LOG_SIG_LO + 0.05, p0.LOG_SIG_HI - 0.05))
        inits.append(w0)

    out_path = os.path.join(ROOT_DIR, "data", "results_json", "stco_fv_long_chain.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {
        "mu_fv": p0s.MU_FV.tolist(),
        "sigma_obs": p0s.SIG_OBS,
        "phys_scale": p0s.PHYS_SCALE,
        "q_rms_95": q_rms_95,
        "n_chains": n_chains,
        "n_steps_per_chain": n_steps,
        "burn_in": burn_in,
        "c_gate_cgda": 4.10,
        "tau_gate_cgda": tau_gate_410,
        "methods": {},
    }

    for method in args.methods:
        tm = time.perf_counter()
        tau_m = tau_gate_410 if method == "cg_da" else (0.0 if method == "direct_fom" else 1e9)
        tasks = [
            (method, 77000 + 100 * c, n_steps, burn_in, inits[c], chol_prop, y_obs, eu_ens, q_rms_95, tau_m)
            for c in range(n_chains)
        ]
        with ProcessPoolExecutor(max_workers=2) as ex:
            outs = list(ex.map(p0s.run_chain_worker, tasks))
        wall_m = time.perf_counter() - tm
        summary = p0s.summarize_runs(outs, wall_m, n_chains * n_steps)
        res["methods"][method] = summary
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
        print(
            f"[mu_FV 4x{n_steps} {method:10s}] wall={wall_m:6.1f}s | FOM={summary['fom_calls']:4d} ({summary['fom_pct']:5.1f}%) | "
            f"Byp={summary['gate_bypass_pct']:5.1f}% | S2={summary['s2_acc_pct']:5.1f}% | Acc={summary['overall_acc_pct']:5.1f}% | "
            f"maxRhat4D={summary['max_rhat_4d']:.3f} (5D={summary['max_rhat_5d']:.3f}) | "
            f"ESS={summary['mean_bulk_ess_4d']:5.1f} | ESS/100={summary['ess_per_100_fom']:5.2f} | ESS/s={summary['ess_per_sec']:.4f}",
            flush=True,
        )

    print(f"All requested methods finished in {time.perf_counter() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
