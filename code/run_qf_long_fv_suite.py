"""
Extended-Chain Exact-Target Benchmark at Sparse Feller-Violating Corner mu_FV (4 x 2,000)
=========================================================================================
Includes all 5 exact pi_FOM-invariant methods:
  1. plain_da    (c_gate = inf)
  2. cg_da       (c_gate = 4.10)
  3. rand_bypass (cost-matched state-independent random bypass, p* from Proposition 1)
  4. ada_da      (Sherlock et al., 2017 burn-in adaptive DA)
  5. direct_fom  (c_gate = 0)

Runs 4 chains x 2,000 iterations (200 burn-in/chain -> 7,200 post-burn-in draws).
Checkpoints incrementally after each method to data/results_json/qf_long_fv_suite.json.
"""
import argparse
import json
import os
import sys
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


def run_fv_worker(args):
    method, seed, n_steps, burn_in, w_init, chol_init, y_obs, eu_ens, q_rms, tau_gate, p_bypass = args
    rng = np.random.default_rng(seed)
    w_cur = w_init.copy()

    fom_cur = p0.eval_fom_63(w_cur[:4])
    lp_fom_cur = p0s.logpost_from_pred(fom_cur, y_obs, w_cur[4])
    pred_cur, wconf_cur, _ = p0s.eval_eu_rms(eu_ens, w_cur[:4], q_rms)
    lp_em_cur = p0s.logpost_from_pred(pred_cur, y_obs, w_cur[4])

    chol = chol_init.copy()
    log_scale = 0.0
    adapt_samples = [w_cur.copy()]

    chain = np.zeros((n_steps, 5), dtype=float)
    fom_calls = 1
    in_bounds = 0
    gate_bypass = 0
    s1_pass = 0
    s2_acc = 0
    total_acc = 0

    for t in range(n_steps):
        w_prop = w_cur + np.exp(log_scale) * (chol @ rng.standard_normal(5))
        acc_this = False
        if p0s.in_prior_box(w_prop):
            in_bounds += 1
            if method == "direct_fom":
                gate_bypass += 1
                fom_prop = p0.eval_fom_63(w_prop[:4])
                fom_calls += 1
                lp_fom_prop = p0s.logpost_from_pred(fom_prop, y_obs, w_prop[4])
                if np.log(rng.random()) < (lp_fom_prop - lp_fom_cur):
                    w_cur = w_prop
                    lp_fom_cur = lp_fom_prop
                    total_acc += 1
                    acc_this = True
            elif method == "rand_bypass":
                do_bypass = rng.random() < p_bypass
                if do_bypass:
                    gate_bypass += 1
                    fom_prop = p0.eval_fom_63(w_prop[:4])
                    fom_calls += 1
                    lp_fom_prop = p0s.logpost_from_pred(fom_prop, y_obs, w_prop[4])
                    if np.log(rng.random()) < (lp_fom_prop - lp_fom_cur):
                        w_cur = w_prop
                        lp_fom_cur = lp_fom_prop
                        pred_prop, wconf_prop, _ = p0s.eval_eu_rms(eu_ens, w_prop[:4], q_rms)
                        lp_em_cur = p0s.logpost_from_pred(pred_prop, y_obs, w_prop[4])
                        wconf_cur = wconf_prop
                        total_acc += 1
                        acc_this = True
                else:
                    pred_prop, wconf_prop, _ = p0s.eval_eu_rms(eu_ens, w_prop[:4], q_rms)
                    lp_em_prop = p0s.logpost_from_pred(pred_prop, y_obs, w_prop[4])
                    if np.log(rng.random()) < (lp_em_prop - lp_em_cur):
                        s1_pass += 1
                        fom_prop = p0.eval_fom_63(w_prop[:4])
                        fom_calls += 1
                        lp_fom_prop = p0s.logpost_from_pred(fom_prop, y_obs, w_prop[4])
                        log_a2 = (lp_fom_prop - lp_fom_cur) + (lp_em_cur - lp_em_prop)
                        if np.log(rng.random()) < log_a2:
                            w_cur = w_prop
                            lp_fom_cur = lp_fom_prop
                            lp_em_cur = lp_em_prop
                            wconf_cur = wconf_prop
                            s2_acc += 1
                            total_acc += 1
                            acc_this = True
            else:
                pred_prop, wconf_prop, _ = p0s.eval_eu_rms(eu_ens, w_prop[:4], q_rms)
                lp_em_prop = p0s.logpost_from_pred(pred_prop, y_obs, w_prop[4])
                if method == "cg_da" and max(wconf_cur, wconf_prop) > tau_gate:
                    gate_bypass += 1
                    fom_prop = p0.eval_fom_63(w_prop[:4])
                    fom_calls += 1
                    lp_fom_prop = p0s.logpost_from_pred(fom_prop, y_obs, w_prop[4])
                    if np.log(rng.random()) < (lp_fom_prop - lp_fom_cur):
                        w_cur = w_prop
                        lp_fom_cur = lp_fom_prop
                        lp_em_cur = lp_em_prop
                        wconf_cur = wconf_prop
                        total_acc += 1
                        acc_this = True
                else:
                    if np.log(rng.random()) < (lp_em_prop - lp_em_cur):
                        s1_pass += 1
                        fom_prop = p0.eval_fom_63(w_prop[:4])
                        fom_calls += 1
                        lp_fom_prop = p0s.logpost_from_pred(fom_prop, y_obs, w_prop[4])
                        log_a2 = (lp_fom_prop - lp_fom_cur) + (lp_em_cur - lp_em_prop)
                        if np.log(rng.random()) < log_a2:
                            w_cur = w_prop
                            lp_fom_cur = lp_fom_prop
                            lp_em_cur = lp_em_prop
                            wconf_cur = wconf_prop
                            s2_acc += 1
                            total_acc += 1
                            acc_this = True

        chain[t] = w_cur

        if method == "ada_da" and t < burn_in:
            adapt_samples.append(w_cur.copy())
            gamma_t = 0.5 / ((t + 5.0) ** 0.6)
            log_scale = float(np.clip(log_scale + gamma_t * ((1.0 if acc_this else 0.0) - 0.234), -1.5, 1.5))
            if t >= 15 and (t + 1) % 5 == 0:
                arr = np.array(adapt_samples)
                emp_cov = np.cov(arr.T)
                base_cov = chol_init @ chol_init.T
                mix_cov = 0.5 * base_cov + 0.5 * (2.38 ** 2 / 5.0) * (emp_cov + 1e-10 * np.eye(5))
                chol = np.linalg.cholesky(mix_cov)

    return {
        "chain": chain[burn_in:],
        "fom_calls": int(fom_calls),
        "in_bounds": int(in_bounds),
        "gate_bypass": int(gate_bypass),
        "s1_pass": int(s1_pass),
        "s2_acc": int(s2_acc),
        "total_acc": int(total_acc),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["plain_da", "cg_da", "rand_bypass", "ada_da", "direct_fom"])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--burn", type=int, default=200)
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

    n_chains, n_steps, burn_in = 4, args.steps, args.burn
    tau_gate_410 = 4.10 * p0s.PHYS_SCALE

    rng_init = np.random.default_rng(20261212)
    sd_diag = np.sqrt(np.diag(gn_cov))
    inits = []
    for c in range(n_chains):
        w0 = np.append(p0s.MU_FV, np.log(p0s.SIG_OBS)) + 0.75 * sd_diag * rng_init.standard_normal(5)
        w0[:4] = np.clip(w0[:4], p0.BOX_LO + 1e-4, p0.BOX_HI - 1e-4)
        w0[4] = float(np.clip(w0[4], p0.LOG_SIG_LO + 0.05, p0.LOG_SIG_HI - 0.05))
        inits.append(w0)

    out_path = os.path.join(ROOT_DIR, "data", "results_json", "qf_long_fv_suite.json")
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
        p_byp = 0.0
        if method == "rand_bypass":
            if "cg_da" in res["methods"] and "plain_da" in res["methods"]:
                c_cg = (res["methods"]["cg_da"]["fom_calls"] - n_chains) / max(res["methods"]["cg_da"]["in_bounds_pct"] / 100.0 * n_chains * n_steps, 1.0)
                c_da = (res["methods"]["plain_da"]["fom_calls"] - n_chains) / max(res["methods"]["plain_da"]["in_bounds_pct"] / 100.0 * n_chains * n_steps, 1.0)
                p_byp = float(np.clip((c_cg - c_da) / max(1.0 - c_da, 1e-6), 0.0, 1.0))
            else:
                p_byp = 0.8317
            res["p_star_rand_bypass"] = p_byp
            print(f"[rand_bypass] Using cost-matched p* = {p_byp:.4f}", flush=True)

        tm = time.perf_counter()
        tau_m = tau_gate_410 if method == "cg_da" else (0.0 if method == "direct_fom" else 1e9)
        tasks = [
            (method, 88000 + 100 * c, n_steps, burn_in, inits[c], chol_prop, y_obs, eu_ens, q_rms_95, tau_m, p_byp)
            for c in range(n_chains)
        ]
        with ProcessPoolExecutor(max_workers=2) as ex:
            outs = list(ex.map(run_fv_worker, tasks))
        wall_m = time.perf_counter() - tm
        summary = p0s.summarize_runs(outs, wall_m, n_chains * n_steps)
        if method == "rand_bypass":
            summary["p_star"] = p_byp
        res["methods"][method] = summary
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
        print(
            f"[mu_FV 4x{n_steps} {method:11s}] wall={wall_m:6.1f}s | FOM={summary['fom_calls']:4d} ({summary['fom_pct']:5.1f}%) | "
            f"Byp={summary['gate_bypass_pct']:5.1f}% | S2={summary['s2_acc_pct']:5.1f}% | Acc={summary['overall_acc_pct']:5.1f}% | "
            f"maxRhat={summary['max_rhat_5d']:.4f} | meanESS={summary['mean_bulk_ess_4d']:5.1f} | minESS={summary['min_bulk_ess_4d']:5.1f} | "
            f"ESS/100={summary['ess_per_100_fom']:5.2f} | ESS/s={summary['ess_per_sec']:.4f}",
            flush=True,
        )

    print(f"Finished requested methods in {time.perf_counter() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
