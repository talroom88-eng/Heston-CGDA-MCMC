"""
JCGS P0 Long-Chain MCMC Benchmark & Physical-Scale Conformal Gate Sweep (Modular)
=================================================================================
- Sparse-training European-core POD-NN (N_tr=32, M=5, N_cal=80) with RMS
  quote-panel split-conformal half-width w_conf,2(mu) = q_0.95^(2) * s_rms(mu).
- Local Gauss-Newton proposal covariance at mu_FV (computed in <0.1s via emulator
  Jacobian) so exact MH achieves near-optimal ~23% acceptance.
- Severe Feller-violating corner: mu_FV = (0.94, 0.027, 0.51, -0.82), Feller=0.195,
  sigma_obs = 1.0e-4, n = 63 quotes, phys_scale = sigma_obs / sqrt(n) = 1.26e-5.
- Run modularly via --methods to avoid timeouts while checkpointing to JSON.
"""
import argparse
import os
import json
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from paths import RESULTS_DIR, ROOT_DIR, ensure_dirs
import rom
import run_p0_fixes_v25 as p0

ensure_dirs()

MU_FV = np.array([0.94, 0.027, 0.51, -0.82], dtype=float)
SIG_OBS = 1.0e-4
N_QUOTES = 63
PHYS_SCALE = SIG_OBS / np.sqrt(float(N_QUOTES))


def eval_eu_rms(eu_ens, mu, q_rms):
    pred, sd = p0.eval_eu_quotes_ens(eu_ens, mu)
    s_rms = float(np.sqrt(np.mean(sd ** 2)))
    return pred, q_rms * s_rms, s_rms


def logpost_from_pred(pred, y_obs, log_sig):
    sig = float(np.exp(log_sig))
    r = y_obs - pred
    return -0.5 * N_QUOTES * np.log(2.0 * np.pi * sig * sig) - 0.5 * float(np.dot(r, r)) / (sig * sig)


def in_prior_box(w):
    mu, ls = w[:4], w[4]
    return (
        np.all(mu >= p0.BOX_LO)
        and np.all(mu <= p0.BOX_HI)
        and (p0.LOG_SIG_LO <= ls <= p0.LOG_SIG_HI)
    )


def build_local_gn_cov(eu_ens, mu0, sig0):
    """Compute local 5x5 Laplace/Gauss-Newton posterior covariance on the emulator."""
    eps = np.array([5e-3, 5e-4, 3e-3, 5e-3])
    J = np.zeros((N_QUOTES, 4), dtype=float)
    for j in range(4):
        dp = np.zeros(4)
        dp[j] = eps[j]
        p_hi, _ = p0.eval_eu_quotes_ens(eu_ens, np.clip(mu0 + dp, p0.BOX_LO, p0.BOX_HI))
        p_lo, _ = p0.eval_eu_quotes_ens(eu_ens, np.clip(mu0 - dp, p0.BOX_LO, p0.BOX_HI))
        step = np.clip(mu0[j] + eps[j], p0.BOX_LO[j], p0.BOX_HI[j]) - np.clip(mu0[j] - eps[j], p0.BOX_LO[j], p0.BOX_HI[j])
        J[:, j] = (p_hi - p_lo) / step
    H4 = (J.T @ J) / (sig0 ** 2) + np.diag(1.0 / ((0.25 * (p0.BOX_HI - p0.BOX_LO)) ** 2))
    cov4 = np.linalg.inv(H4)
    cov5 = np.zeros((5, 5), dtype=float)
    cov5[:4, :4] = cov4
    cov5[4, 4] = 1.0 / (2.0 * N_QUOTES)  # Fisher info for log(sigma) is 2*n
    return cov5


def run_chain_worker(args):
    method, seed, n_steps, burn_in, w_init, chol_init, y_obs, eu_ens, q_rms, tau_gate = args
    rng = np.random.default_rng(seed)
    w_cur = w_init.copy()

    fom_cur = p0.eval_fom_63(w_cur[:4])
    lp_fom_cur = logpost_from_pred(fom_cur, y_obs, w_cur[4])
    pred_cur, wconf_cur, _ = eval_eu_rms(eu_ens, w_cur[:4], q_rms)
    lp_em_cur = logpost_from_pred(pred_cur, y_obs, w_cur[4])

    chol = chol_init.copy()
    log_scale = 0.0
    adapt_samples = [w_cur.copy()]

    chain = np.zeros((n_steps, 5), dtype=float)
    wconf_trace = np.zeros(n_steps, dtype=float)
    bypass_trace = np.zeros(n_steps, dtype=bool)
    fom_calls = 1
    in_bounds = 0
    gate_bypass = 0
    s1_pass = 0
    s2_acc = 0
    total_acc = 0

    for t in range(n_steps):
        w_prop = w_cur + np.exp(log_scale) * (chol @ rng.standard_normal(5))
        acc_this = False
        if in_prior_box(w_prop):
            in_bounds += 1
            if method == "direct_fom":
                gate_bypass += 1
                bypass_trace[t] = True
                fom_prop = p0.eval_fom_63(w_prop[:4])
                fom_calls += 1
                lp_fom_prop = logpost_from_pred(fom_prop, y_obs, w_prop[4])
                if np.log(rng.random()) < (lp_fom_prop - lp_fom_cur):
                    w_cur = w_prop
                    lp_fom_cur = lp_fom_prop
                    total_acc += 1
                    acc_this = True
            else:
                pred_prop, wconf_prop, _ = eval_eu_rms(eu_ens, w_prop[:4], q_rms)
                lp_em_prop = logpost_from_pred(pred_prop, y_obs, w_prop[4])

                if method == "cg_da" and max(wconf_cur, wconf_prop) > tau_gate:
                    gate_bypass += 1
                    bypass_trace[t] = True
                    fom_prop = p0.eval_fom_63(w_prop[:4])
                    fom_calls += 1
                    lp_fom_prop = logpost_from_pred(fom_prop, y_obs, w_prop[4])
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
                        lp_fom_prop = logpost_from_pred(fom_prop, y_obs, w_prop[4])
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
        wconf_trace[t] = wconf_cur

        # Sherlock et al. (2017) Adaptive DA update strictly during burn-in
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
        "wconf_trace": wconf_trace[burn_in:],
        "bypass_trace": bypass_trace[burn_in:],
        "fom_calls": int(fom_calls),
        "in_bounds": int(in_bounds),
        "gate_bypass": int(gate_bypass),
        "s1_pass": int(s1_pass),
        "s2_acc": int(s2_acc),
        "total_acc": int(total_acc),
    }


def summarize_runs(outs, wall_s, n_steps_total):
    ch = np.stack([o["chain"] for o in outs], axis=0)
    rh, be, te = p0.vehtari_diagnostics(ch)
    tot_fom = sum(o["fom_calls"] for o in outs)
    tot_inb = sum(o["in_bounds"] for o in outs)
    tot_byp = sum(o["gate_bypass"] for o in outs)
    tot_s1 = sum(o["s1_pass"] for o in outs)
    tot_s2 = sum(o["s2_acc"] for o in outs)
    tot_acc = sum(o["total_acc"] for o in outs)
    mean_ess = float(np.mean(be[:4]))
    min_ess = float(np.min(be[:4]))
    pooled = ch.reshape(-1, 5)
    return {
        "wall_s": float(wall_s),
        "fom_calls": int(tot_fom),
        "fom_pct": 100.0 * tot_fom / n_steps_total,
        "in_bounds_pct": 100.0 * tot_inb / n_steps_total,
        "gate_bypass_pct": 100.0 * tot_byp / max(tot_inb, 1),
        "s1_pass_pct": 100.0 * tot_s1 / max(tot_inb - tot_byp, 1),
        "s2_acc_pct": 100.0 * tot_s2 / max(tot_s1, 1),
        "overall_acc_pct": 100.0 * tot_acc / n_steps_total,
        "rhat_5d": [float(x) for x in rh],
        "max_rhat_4d": float(max(rh[:4])),
        "max_rhat_5d": float(max(rh)),
        "bulk_ess_5d": [float(x) for x in be],
        "tail_ess_5d": [float(x) for x in te],
        "mean_bulk_ess_4d": mean_ess,
        "min_bulk_ess_4d": min_ess,
        "ess_per_100_fom": 100.0 * mean_ess / max(tot_fom, 1),
        "ess_per_sec": mean_ess / max(wall_s, 1e-6),
        "post_mean_4d": [float(x) for x in pooled[:, :4].mean(axis=0)],
        "post_sd_4d": [float(x) for x in pooled[:, :4].std(axis=0, ddof=1)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main_a", "main_b", "sweep"], required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    npz_path = ROOT_DIR.parent / "artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz"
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

    fom_fv = p0.eval_fom_63(MU_FV)
    pred_fv, wconf_fv, srms_fv = eval_eu_rms(eu_ens, MU_FV, q_rms_95)
    err_rms_fv = float(np.sqrt(np.mean((pred_fv - fom_fv) ** 2)))
    y_obs = fom_fv + np.random.default_rng(20261211).normal(0.0, SIG_OBS, size=N_QUOTES)

    # Well-tuned local Gauss-Newton proposal covariance
    gn_cov = build_local_gn_cov(eu_ens, MU_FV, SIG_OBS)
    chol_prop = np.linalg.cholesky((2.38 ** 2 / 5.0) * gn_cov)

    n_chains = 4
    n_steps = 150
    burn_in = 30
    rng_init = np.random.default_rng(777)
    inits = []
    for _ in range(n_chains):
        w0 = np.append(MU_FV, np.log(SIG_OBS)) + 0.35 * np.linalg.cholesky(gn_cov) @ rng_init.standard_normal(5)
        w0[:4] = np.clip(w0[:4], p0.BOX_LO + 1e-4, p0.BOX_HI - 1e-4)
        w0[4] = float(np.clip(w0[4], p0.LOG_SIG_LO + 0.1, p0.LOG_SIG_HI - 0.1))
        inits.append(w0)

    out_json = RESULTS_DIR / "v28_jcgs_p0_mcmc.json"
    chains_npz = RESULTS_DIR / "v28_jcgs_p0_chains.npz"
    if args.stage == "main_a" or not out_json.exists():
        results = {
            "setup": {
                "mu_fv": MU_FV.tolist(),
                "feller_ratio": float(2.0 * MU_FV[0] * MU_FV[1] / (MU_FV[2] ** 2)),
                "n_tr": n_tr,
                "n_cal": 80,
                "m_ens": 5,
                "sigma_obs": SIG_OBS,
                "n_quotes": N_QUOTES,
                "phys_scale": PHYS_SCALE,
                "q_rms_95": q_rms_95,
                "err_rms_fv": err_rms_fv,
                "s_rms_fv": srms_fv,
                "w_conf2_fv": wconf_fv,
                "proposal_type": "local_gauss_newton_laplace",
                "n_chains": n_chains,
                "n_steps_per_chain": n_steps,
                "burn_in": burn_in,
            },
            "main_4way": {},
            "tau_sweep": {},
        }
        saved_chains = {}
    else:
        results = json.load(open(out_json))
        saved_chains = dict(np.load(chains_npz)) if chains_npz.exists() else {}

    if args.stage == "main_a":
        run_list = [
            ("plain_da", "plain_da", np.inf, 4),
            ("ada_da", "ada_da", np.inf, 4),
        ]
    elif args.stage == "main_b":
        run_list = [
            ("cg_da_4.4", "cg_da", 4.4 * PHYS_SCALE, 4),
            ("direct_fom", "direct_fom", 0.0, 4),
        ]
    else:
        run_list = [
            ("c_4.1", "cg_da", 4.1 * PHYS_SCALE, 2),
            ("c_4.25", "cg_da", 4.25 * PHYS_SCALE, 2),
            ("c_4.6", "cg_da", 4.6 * PHYS_SCALE, 2),
        ]

    for label, meth, tau, nc in run_list:
        t_m = time.perf_counter()
        tasks = [
            (meth, 9100 + 17 * c, n_steps, burn_in, inits[c], chol_prop, y_obs, eu_ens, q_rms_95, tau)
            for c in range(nc)
        ]
        with ProcessPoolExecutor(max_workers=2) as ex:
            outs = list(ex.map(run_chain_worker, tasks))
        wall_m = time.perf_counter() - t_m
        s = summarize_runs(outs, wall_m, nc * n_steps)
        s["c_gate"] = None if np.isinf(tau) else float(tau / PHYS_SCALE)
        s["tau_gate"] = None if np.isinf(tau) else float(tau)
        bucket = "tau_sweep" if args.stage == "sweep" else "main_4way"
        results[bucket][label] = s
        if args.stage != "sweep":
            saved_chains[label] = np.stack([o["chain"] for o in outs], axis=0)
            if label == "cg_da_4.4":
                saved_chains["cg_da_wconf"] = np.stack([o["wconf_trace"] for o in outs], axis=0)
                saved_chains["cg_da_bypass"] = np.stack([o["bypass_trace"] for o in outs], axis=0)
        print(
            f"[{args.stage}:{label:10s}] wall={wall_m:5.1f}s | FOM={s['fom_calls']:3d}/{nc*n_steps} ({s['fom_pct']:5.1f}%) | "
            f"byp={s['gate_bypass_pct']:5.1f}% | S2={s['s2_acc_pct']:5.1f}% | acc={s['overall_acc_pct']:5.1f}% | "
            f"ESS={s['mean_bulk_ess_4d']:5.1f} | ESS/100FOM={s['ess_per_100_fom']:5.2f} | Rhat={s['max_rhat_4d']:.3f}",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        if saved_chains:
            np.savez_compressed(chains_npz, **saved_chains)

    if args.stage == "sweep":
        results["tau_sweep"]["c_0.0"] = results["main_4way"]["direct_fom"]
        results["tau_sweep"]["c_4.4"] = results["main_4way"]["cg_da_4.4"]
        results["tau_sweep"]["c_inf"] = results["main_4way"]["plain_da"]
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    print(f"Stage {args.stage} finished in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
