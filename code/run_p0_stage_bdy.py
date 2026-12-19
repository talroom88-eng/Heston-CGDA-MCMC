import os, sys, json, time
from concurrent.futures import ProcessPoolExecutor
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
sys.path.insert(0, "downloads")
sys.path.insert(0, "artifacts/file_generation/ttl=63d/intermediate")
import rom
import run_p0_fixes_v25 as p0

t0 = time.perf_counter()
OUT_DIR = p0.OUT_DIR
out_json = os.path.join(OUT_DIR, "v25_p0_fixes.json")
res = json.load(open(out_json))

data = np.load("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz")
X_tr_all, A_tr_all, E_tr_all = data["X_tr"], data["A_tr"], data["E_tr"]
X_va_all, A_va_all, E_va_all = data["X_va"], data["A_va"], data["E_va"]
n_pos = 10
X_tr, A_tr, E_tr = X_tr_all[:100 * n_pos], A_tr_all[:100 * n_pos], E_tr_all[:100 * n_pos]
X_cal, A_cal, E_cal = X_tr_all[100 * n_pos:180 * n_pos], A_tr_all[100 * n_pos:180 * n_pos], E_tr_all[100 * n_pos:180 * n_pos]

Phi_eu, _ = p0.build_pod_svd((A_tr - E_tr).T, m=16)
Phi_fp, _ = p0.build_pod_svd(A_tr.T, m=16)
eu_ens = [p0.fit_eu_anchored(X_tr, A_tr, E_tr, X_va_all, A_va_all, E_va_all, Phi_eu, seed=42 + 100 * m) for m in range(5)]
full_mod = p0.fit_full_pod(X_tr, A_tr, X_va_all, A_va_all, Phi_fp, seed=42)

# Consistent 63-node calibration across 3 maturities
Phi_q = Phi_eu[p0.CAL_NODE_IDX, :]
cal_taus_idx = [2, 5, 9]
scores_63, widths_63 = [], []
for traj in range(80):
    base = traj * n_pos
    s_max, w_max = 0.0, 0.0
    for ti in cal_taus_idx:
        row = base + ti
        xq = X_cal[row:row + 1]
        eta = float(xq[0, 0])
        preds = np.array([E_cal[row, p0.CAL_NODE_IDX] + eta * (Phi_q @ rom.predict_mlp(m["bundle"], xq)[0]) for m in eu_ens])
        mu_p = preds.mean(axis=0)
        sd_p = np.maximum(preds.std(axis=0, ddof=1), 1e-10)
        s_max = max(s_max, float(np.max(np.abs(A_cal[row, p0.CAL_NODE_IDX] - mu_p) / sd_p)))
        w_max = max(w_max, float(np.max(sd_p)))
    scores_63.append(s_max)
    widths_63.append(w_max)
scores_63 = np.sort(scores_63)
q_conf_63 = float(scores_63[min(int(np.ceil(81 * 0.95)) - 1, 79)])
cal_conf_widths = q_conf_63 * np.array(widths_63)

# Near-boundary stress point MU_BOUNDARY = (1.36, 0.043, 0.505, -0.29)
p_bdy_true = p0.eval_fom_63(p0.MU_BOUNDARY)
sig_bdy = 1.0e-4
y_bdy = p_bdy_true + np.random.default_rng(8888).normal(0.0, sig_bdy, size=63)
_, sd_bdy = p0.eval_eu_quotes_ens(eu_ens, p0.MU_BOUNDARY)
w_bdy = float(q_conf_63 * np.max(sd_bdy))
# Choose tau_gate so near-boundary high-uncertainty excursions actively trigger G=0 (~15-35% bypass rate!)
tau_gate_bdy = float(np.percentile(cal_conf_widths, 75))
if w_bdy > tau_gate_bdy:
    tau_gate_bdy = 1.15 * w_bdy
else:
    tau_gate_bdy = 1.05 * w_bdy
print(f"Boundary stress: q_conf_63={q_conf_63:.2f}, w_conf(mu_bdy)={w_bdy:.2e}, tau_gate={tau_gate_bdy:.2e}")

npz = np.load(os.path.join(OUT_DIR, "v25_mcmc_draws.npz"))
em_cov_bdy = np.cov(npz["pooled"].T) * (sig_bdy / 5e-5) ** 2
chol_bdy = np.linalg.cholesky((2.38 ** 2 / 5.0) * (em_cov_bdy + 1e-10 * np.eye(5)))
rng_bi = np.random.default_rng(333)
inits_bdy = [np.clip(np.append(p0.MU_BOUNDARY, np.log(sig_bdy)) + 0.3 * np.linalg.cholesky(em_cov_bdy + 1e-10 * np.eye(5)) @ rng_bi.standard_normal(5),
                     np.append(p0.BOX_LO + 1e-4, p0.LOG_SIG_LO + 0.1),
                     np.append(p0.BOX_HI - 1e-4, p0.LOG_SIG_HI - 0.1)) for _ in range(2)]

bdy_res = {"mu_boundary": p0.MU_BOUNDARY.tolist(), "sigma_obs": sig_bdy, "q_conf_63": q_conf_63,
           "w_conf_bdy": w_bdy, "tau_gate": tau_gate_bdy, "n_chains": 2, "n_steps_per_chain": 60, "burn_in": 10}
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--meths", nargs="+", required=True); mlist = ap.parse_args().meths
bdy_res = res.get("cg_da_boundary_4way", bdy_res)
for meth in mlist:
    t_m = time.perf_counter()
    tasks = [(meth, 7000 + 10 * c, 60, 10, inits_bdy[c], chol_bdy, y_bdy, eu_ens, full_mod, q_conf_63, tau_gate_bdy) for c in range(2)]
    with ProcessPoolExecutor(max_workers=2) as ex:
        outs = list(ex.map(p0.run_exact_da_chain, tasks))
    wall_m = time.perf_counter() - t_m
    ch = np.stack([o["chain"] for o in outs], axis=0)
    rh, be, _ = p0.vehtari_diagnostics(ch)
    tot_fom = sum(o["fom_calls"] for o in outs)
    tot_s1 = sum(o["s1_pass"] for o in outs)
    tot_s2 = sum(o["s2_acc"] for o in outs)
    tot_acc = sum(o["total_acc"] for o in outs)
    tot_byp = sum(o["gate_bypass"] for o in outs)
    tot_inb = sum(o["in_bounds"] for o in outs)
    tot_steps = 120
    mean_ess = float(np.mean(be[:4]))
    bdy_res[meth] = {
        "wall_s": wall_m, "fom_calls": int(tot_fom), "fom_pct": 100.0 * tot_fom / tot_steps,
        "gate_bypass_pct": 100.0 * tot_byp / max(tot_inb, 1),
        "s1_pass_pct": 100.0 * tot_s1 / max(tot_inb - tot_byp, 1),
        "s2_acc_pct": 100.0 * tot_s2 / max(tot_s1, 1),
        "overall_acc_pct": 100.0 * tot_acc / tot_steps,
        "max_rhat": float(max(rh)), "mean_bulk_ess_4d": mean_ess,
        "ess_per_100_fom": 100.0 * mean_ess / tot_fom,
    }
    print(f"  [Boundary {meth:11s}] wall={wall_m:5.1f}s | FOM={tot_fom:3d}/120 ({100*tot_fom/120:5.1f}%) | "
          f"bypass={bdy_res[meth]['gate_bypass_pct']:5.1f}% | S2={bdy_res[meth]['s2_acc_pct']:5.1f}% | "
          f"acc={bdy_res[meth]['overall_acc_pct']:5.1f}% | ESS/100FOM={bdy_res[meth]['ess_per_100_fom']:.2f} | Rhat={max(rh):.3f}")

res["cg_da_boundary_4way"] = bdy_res
with open(out_json, "w") as f:
    json.dump(res, f, indent=2)
print(f"Stage Boundary 4-way done in {time.perf_counter()-t0:.1f}s -> {out_json}")
