"""
v23: Exact Conformal-Gated Delayed-Acceptance MCMC (CG-DA-MCMC)
Head-to-head comparison of three exact-target (pi_FOM) MCMC samplers on canonical case mu*:
  1. Direct Exact FOM Metropolis-Hastings (baseline)
  2. Full-Price POD-NN Delayed-Acceptance MH (standard DA-MH with poor Stage-1)
  3. European-Core Conformal-Gated DA-MH (proposed: symmetric conformal gate + European-core Stage-1)
"""
import os, sys, json, time
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm, rankdata

sys.path.insert(0, "downloads")
sys.path.insert(0, "artifacts/file_generation/ttl=63d/intermediate")
import core, reference, rom

OUT_DIR = "artifacts/file_generation/ttl=63d/intermediate/exp_20261206_v20"
os.makedirs(OUT_DIR, exist_ok=True)

V_ROI = np.linspace(0.01, 0.25, 25)
X_ROI = np.linspace(-0.35, 0.35, 71)
VV, XX = np.meshgrid(V_ROI, X_ROI, indexing="ij")
PTS = np.column_stack([VV.ravel(), XX.ravel()])
W_VEC = rom.trapezoid_weights_nonuniform(V_ROI, X_ROI)
W_SQRT = np.sqrt(W_VEC)
G_ROI_2D = np.tile(np.maximum(1.0 - np.exp(X_ROI), 0.0), (len(V_ROI), 1))

BOX_4D = np.array([[0.9, 1.4], [0.025, 0.045], [0.38, 0.52], [-0.85, -0.25]])
BOX_LO, BOX_HI = BOX_4D[:, 0], BOX_4D[:, 1]
LOG_SIG_LO, LOG_SIG_HI = -13.0, -5.0
BOUNDS_5D = (np.array([0.0, 0.9, 0.025, 0.38, -0.85]),
             np.array([1.0, 1.4, 0.045, 0.52, -0.25]))
MU_CANON = np.array([1.15, 0.035, 0.45, -0.55])
T_MAX = 0.25

CAL_TAUS = np.array([0.0625, 0.1375, 0.25])
CAL_VS = np.array([0.03, 0.06, 0.12])
CAL_XS = np.array([-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10])
CAL_V_IDX = [int(np.argmin(np.abs(V_ROI - v))) for v in CAL_VS]
CAL_X_IDX = [int(np.argmin(np.abs(X_ROI - x))) for x in CAL_XS]
CAL_NODE_IDX = [iv * len(X_ROI) + ix for iv in CAL_V_IDX for ix in CAL_X_IDX]


def build_pod_svd(S, m=16):
    Sw = S * W_SQRT[:, None]
    U, s, _ = np.linalg.svd(Sw, full_matrices=False)
    return U[:, :m] / W_SQRT[:, None], s


def fit_eu_anchored(X_tr, A_tr, E_tr, X_va, A_va, E_va, Phi, reg=1e-9, seed=42, lbfgs_iter=180):
    a_tr = (A_tr - E_tr) @ (W_VEC[:, None] * Phi)
    a_va = (A_va - E_va) @ (W_VEC[:, None] * Phi)
    psi_tr, psi_va = X_tr[:, 0], X_va[:, 0]
    bundle = rom.train_mlp(
        X_tr, a_tr / psi_tr[:, None], X_va, a_va / psi_va[:, None],
        col_weights=np.ones(Phi.shape[1]), seed=seed, hidden=(64, 64),
        adam_epochs=450, lr=3e-3, lbfgs_max_iter=lbfgs_iter,
        reg=reg, input_bounds=BOUNDS_5D,
        sample_weights=psi_tr ** 2, val_sample_weights=psi_va ** 2,
    )
    return {"bundle": bundle, "Phi": Phi}


def fit_full_pod(X_tr, A_tr, X_va, A_va, Phi, reg=1e-9, seed=42, lbfgs_iter=180):
    a_tr = A_tr @ (W_VEC[:, None] * Phi)
    a_va = A_va @ (W_VEC[:, None] * Phi)
    bundle = rom.train_mlp(
        X_tr, a_tr, X_va, a_va,
        col_weights=np.ones(Phi.shape[1]), seed=seed, hidden=(64, 64),
        adam_epochs=450, lr=3e-3, lbfgs_max_iter=lbfgs_iter,
        reg=reg, input_bounds=BOUNDS_5D,
    )
    return {"bundle": bundle, "Phi": Phi}


def eval_fom_63(mu):
    g = reference.Grid(nv=32, nx=128)
    op, saved, _ = reference.solve(tuple(mu), g, T=0.25, dt=0.0025, outputs=list(CAL_TAUS), tol=1e-9)
    g_nat = np.tile(reference.payoff(op.x), (len(op.v), 1))
    out = []
    for tau in CAL_TAUS:
        diff_i = RegularGridInterpolator((op.v, op.x), saved[float(tau)] - g_nat, method="linear")(PTS).reshape(VV.shape)
        field = (G_ROI_2D + diff_i).ravel()
        out.append(field[CAL_NODE_IDX])
    return np.concatenate(out)


def eval_eu_quotes_ens(ens_mods, mu):
    Phi_q = ens_mods[0]["Phi"][CAL_NODE_IDX, :]
    M_ens = len(ens_mods)
    preds_all = np.zeros((M_ens, 63))
    for ti, tau in enumerate(CAL_TAUS):
        eta = float(tau) / T_MAX
        xq = np.array([[eta, mu[0], mu[1], mu[2], mu[3]]])
        eu_q = core.surface(CAL_VS, CAL_XS, float(tau), tuple(mu), r=0.04, q=0.0, cutoff=240.0, order=24)
        eu_flat = eu_q.ravel()
        for m, mod in enumerate(ens_mods):
            a_hat = eta * rom.predict_mlp(mod["bundle"], xq)[0]
            preds_all[m, ti * 21:(ti + 1) * 21] = eu_flat + Phi_q @ a_hat
    mean_p = preds_all.mean(axis=0)
    sd_p = preds_all.std(axis=0, ddof=1)
    return mean_p, sd_p


def eval_full_quotes(mod, mu):
    Phi_q = mod["Phi"][CAL_NODE_IDX, :]
    out = []
    for tau in CAL_TAUS:
        eta = float(tau) / T_MAX
        xq = np.array([[eta, mu[0], mu[1], mu[2], mu[3]]])
        a_hat = rom.predict_mlp(mod["bundle"], xq)[0]
        out.append(Phi_q @ a_hat)
    return np.concatenate(out)


def in_prior(theta):
    mu = theta[:4]
    ls = theta[4]
    return np.all(mu >= BOX_LO) and np.all(mu <= BOX_HI) and (LOG_SIG_LO <= ls <= LOG_SIG_HI)


def log_lik_gauss(pred, y_obs, log_sig):
    sig = np.exp(log_sig)
    r = y_obs - pred
    n = len(y_obs)
    return -0.5 * n * np.log(2.0 * np.pi) - n * log_sig - 0.5 * np.dot(r, r) / (sig * sig)


def _ess_1d(chains_2d):
    M, N = chains_2d.shape
    c_means = chains_2d.mean(axis=1)
    c_vars = chains_2d.var(axis=1, ddof=1)
    W = c_vars.mean()
    B = N * c_means.var(ddof=1)
    var_plus = ((N - 1.0) / N) * W + (1.0 / N) * B
    if var_plus <= 0:
        return float(M * N)
    max_lag = min(N - 1, 200)
    rho_hat = np.zeros(max_lag)
    for m in range(M):
        x = chains_2d[m] - c_means[m]
        f = np.fft.rfft(x, n=2 * N)
        acf = np.fft.irfft(f * np.conjugate(f))[:max_lag] / N
        rho_hat += acf
    rho_hat = 1.0 - (W - rho_hat / M) / var_plus
    tau_sum = 0.0
    for k in range(1, max_lag - 1, 2):
        pair = rho_hat[k] + rho_hat[k + 1]
        if pair < 0:
            break
        tau_sum += pair
    tau = max(1.0, -1.0 + 2.0 * tau_sum)
    return float(M * N / tau)


def vehtari_rhat_ess(chains_3d):
    # chains_3d: (M, N, D)
    M, N, D = chains_3d.shape
    half = N // 2
    split = np.concatenate([chains_3d[:, :half, :], chains_3d[:, half:2 * half, :]], axis=0)
    rhats, bulk_ess = [], []
    for d in range(D):
        arr = split[:, :, d]
        ranks = rankdata(arr.ravel())
        z = norm.ppf((ranks - 0.375) / (ranks.size + 0.25)).reshape(arr.shape)
        m_z = z.mean(axis=1)
        v_z = z.var(axis=1, ddof=1)
        W = v_z.mean()
        B = half * m_z.var(ddof=1)
        var_p = ((half - 1.0) / half) * W + (1.0 / half) * B
        rhats.append(float(np.sqrt(var_p / max(W, 1e-16))))
        bulk_ess.append(_ess_1d(z))
    return rhats, bulk_ess


def run_single_chain(args):
    method, chain_id, seed, n_steps, burn_in, theta0, chol_prop, y_obs, eu_ens, full_mod, q_conf, tau_gate = args
    rng = np.random.default_rng(seed)
    theta = theta0.copy()

    t0 = time.perf_counter()
    # Initial exact FOM eval
    p_fom = eval_fom_63(theta[:4])
    ll_fom = log_lik_gauss(p_fom, y_obs, theta[4])
    fom_calls = 1

    if method == "cg_da_eu":
        p_em, sd_em = eval_eu_quotes_ens(eu_ens, theta[:4])
        ll_em = log_lik_gauss(p_em, y_obs, theta[4])
        w_curr = float(q_conf * np.max(sd_em))
    elif method == "da_full":
        p_em = eval_full_quotes(full_mod, theta[:4])
        ll_em = log_lik_gauss(p_em, y_obs, theta[4])
        w_curr = 0.0
    else:
        ll_em = 0.0
        w_curr = 0.0

    chain = np.zeros((n_steps, 5))
    s1_pass = 0
    s2_acc = 0
    total_acc = 0
    gate_bypass = 0
    in_bounds_props = 0

    for step in range(n_steps):
        prop = theta + chol_prop @ rng.standard_normal(5)
        if not in_prior(prop):
            chain[step] = theta
            continue
        in_bounds_props += 1

        if method == "direct_fom":
            p_fom_p = eval_fom_63(prop[:4])
            fom_calls += 1
            ll_fom_p = log_lik_gauss(p_fom_p, y_obs, prop[4])
            if np.log(rng.random()) < (ll_fom_p - ll_fom):
                theta = prop
                ll_fom = ll_fom_p
                total_acc += 1

        elif method == "da_full":
            p_em_p = eval_full_quotes(full_mod, prop[:4])
            ll_em_p = log_lik_gauss(p_em_p, y_obs, prop[4])
            log_a1 = min(0.0, ll_em_p - ll_em)
            if np.log(rng.random()) < log_a1:
                s1_pass += 1
                p_fom_p = eval_fom_63(prop[:4])
                fom_calls += 1
                ll_fom_p = log_lik_gauss(p_fom_p, y_obs, prop[4])
                log_a2 = min(0.0, (ll_fom_p - ll_fom) - (ll_em_p - ll_em))
                if np.log(rng.random()) < log_a2:
                    theta = prop
                    ll_fom = ll_fom_p
                    ll_em = ll_em_p
                    s2_acc += 1
                    total_acc += 1

        elif method == "cg_da_eu":
            p_em_p, sd_em_p = eval_eu_quotes_ens(eu_ens, prop[:4])
            ll_em_p = log_lik_gauss(p_em_p, y_obs, prop[4])
            w_prop = float(q_conf * np.max(sd_em_p))

            # Symmetric conformal gate G(theta, theta') = 1{max(w_curr, w_prop) <= tau_gate}
            if max(w_curr, w_prop) <= tau_gate:
                log_a1 = min(0.0, ll_em_p - ll_em)
                if np.log(rng.random()) < log_a1:
                    s1_pass += 1
                    p_fom_p = eval_fom_63(prop[:4])
                    fom_calls += 1
                    ll_fom_p = log_lik_gauss(p_fom_p, y_obs, prop[4])
                    log_a2 = min(0.0, (ll_fom_p - ll_fom) - (ll_em_p - ll_em))
                    if np.log(rng.random()) < log_a2:
                        theta = prop
                        ll_fom = ll_fom_p
                        ll_em = ll_em_p
                        w_curr = w_prop
                        s2_acc += 1
                        total_acc += 1
            else:
                # High-uncertainty conformal region: bypass Stage-1 filter for exact FOM MH
                gate_bypass += 1
                p_fom_p = eval_fom_63(prop[:4])
                fom_calls += 1
                ll_fom_p = log_lik_gauss(p_fom_p, y_obs, prop[4])
                if np.log(rng.random()) < (ll_fom_p - ll_fom):
                    theta = prop
                    ll_fom = ll_fom_p
                    ll_em = ll_em_p
                    w_curr = w_prop
                    total_acc += 1

        chain[step] = theta

    wall_s = time.perf_counter() - t0
    return {
        "chain": chain[burn_in:],
        "fom_calls": fom_calls,
        "s1_pass": s1_pass,
        "s2_acc": s2_acc,
        "total_acc": total_acc,
        "gate_bypass": gate_bypass,
        "in_bounds": in_bounds_props,
        "wall_s": wall_s,
    }


def fit_em_cov_quick(eu_ens, y_obs, theta_init, n_iter=2500):
    rng = np.random.default_rng(2026)
    theta = theta_init.copy()
    p_em, _ = eval_eu_quotes_ens([eu_ens[0]], theta[:4])
    ll = log_lik_gauss(p_em, y_obs, theta[4])
    cov = np.diag([0.008, 0.0004, 0.005, 0.006, 0.07]) ** 2
    s_d = (2.38 ** 2) / 5.0
    chain = np.zeros((n_iter, 5))
    for i in range(n_iter):
        if i >= 400 and i % 100 == 0:
            cov = s_d * (np.cov(chain[:i].T) + 1e-10 * np.eye(5))
        prop = theta + np.linalg.cholesky(cov) @ rng.standard_normal(5)
        if in_prior(prop):
            p_p, _ = eval_eu_quotes_ens([eu_ens[0]], prop[:4])
            ll_p = log_lik_gauss(p_p, y_obs, prop[4])
            if np.log(rng.random()) < (ll_p - ll):
                theta, ll = prop, ll_p
        chain[i] = theta
    post = chain[800:]
    return post.mean(axis=0), np.cov(post.T)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cg", "da_full", "direct"], required=True)
    args = parser.parse_args()

    t_all = time.perf_counter()
    out_path = os.path.join(OUT_DIR, "v23_cg_da_mcmc.json")
    precond_path = os.path.join(OUT_DIR, "v23_precond.npz")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}

    data = np.load("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz")
    X_tr_all, A_tr_all, E_tr_all = data["X_tr"], data["A_tr"], data["E_tr"]
    X_va_all, A_va_all, E_va_all = data["X_va"], data["A_va"], data["E_va"]
    n_pos = 10
    X_tr, A_tr, E_tr = X_tr_all[:100 * n_pos], A_tr_all[:100 * n_pos], E_tr_all[:100 * n_pos]
    X_cal, A_cal, E_cal = X_tr_all[100 * n_pos:180 * n_pos], A_tr_all[100 * n_pos:180 * n_pos], E_tr_all[100 * n_pos:180 * n_pos]

    Phi_eu, _ = build_pod_svd((A_tr - E_tr).T, m=16)
    Phi_fp, _ = build_pod_svd(A_tr.T, m=16)

    pkeys = ["kappa", "theta", "sigma", "rho", "log_sig_eps"]
    sig_true = 5e-5

    eu_ens, full_mod = None, None
    if args.mode == "cg":
        print("Training M=5 European-core conformal ensemble...")
        eu_ens = [fit_eu_anchored(X_tr, A_tr, E_tr, X_va_all, A_va_all, E_va_all, Phi_eu, seed=42 + 100 * m)
                  for m in range(5)]
        p_true = eval_fom_63(MU_CANON)
        rng_obs = np.random.default_rng(20261206)
        y_obs = p_true + rng_obs.normal(0.0, sig_true, size=len(p_true))

        # Split-conformal quantile q_conf on 80 calibration trajectories
        cal_mask = np.isclose(X_cal[:, 0], 1.0)
        Xc_25, Ac_25, Ec_25 = X_cal[cal_mask], A_cal[cal_mask], E_cal[cal_mask]
        Phi_q = Phi_eu[CAL_NODE_IDX, :]
        scores, cal_widths = [], []
        for i in range(len(Xc_25)):
            xq = Xc_25[i:i + 1]
            preds = np.array([Ec_25[i, CAL_NODE_IDX] + Phi_q @ rom.predict_mlp(m["bundle"], xq)[0] for m in eu_ens])
            mu_p = preds.mean(axis=0)
            sd_p = np.maximum(preds.std(axis=0, ddof=1), 1e-10)
            scores.append(np.max(np.abs(Ac_25[i, CAL_NODE_IDX] - mu_p) / sd_p))
            cal_widths.append(np.max(sd_p))
        scores = np.sort(scores)
        n_cal = len(scores)
        q_conf = float(scores[min(int(np.ceil((n_cal + 1) * 0.95)) - 1, n_cal - 1)])
        p_eu_star, sd_eu_star = eval_eu_quotes_ens(eu_ens, MU_CANON)
        w_star = float(q_conf * np.max(sd_eu_star))
        tau_gate = float(np.percentile(q_conf * np.array(cal_widths), 85))

        print("Estimating correlated emulator posterior covariance (2,500 steps)...")
        em_mean, em_cov = fit_em_cov_quick(eu_ens, y_obs, np.append(MU_CANON, np.log(sig_true)), n_iter=2500)
        chol_prop = np.linalg.cholesky((2.38 ** 2 / 5.0) * (em_cov + 1e-10 * np.eye(5)))
        rng_init = np.random.default_rng(777)
        inits_4 = np.array([
            np.clip(em_mean + 0.6 * np.linalg.cholesky(em_cov + 1e-10 * np.eye(5)) @ rng_init.standard_normal(5),
                    np.append(BOX_LO + 1e-4, LOG_SIG_LO + 0.1),
                    np.append(BOX_HI - 1e-4, LOG_SIG_HI - 0.1))
            for _ in range(4)
        ])
        np.savez(precond_path, y_obs=y_obs, chol_prop=chol_prop, inits_4=inits_4,
                 q_conf=q_conf, w_star=w_star, tau_gate=tau_gate)
        results["setup"] = {
                "n_chains_da": 4, "n_steps_da": 120, "burn_in_da": 20,
                "n_chains_direct": 4, "n_steps_direct": 120, "burn_in_direct": 20,
                "q_conf_95": q_conf, "w_conf_mu_star": w_star, "tau_gate": tau_gate, "sigma_true": sig_true,
        }
        method, n_chains, n_steps, burn_in = "cg_da_eu", 4, 120, 20
        print(f"q_conf={q_conf:.2f}, w_conf(mu*)={w_star:.2e}, tau_gate(P85)={tau_gate:.2e}")
    else:
        pc = np.load(precond_path)
        y_obs, chol_prop, inits_4 = pc["y_obs"], pc["chol_prop"], pc["inits_4"]
        q_conf, tau_gate = float(pc["q_conf"]), float(pc["tau_gate"])
        if args.mode == "da_full":
            print("Training Full-price POD-NN...")
            full_mod = fit_full_pod(X_tr, A_tr, X_va_all, A_va_all, Phi_fp, seed=42)
            method, n_chains, n_steps, burn_in = "da_full", 4, 120, 20
        else:
            method, n_chains, n_steps, burn_in = "direct_fom", 4, 120, 20

    print(f"Running {method} ({n_chains} chains x {n_steps} steps)...")
    t_m = time.perf_counter()
    tasks = [
        (method, c, 9000 + 100 * c + (1 if method == "da_full" else 2 if method == "direct_fom" else 0),
         n_steps, burn_in, inits_4[c], chol_prop, y_obs, eu_ens, full_mod, q_conf, tau_gate)
        for c in range(n_chains)
    ]
    with ProcessPoolExecutor(max_workers=2) as ex:
        outs = list(ex.map(run_single_chain, tasks))
    wall_m = time.perf_counter() - t_m

    chains_3d = np.stack([o["chain"] for o in outs], axis=0)
    rhats, b_ess = vehtari_rhat_ess(chains_3d)
    tot_fom = sum(o["fom_calls"] for o in outs)
    tot_s1 = sum(o["s1_pass"] for o in outs)
    tot_s2 = sum(o["s2_acc"] for o in outs)
    tot_acc = sum(o["total_acc"] for o in outs)
    tot_byp = sum(o["gate_bypass"] for o in outs)
    tot_inb = sum(o["in_bounds"] for o in outs)
    tot_steps = n_chains * n_steps

    mean_ess = float(np.mean(b_ess[:4]))
    min_ess = float(np.min(b_ess[:4]))
    ess_per_100_fom = 100.0 * mean_ess / tot_fom

    pooled = chains_3d.reshape(-1, 5)
    p_stats = {
        k: {
            "mean": float(pooled[:, i].mean()),
            "sd": float(pooled[:, i].std(ddof=1)),
            "rhat": float(rhats[i]),
            "bulk_ess": float(b_ess[i]),
        } for i, k in enumerate(pkeys)
    }

    results[method] = {
        "n_chains": n_chains, "n_steps_per_chain": n_steps, "total_steps": tot_steps,
        "wall_time_s": wall_m,
        "ms_per_step": 1000.0 * wall_m / tot_steps,
        "total_fom_calls": int(tot_fom),
        "fom_call_pct_of_steps": 100.0 * tot_fom / tot_steps,
        "stage1_pass_rate_pct": 100.0 * tot_s1 / max(tot_inb - tot_byp, 1),
        "stage2_acc_rate_pct": 100.0 * tot_s2 / max(tot_s1, 1),
        "overall_acc_rate_pct": 100.0 * tot_acc / tot_steps,
        "gate_bypass_rate_pct": 100.0 * tot_byp / max(tot_inb, 1),
        "max_rhat": float(max(rhats)),
        "mean_bulk_ess_4d": mean_ess,
        "min_bulk_ess_4d": min_ess,
        "ess_per_100_fom_calls": ess_per_100_fom,
        "params": p_stats,
    }
    print(f"  Done in {wall_m:.1f}s | FOM calls: {tot_fom}/{tot_steps} ({100*tot_fom/tot_steps:.1f}%) | "
          f"S1 pass: {results[method]['stage1_pass_rate_pct']:.1f}% | S2 acc: {results[method]['stage2_acc_rate_pct']:.1f}% | "
          f"Overall acc: {100*tot_acc/tot_steps:.1f}% | ESS/100 FOM: {ess_per_100_fom:.2f} | max Rhat: {max(rhats):.4f}")

    if all(k in results for k in ["cg_da_eu", "da_full", "direct_fom"]):
        cg, df, da = results["cg_da_eu"], results["direct_fom"], results["da_full"]
        results["summary_gains"] = {
            "fom_call_reduction_vs_direct": df["fom_call_pct_of_steps"] / cg["fom_call_pct_of_steps"],
            "per_step_speedup_vs_direct": df["ms_per_step"] / cg["ms_per_step"],
            "ess_per_fom_gain_vs_direct": cg["ess_per_100_fom_calls"] / max(df["ess_per_100_fom_calls"], 1e-9),
            "ess_per_fom_gain_vs_full_da": cg["ess_per_100_fom_calls"] / max(da["ess_per_100_fom_calls"], 1e-9),
        }
        print("\n=== SUMMARY GAINS ===")
        print(json.dumps(results["summary_gains"], indent=2))

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path} in {time.perf_counter()-t_all:.1f}s")


if __name__ == "__main__":
    main()
