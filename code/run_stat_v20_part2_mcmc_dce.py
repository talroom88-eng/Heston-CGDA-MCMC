"""
v20 Part 2: Bayesian MCMC Diagnostics, FOM Posterior Reweighting, 250-Rep Frequentist CI,
            10-Case Student-t4 Robust MCMC, DCE Held-Out Contract CV (ROM vs FOM),
            and DCE Profile Likelihood + 100-Rep Bootstrap.
"""
import os, sys, json, time
from concurrent.futures import ProcessPoolExecutor
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from scipy.special import gammaln
from scipy.stats import norm, rankdata

sys.path.insert(0, "downloads")
sys.path.insert(0, "artifacts/file_generation/ttl=63d/intermediate")
import core, reference, rom
import run_empirical_dce_20261129_v8 as dce_mod

OUT_DIR = "artifacts/file_generation/ttl=63d/intermediate/exp_20261206_v20"
os.makedirs(OUT_DIR, exist_ok=True)

V_ROI = np.linspace(0.01, 0.25, 25)
X_ROI = np.linspace(-0.35, 0.35, 71)
VV, XX = np.meshgrid(V_ROI, X_ROI, indexing="ij")
PTS = np.column_stack([VV.ravel(), XX.ravel()])
W_VEC = rom.trapezoid_weights_nonuniform(V_ROI, X_ROI)
W_SQRT = np.sqrt(W_VEC)
G_ROI_2D = np.tile(np.maximum(1.0 - np.exp(X_ROI), 0.0), (len(V_ROI), 1))
G_ROI = G_ROI_2D.ravel()

BOX_4D = np.array([[0.9, 1.4], [0.025, 0.045], [0.38, 0.52], [-0.85, -0.25]])
BOX_LO, BOX_HI = BOX_4D[:, 0], BOX_4D[:, 1]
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


def eval_eu_quotes(mod, mu):
    Phi_q = mod["Phi"][CAL_NODE_IDX, :]
    out = []
    for tau in CAL_TAUS:
        eta = float(tau) / T_MAX
        xq = np.array([[eta, mu[0], mu[1], mu[2], mu[3]]])
        a_hat = eta * rom.predict_mlp(mod["bundle"], xq)[0]
        eu_q, _ = core.converged_surface(CAL_VS, CAL_XS, float(tau), tuple(mu), r=0.04, q=0.0, tol=2e-8)
        out.append(eu_q.ravel() + Phi_q @ a_hat)
    return np.concatenate(out)


def solve_fom_63_worker(args):
    idx, mu = args
    g = reference.Grid(nv=32, nx=128)
    op, saved, _ = reference.solve(tuple(mu), g, T=0.25, dt=0.0025, outputs=list(CAL_TAUS), tol=1e-9)
    g_nat = np.tile(reference.payoff(op.x), (len(op.v), 1))
    out = []
    for tau in CAL_TAUS:
        diff_i = RegularGridInterpolator((op.v, op.x), saved[float(tau)] - g_nat, method="linear")(PTS).reshape(VV.shape)
        field = (G_ROI_2D + diff_i).ravel()
        out.append(field[CAL_NODE_IDX])
    return idx, np.concatenate(out)


def _ess_1d(chains_2d):
    # chains_2d: (M, N)
    M, N = chains_2d.shape
    c_means = chains_2d.mean(axis=1)
    c_vars = chains_2d.var(axis=1, ddof=1)
    W = c_vars.mean()
    B = N * c_means.var(ddof=1)
    var_plus = ((N - 1.0) / N) * W + (1.0 / N) * B
    # FFT autocorrelation per chain
    max_lag = min(N - 1, 500)
    rho_hat = np.zeros(max_lag)
    for m in range(M):
        x = chains_2d[m] - c_means[m]
        f = np.fft.rfft(x, n=2 * N)
        acf = np.fft.irfft(f * np.conjugate(f))[:max_lag] / N
        rho_hat += acf / M
    rho_hat = 1.0 - (W - rho_hat) / max(var_plus, 1e-15)
    # Initial positive sequence (Geyer)
    tau = -1.0
    for k in range(0, max_lag - 1, 2):
        pair = rho_hat[k] + rho_hat[k + 1]
        if pair < 0:
            break
        tau += 2.0 * pair
    return float(M * N / max(tau, 1.0))


def rank_normalized_split_rhat_ess(chains):
    # chains: (M, N, D) -> split each chain into 2 halves -> (2M, N/2, D)
    M, N, D = chains.shape
    half = N // 2
    split = np.concatenate([chains[:, :half, :], chains[:, half:2*half, :]], axis=0)  # (2M, half, D)
    Ms, Ns, _ = split.shape
    rhat_out, bulk_ess_out, tail_ess_out = [], [], []
    for d in range(D):
        x = split[:, :, d]
        # Rank-normalized normal scores (Vehtari et al., 2021)
        ranks = rankdata(x.ravel()).reshape(Ms, Ns)
        z = norm.ppf((ranks - 0.375) / (Ms * Ns + 0.25))
        c_means = z.mean(axis=1)
        c_vars = z.var(axis=1, ddof=1)
        W = c_vars.mean()
        B = Ns * c_means.var(ddof=1)
        rhat = float(np.sqrt((((Ns - 1.0) / Ns) * W + (1.0 / Ns) * B) / max(W, 1e-15)))
        b_ess = _ess_1d(z)
        # Tail ESS: minimum of ESS of I(x <= q05) and I(x <= q95)
        q05, q95 = np.percentile(x, 5), np.percentile(x, 95)
        t_ess = min(_ess_1d((x <= q05).astype(float)), _ess_1d((x <= q95).astype(float)))
        rhat_out.append(rhat)
        bulk_ess_out.append(b_ess)
        tail_ess_out.append(t_ess)
    return rhat_out, bulk_ess_out, tail_ess_out


def run_am_mcmc(mod, y_obs, n_chains=4, n_iter=6000, burn=2000, likelihood="gaussian", nu=4.0, seed_base=8000):
    # Parameter vector theta = [kappa, theta, sigma, rho, log_sig_eps]
    lo = np.append(BOX_LO, -13.0)
    hi = np.append(BOX_HI, -5.0)
    # Initialize around NLS MAP
    r_init = least_squares(lambda m: eval_eu_quotes(mod, m) - y_obs, MU_CANON, bounds=(BOX_LO, BOX_HI), diff_step=1e-4)
    mu_map = r_init.x
    sig_map = np.clip(np.sqrt(np.mean(r_init.fun ** 2)), 1e-5, 2e-3)
    log_s_map = float(np.log(sig_map))
    n_q = len(y_obs)

    def log_post(th):
        if np.any(th < lo) or np.any(th > hi):
            return -np.inf
        pred = eval_eu_quotes(mod, th[:4])
        sig = np.exp(th[4])
        r = (y_obs - pred) / sig
        if likelihood == "gaussian":
            return -n_q * th[4] - 0.5 * float(np.dot(r, r))
        else:
            return (n_q * (gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(nu * np.pi) - th[4])
                    - 0.5 * (nu + 1.0) * float(np.sum(np.log1p((r * r) / nu))))

    d = 5
    scale0 = np.array([0.015, 0.0008, 0.010, 0.010, 0.12])
    chains = np.zeros((n_chains, n_iter - burn, d))
    t0 = time.perf_counter()
    for c in range(n_chains):
        rng = np.random.default_rng(seed_base + c)
        cur = np.clip(np.append(mu_map, log_s_map) + rng.normal(0.0, 1.5 * scale0), lo + 1e-6, hi - 1e-6)
        lp_cur = log_post(cur)
        cov = np.diag(scale0 ** 2)
        mean_run = cur.copy()
        s_d = (2.38 ** 2) / d
        hist = np.zeros((n_iter, d))
        for it in range(n_iter):
            if it >= 400 and it % 50 == 0:
                cov_emp = np.cov(hist[:it].T)
                cov = s_d * (cov_emp + 1e-8 * np.diag(scale0 ** 2))
            prop = rng.multivariate_normal(cur, cov)
            lp_prop = log_post(prop)
            if np.log(rng.random()) < (lp_prop - lp_cur):
                cur, lp_cur = prop, lp_prop
            hist[it] = cur
        chains[c] = hist[burn:]
    wall_s = time.perf_counter() - t0
    return chains, wall_s


def main():
    t0_all = time.time()
    out = {}

    d4 = np.load("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz")
    p_te = d4["p_te"]
    X_tr, A_tr, E_tr = d4["X_tr"], d4["A_tr"], d4["E_tr"]
    X_va, A_va, E_va = d4["X_va"], d4["A_va"], d4["E_va"]
    X_te, A_te = d4["X_te"], d4["A_te"]

    Phi_eu, _ = build_pod_svd((A_tr - E_tr).T, m=16)
    mod200 = fit_eu_anchored(X_tr, A_tr, E_tr, X_va, A_va, E_va, Phi_eu, reg=1e-9, seed=42, lbfgs_iter=180)

    # =========================================================================
    # 1. LONGER 4x6,000 MCMC (rank-normalized split-Rhat, bulk/tail ESS) + FOM POSTERIOR REWEIGHTING
    # =========================================================================
    print("[1/4] Running 4x6,000 Adaptive Metropolis MCMC + FOM importance reweighting (160 draws)...")
    _, y_clean_canon = solve_fom_63_worker((0, MU_CANON))
    SIGMA_EPS = 5e-5
    rng_y = np.random.default_rng(4242)
    y_obs_canon = y_clean_canon + rng_y.normal(0.0, SIGMA_EPS, size=63)

    chains, mcmc_wall = run_am_mcmc(mod200, y_obs_canon, n_chains=4, n_iter=6000, burn=2000, likelihood="gaussian", seed_base=8100)
    split_rhat, bulk_ess, tail_ess = rank_normalized_split_rhat_ess(chains)
    pooled = chains.reshape(-1, 5)
    pnames = ["kappa", "theta", "sigma", "rho", "log_sig_eps"]
    print(f"  4x6,000 MCMC done in {mcmc_wall:.2f}s | max split-Rhat={max(split_rhat):.4f}, min bulk-ESS={min(bulk_ess):.0f}, min tail-ESS={min(tail_ess):.0f}")

    # FOM posterior importance reweighting on S=160 thinned posterior draws
    S_RW = 160
    idx_thin = np.linspace(0, len(pooled) - 1, S_RW, dtype=int)
    draws_rw = pooled[idx_thin]
    t0_rw = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as ex:
        fom_rw = list(ex.map(solve_fom_63_worker, [(i, draws_rw[i, :4]) for i in range(S_RW)]))
    fom_rw.sort(key=lambda z: z[0])
    P_fom_rw = np.array([z[1] for z in fom_rw])
    P_em_rw = np.array([eval_eu_quotes(mod200, draws_rw[i, :4]) for i in range(S_RW)])
    rw_wall = time.perf_counter() - t0_rw

    sig_rw = np.exp(draws_rw[:, 4])
    ll_fom = -0.5 * np.sum(((y_obs_canon[None, :] - P_fom_rw) / sig_rw[:, None]) ** 2, axis=1)
    ll_em = -0.5 * np.sum(((y_obs_canon[None, :] - P_em_rw) / sig_rw[:, None]) ** 2, axis=1)
    log_w = ll_fom - ll_em
    log_w_shift = log_w - np.max(log_w)
    w = np.exp(log_w_shift)
    w /= np.sum(w)
    ess_is = float(1.0 / np.sum(w ** 2))
    ess_ratio = float(ess_is / S_RW)
    # Empirical KL(pi_em || pi_fom) = E_em[log(pi_em/pi_fom)] = -E_em[log_w] + log(E_em[exp(log_w)])
    kl_emp = float(np.log(np.mean(np.exp(log_w_shift))) - np.mean(log_w_shift))
    tv_emp = float(0.5 * np.sum(np.abs(w - 1.0 / S_RW)))

    em_mean = pooled.mean(axis=0)
    em_sd = pooled.std(axis=0, ddof=1)
    rw_mean = np.sum(w[:, None] * draws_rw, axis=0)
    rw_sd = np.sqrt(np.sum(w[:, None] * (draws_rw - rw_mean[None, :]) ** 2, axis=0))
    mean_shift_sd = np.abs(rw_mean - em_mean) / em_sd

    out["mcmc_long_and_reweighting"] = {
        "n_chains": 4, "n_iter_per_chain": 6000, "burn_in": 2000, "total_evals": 24000,
        "prior_log_sigma_bounds": [-13.0, -5.0],
        "wall_time_s": float(mcmc_wall),
        "params": {
            pnames[j]: {
                "em_mean": float(em_mean[j]), "em_sd": float(em_sd[j]),
                "em_cri95": [float(np.percentile(pooled[:, j], 2.5)), float(np.percentile(pooled[:, j], 97.5))],
                "split_rhat": float(split_rhat[j]), "bulk_ess": float(bulk_ess[j]), "tail_ess": float(tail_ess[j]),
                "fom_rw_mean": float(rw_mean[j]), "fom_rw_sd": float(rw_sd[j]),
                "shift_in_post_sd": float(mean_shift_sd[j]),
            } for j in range(5)
        },
        "reweighting": {
            "n_draws": S_RW, "wall_time_s": float(rw_wall),
            "ess_is": ess_is, "ess_ratio": ess_ratio,
            "empirical_kl": kl_emp, "empirical_tv": tv_emp,
            "max_abs_shift_in_sd": float(np.max(mean_shift_sd[:4])),
        },
    }
    print(f"  FOM Reweighting ({S_RW} draws in {rw_wall:.1f}s): ESS_IS={ess_is:.1f}/{S_RW} ({ess_ratio*100:.1f}%), KL={kl_emp:.4f}, TV={tv_emp:.4f}, max mean shift={np.max(mean_shift_sd[:4]):.3f} SD")

    # =========================================================================
    # 2. 250-REPLICATE FREQUENTIST NLS 95% WALD CI COVERAGE
    # =========================================================================
    print("[2/4] Running 250-replicate Frequentist NLS 95% Wald CI coverage...")
    N_REP = 250
    cov250 = np.zeros((N_REP, 4), dtype=bool)
    wid250 = np.zeros((N_REP, 4))
    t0_f = time.perf_counter()
    for rep in range(N_REP):
        rng_r = np.random.default_rng(12000 + rep)
        y_rep = y_clean_canon + rng_r.normal(0.0, SIGMA_EPS, size=63)
        rf = least_squares(lambda m: eval_eu_quotes(mod200, m) - y_rep, MU_CANON, bounds=(BOX_LO, BOX_HI), diff_step=1e-4)
        s2 = float(np.dot(rf.fun, rf.fun) / (63 - 4))
        J = rf.jac
        se = np.sqrt(np.diag(s2 * np.linalg.inv(J.T @ J + 1e-12 * np.eye(4))))
        half = 1.959964 * se
        cov250[rep] = (MU_CANON >= rf.x - half) & (MU_CANON <= rf.x + half)
        wid250[rep] = 2.0 * half
    freq_wall = time.perf_counter() - t0_f
    out["frequentist_250_reps"] = {
        "n_replicates": N_REP, "wall_time_s": float(freq_wall),
        "mean_coverage_pct": float(cov250.mean() * 100.0),
        "per_param": {
            pnames[j]: {
                "cov95_pct": float(cov250[:, j].mean() * 100.0),
                "mc_se_pct": float(np.sqrt(cov250[:, j].mean() * (1 - cov250[:, j].mean()) / N_REP) * 100.0),
                "mean_width": float(wid250[:, j].mean()),
            } for j in range(4)
        },
    }
    print(f"  250-rep Frequentist ({freq_wall:.2f}s): mean cov={cov250.mean()*100:.1f}% | " +
          ", ".join([f"{pnames[j]}={cov250[:,j].mean()*100:.1f}%" for j in range(4)]))

    # =========================================================================
    # 3. 10-CASE STUDENT-t4 vs GAUSSIAN MCMC UNDER 5% QUOTE OUTLIERS
    # =========================================================================
    print("[3/4] Running 10-case Student-t4 vs Gaussian MCMC under 5% quote outliers...")
    t4_cases = []
    for ic in range(10):
        mu_true = p_te[ic]
        sl = slice(ic * 11, (ic + 1) * 11)
        eta_c, A_c = X_te[sl, 0], A_te[sl]
        q_clean = np.concatenate([A_c[int(np.argmin(np.abs(eta_c - t / T_MAX))), CAL_NODE_IDX] for t in CAL_TAUS])
        rng_o = np.random.default_rng(15000 + ic)
        q_cont = q_clean + rng_o.normal(0.0, SIGMA_EPS, size=63)
        out_idx = rng_o.choice(63, size=3, replace=False)
        q_cont[out_idx] += rng_o.choice([-1.0, 1.0], size=3) * rng_o.uniform(10.0, 12.0, size=3) * SIGMA_EPS

        cg, _ = run_am_mcmc(mod200, q_cont, n_chains=2, n_iter=2500, burn=800, likelihood="gaussian", seed_base=16000 + 10*ic)
        ct, _ = run_am_mcmc(mod200, q_cont, n_chains=2, n_iter=2500, burn=800, likelihood="student_t", nu=4.0, seed_base=17000 + 10*ic)
        pg, pt = cg.reshape(-1, 5), ct.reshape(-1, 5)

        def summ(pl):
            pm = pl[:, :4].mean(axis=0)
            rel = float(np.mean(np.abs(pm - mu_true) / np.abs(mu_true)) * 100.0)
            lo95, hi95 = np.percentile(pl[:, :4], 2.5, axis=0), np.percentile(pl[:, :4], 97.5, axis=0)
            w95 = (hi95 - lo95).tolist()
            cov = int(np.sum((mu_true >= lo95) & (mu_true <= hi95)))
            sig_hat = float(np.exp(pl[:, 4].mean()))
            return {"rel_err_pct": rel, "sig_hat": sig_hat, "w95": w95, "covered_of_4": cov}

        t4_cases.append({"case": ic, "gaussian": summ(pg), "student_t4": summ(pt)})

    g_err = [c["gaussian"]["rel_err_pct"] for c in t4_cases]
    t_err = [c["student_t4"]["rel_err_pct"] for c in t4_cases]
    g_sig = [c["gaussian"]["sig_hat"] for c in t4_cases]
    t_sig = [c["student_t4"]["sig_hat"] for c in t4_cases]
    g_w = np.array([c["gaussian"]["w95"] for c in t4_cases]).mean(axis=0)
    t_w = np.array([c["student_t4"]["w95"] for c in t4_cases]).mean(axis=0)
    w_ratio = (g_w / t_w).tolist()

    out["student_t4_10_cases"] = {
        "n_cases": 10,
        "gaussian_mean_rel_err_pct": float(np.mean(g_err)),
        "student_t4_mean_rel_err_pct": float(np.mean(t_err)),
        "gaussian_mean_sigma_hat": float(np.mean(g_sig)),
        "student_t4_mean_sigma_hat": float(np.mean(t_sig)),
        "gaussian_mean_w95": {pnames[j]: float(g_w[j]) for j in range(4)},
        "student_t4_mean_w95": {pnames[j]: float(t_w[j]) for j in range(4)},
        "width_reduction_factor": {pnames[j]: float(w_ratio[j]) for j in range(4)},
        "gaussian_total_covered_of_40": int(sum(c["gaussian"]["covered_of_4"] for c in t4_cases)),
        "student_t4_total_covered_of_40": int(sum(c["student_t4"]["covered_of_4"] for c in t4_cases)),
    }
    print(f"  10-case Outliers: Gauss err={np.mean(g_err):.2f}% (sig={np.mean(g_sig):.2e}) vs t4 err={np.mean(t_err):.2f}% (sig={np.mean(t_sig):.2e}), width ratios={np.round(w_ratio, 2)}")

    # =========================================================================
    # 4. DCE HELD-OUT CONTRACT-GROUP CV (ROM vs FOM) + PROFILE LIKELIHOOD & 100-REP BOOTSTRAP
    # =========================================================================
    print("[4/4] Running DCE held-out contract-group CV (ROM vs FOM) + Profile likelihood & 100-rep Bootstrap...")
    df_clean = pd.read_csv("artifacts/file_generation/ttl=63d/intermediate/dce_soymeal_2024_clean_puts.csv")
    dc = df_clean.groupby("date").agg(n_q=("opt_settle", "size"), n_mat=("tau", "nunique"))
    valid_days = sorted(dc[(dc["n_q"] >= 25) & (dc["n_mat"] >= 2)].index.tolist())
    df_final = df_clean[df_clean["date"].isin(valid_days)].copy()

    # Train DCE European-anchored surrogate (identical to v8)
    ddce = np.load("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v8/dce_futures_opt_surrogate_data_v8.npz")
    X_dtr, A_dtr, E_dtr = ddce["X_tr"], ddce["A_tr"], ddce["E_tr"]
    X_dva, A_dva, E_dva = ddce["X_va"], ddce["A_va"], ddce["E_va"]
    Phi_d_eu, _ = dce_mod.build_pod_svd(A_dtr - E_dtr, m=16)
    dce_bounds = (np.array([0.0, 0.5, 0.02, 0.15, -0.60]), np.array([1.0, 4.0, 0.08, 0.90, 0.60]))
    a_tr_d = (A_dtr - E_dtr) @ (W_VEC[:, None] * Phi_d_eu)
    a_va_d = (A_dva - E_dva) @ (W_VEC[:, None] * Phi_d_eu)
    bundle_d = dce_mod.train_seed_worker((X_dtr, a_tr_d / X_dtr[:, 0:1], X_dva, a_va_d / X_dva[:, 0:1], 42, 1e-9, dce_bounds, X_dtr[:, 0], X_dva[:, 0], 16))
    mod_dce = {"bundle": bundle_d, "Phi": Phi_d_eu, "Phi_grid": Phi_d_eu.reshape(len(V_ROI), len(X_ROI), 16), "anchored": True}

    DCE_LO = np.array([0.01, 0.5, 0.02, 0.15, -0.60])
    DCE_HI = np.array([0.25, 4.0, 0.08, 0.90, 0.60])

    def pack_quotes(sub):
        K_arr, P_mkt, taus, xs = sub["K"].to_numpy(), sub["opt_settle"].to_numpy(), sub["tau"].to_numpy(), sub["x"].to_numpy()
        taus_u = np.unique(taus)
        x_groups, order_idx = [], []
        for t in taus_u:
            idx_t = np.where(taus == t)[0]
            x_groups.append(xs[idx_t])
            order_idx.append(idx_t)
        order_idx = np.concatenate(order_idx)
        return K_arr[order_idx], P_mkt[order_idx], taus_u, x_groups

    # 4a. Held-out contract-group CV across 24 evenly spaced trading days (hold out every 5th contract sorted by (tau, K) -> 20% OOS)
    audit_idx = np.linspace(0, len(valid_days) - 1, 24, dtype=int)
    audit_dates = [valid_days[i] for i in audit_idx]
    oos_rom_rmses, oos_fom_rmses, oos_gap_maes, is_rom_rmses = [], [], [], []
    for dt in audit_dates:
        sub = df_final[df_final["date"] == dt].sort_values(["tau", "K"]).reset_index(drop=True)
        oos_mask = (np.arange(len(sub)) % 5 == 2)  # stratified 20% held-out contracts across maturities & strikes
        sub_tr = sub[~oos_mask]
        sub_te = sub[oos_mask]
        K_tr, P_tr, tu_tr, xg_tr = pack_quotes(sub_tr)
        K_te, P_te, tu_te, xg_te = pack_quotes(sub_te)
        v0_init = float(np.clip(np.median(sub_tr["iv"].to_numpy()) ** 2, 0.015, 0.20))
        xi0 = np.array([v0_init, 2.0, v0_init, 0.45, 0.0])
        res = least_squares(lambda xi: dce_mod.eval_surrogate_quotes(mod_dce, "european_anchor", xi[0], xi[1:], tu_tr, xg_tr) * K_tr - P_tr,
                            xi0, bounds=(DCE_LO, DCE_HI), xtol=1e-7, ftol=1e-7, max_nfev=80)
        xi_hat = res.x
        is_rom_rmses.append(float(np.sqrt(np.mean(res.fun ** 2))))
        P_rom_oos = dce_mod.eval_surrogate_quotes(mod_dce, "european_anchor", xi_hat[0], xi_hat[1:], tu_te, xg_te) * K_te
        P_fom_oos = dce_mod.eval_fom_quotes(xi_hat[0], xi_hat[1:], tu_te, xg_te) * K_te
        oos_rom_rmses.append(float(np.sqrt(np.mean((P_rom_oos - P_te) ** 2))))
        oos_fom_rmses.append(float(np.sqrt(np.mean((P_fom_oos - P_te) ** 2))))
        oos_gap_maes.append(float(np.mean(np.abs(P_rom_oos - P_fom_oos))))

    out["dce_oos_contract_cv"] = {
        "n_audit_days": 24, "holdout_fraction": 0.20,
        "in_sample_rom_rmse_mean": float(np.mean(is_rom_rmses)),
        "oos_rom_rmse_mean": float(np.mean(oos_rom_rmses)),
        "oos_rom_rmse_median": float(np.median(oos_rom_rmses)),
        "oos_fom_rmse_mean": float(np.mean(oos_fom_rmses)),
        "oos_fom_rmse_median": float(np.median(oos_fom_rmses)),
        "oos_rom_vs_fom_mae_mean": float(np.mean(oos_gap_maes)),
    }
    print(f"  DCE 24-day OOS 20% contract CV: In-sample ROM={np.mean(is_rom_rmses):.3f} | OOS ROM={np.mean(oos_rom_rmses):.3f} vs OOS FOM={np.mean(oos_fom_rmses):.3f} CNY/ton (ROM-FOM OOS MAE={np.mean(oos_gap_maes):.4f})")

    # 4b. DCE Profile Likelihood & B=100 Residual Bootstrap on 2024-03-15 (63 quotes)
    sub_mar = df_final[df_final["date"] == "2024-03-15"]
    K_m, P_m, tu_m, xg_m = pack_quotes(sub_mar)
    v0_init = float(np.clip(np.median(sub_mar["iv"].to_numpy()) ** 2, 0.015, 0.20))
    xi0_m = np.array([v0_init, 2.0, v0_init, 0.45, 0.0])
    fit_m = least_squares(lambda xi: dce_mod.eval_surrogate_quotes(mod_dce, "european_anchor", xi[0], xi[1:], tu_m, xg_m) * K_m - P_m,
                          xi0_m, bounds=(DCE_LO, DCE_HI), xtol=1e-8, ftol=1e-8)
    xi_mle = fit_m.x
    sse_min = float(np.dot(fit_m.fun, fit_m.fun))
    P_hat_m = P_m + fit_m.fun
    resid_m = -fit_m.fun  # P_m - P_hat_m

    # 1D Profile Likelihood (Delta SSE / sigma_hat^2 -> chi2_1 threshold 3.84) for kappa, sigma, rho
    sig2_m = sse_min / (len(P_m) - 5)
    prof_res = {}
    for j, nm, grid in [
        (1, "kappa", np.linspace(0.5, 4.0, 15)),
        (3, "sigma", np.linspace(0.15, 0.90, 15)),
        (4, "rho", np.linspace(-0.20, 0.35, 15)),
    ]:
        deltas = []
        free_idx = [k for k in range(5) if k != j]
        for val in grid:
            def res_p(xf):
                xi_full = np.empty(5)
                xi_full[j] = val
                xi_full[free_idx] = xf
                return dce_mod.eval_surrogate_quotes(mod_dce, "european_anchor", xi_full[0], xi_full[1:], tu_m, xg_m) * K_m - P_m
            rp = least_squares(res_p, xi_mle[free_idx], bounds=(DCE_LO[free_idx], DCE_HI[free_idx]), xtol=1e-6, ftol=1e-6, max_nfev=60)
            sse_p = float(np.dot(rp.fun, rp.fun))
            deltas.append(float(max(0.0, (sse_p - sse_min) / sig2_m)))
        prof_res[nm] = {"grid": grid.tolist(), "profile_chi2": deltas, "max_chi2": float(max(deltas))}

    # B=100 residual bootstrap
    B_BOOT = 100
    boot_xi = np.zeros((B_BOOT, 5))
    rng_b = np.random.default_rng(20261206)
    for b in range(B_BOOT):
        P_boot = P_hat_m + rng_b.choice(resid_m, size=len(P_m), replace=True)
        rb = least_squares(lambda xi: dce_mod.eval_surrogate_quotes(mod_dce, "european_anchor", xi[0], xi[1:], tu_m, xg_m) * K_m - P_boot,
                           xi_mle, bounds=(DCE_LO, DCE_HI), xtol=1e-6, ftol=1e-6, max_nfev=60)
        boot_xi[b] = rb.x

    dce_pnames = ["v0", "kappa", "theta", "sigma", "rho"]
    boot_summary = {}
    for j, nm in enumerate(dce_pnames):
        boot_summary[nm] = {
            "mle": float(xi_mle[j]),
            "boot_mean": float(boot_xi[:, j].mean()),
            "boot_sd": float(boot_xi[:, j].std(ddof=1)),
            "boot_ci95": [float(np.percentile(boot_xi[:, j], 2.5)), float(np.percentile(boot_xi[:, j], 97.5))],
        }
    out["dce_profile_and_bootstrap"] = {
        "date": "2024-03-15", "n_quotes": int(len(P_m)),
        "mle_rmse_cny": float(np.sqrt(sse_min / len(P_m))),
        "profile_likelihood": prof_res,
        "bootstrap_100": boot_summary,
    }
    print(f"  DCE 2024-03-15 Profile max chi2: kappa={prof_res['kappa']['max_chi2']:.2f}, sigma={prof_res['sigma']['max_chi2']:.2f}, rho={prof_res['rho']['max_chi2']:.2f}")
    for nm in dce_pnames:
        bs = boot_summary[nm]
        print(f"    Boot {nm:5s}: MLE={bs['mle']:.4f}, 95% CI=[{bs['boot_ci95'][0]:.4f}, {bs['boot_ci95'][1]:.4f}]")

    with open(os.path.join(OUT_DIR, "v20_part2_mcmc_dce.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Part 2 completed in {time.time() - t0_all:.1f}s")


if __name__ == "__main__":
    main()
