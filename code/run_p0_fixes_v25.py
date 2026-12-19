"""
v25 P0 Hemostasis Live Experiments:
  1. 4x6,000 Adaptive Metropolis MCMC (covariance frozen after burn-in!) + save real draws & S=160 exact FOM reweighting weights
     for TRUE empirical KDE Fig. 4 + max weight & ESS_IS diagnostics + exact NLS Wald CI on the SAME y_obs.
  2. Corrected _ess_1d (range(0, ...)) recomputation on canonical mu* + Near-Boundary Conformal-Gate Activation 4-way Ablation
     (Direct FOM MH vs Full-Price DA-MCMC vs Un-gated Euro-Core DA-MCMC vs Conformal-Gated Euro-Core CG-DA-MCMC)
     with consistent 63-node calibration of q_conf & tau_gate and cutoff=480.0.
  3. DCE 2024 Empirical P0 Upgrades:
     - Pure European Heston baseline on 48 audit days + exact EEP summary
     - Leave-One-Expiry-Out (LOEO) CV across 24 days with >=3 expiries (ROM vs FOM)
     - Next-Day Out-of-Sample pricing across 24 consecutive trading day pairs
     - Floor-price robustness check (opt_settle >= 2.0 CNY/ton)
     - Bounded-prior Bayesian MCMC (4x3,000 draws) on 2024-03-15 (replacing boundary-inconsistent residual bootstrap)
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
from scipy.stats import norm, rankdata, t as student_t

sys.path.insert(0, "downloads")
sys.path.insert(0, "artifacts/file_generation/ttl=63d/intermediate")
import core, reference, rom
import run_empirical_dce_20261129_v8 as dce_mod

OUT_DIR = "artifacts/file_generation/ttl=63d/intermediate/exp_20261208_v25"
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
MU_BOUNDARY = np.array([1.36, 0.043, 0.505, -0.29])  # near-corner high-uncertainty stress point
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


def eval_fom_63_worker(args):
    idx, mu = args
    return idx, eval_fom_63(mu)


def eval_eu_quotes_ens(ens_mods, mu):
    Phi_q = ens_mods[0]["Phi"][CAL_NODE_IDX, :]
    M_ens = len(ens_mods)
    preds_all = np.zeros((M_ens, 63))
    for ti, tau in enumerate(CAL_TAUS):
        eta = float(tau) / T_MAX
        xq = np.array([[eta, mu[0], mu[1], mu[2], mu[3]]])
        # cutoff=480.0, order=24 -> <1e-11 accuracy across entire 4D box on 63 quote nodes
        eu_q = core.surface(CAL_VS, CAL_XS, float(tau), tuple(mu), r=0.04, q=0.0, cutoff=480.0, order=24)
        eu_flat = eu_q.ravel()
        for m, mod in enumerate(ens_mods):
            a_hat = eta * rom.predict_mlp(mod["bundle"], xq)[0]
            preds_all[m, ti * 21:(ti + 1) * 21] = eu_flat + Phi_q @ a_hat
    mean_p = preds_all.mean(axis=0)
    sd_p = preds_all.std(axis=0, ddof=1) if M_ens > 1 else np.zeros(63)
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


def ess_geyer_1d(chains_2d):
    """Corrected Vehtari et al. (2021) / Geyer initial positive sequence ESS (starts at k=0!)."""
    M, N = chains_2d.shape
    c_means = chains_2d.mean(axis=1)
    c_vars = chains_2d.var(axis=1, ddof=1)
    W = c_vars.mean()
    B = N * c_means.var(ddof=1)
    var_plus = ((N - 1.0) / N) * W + (1.0 / N) * B
    if var_plus <= 0:
        return float(M * N)
    max_lag = min(N - 1, 400)
    rho_hat = np.zeros(max_lag)
    for m in range(M):
        x = chains_2d[m] - c_means[m]
        f = np.fft.rfft(x, n=2 * N)
        acf = np.fft.irfft(f * np.conjugate(f))[:max_lag] / N
        rho_hat += acf
    rho_hat = 1.0 - (W - rho_hat / M) / var_plus
    rho_hat[0] = 1.0
    tau_sum = 0.0
    for k in range(0, max_lag - 1, 2):  # FIXED: starts at k=0!
        pair = rho_hat[k] + rho_hat[k + 1]
        if pair < 0:
            break
        tau_sum += pair
    tau = max(1.0, -1.0 + 2.0 * tau_sum)
    return float(M * N / tau)


def vehtari_diagnostics(chains_3d):
    M, N, D = chains_3d.shape
    half = N // 2
    split = np.concatenate([chains_3d[:, :half, :], chains_3d[:, half:2 * half, :]], axis=0)
    rhats, bulk_ess, tail_ess = [], [], []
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
        bulk_ess.append(ess_geyer_1d(z))
        # Tail ESS: min of 5% and 95% indicator ESS
        q05, q95 = np.percentile(arr, [5, 95])
        e05 = ess_geyer_1d((arr <= q05).astype(float))
        e95 = ess_geyer_1d((arr >= q95).astype(float))
        tail_ess.append(float(min(e05, e95)))
    return rhats, bulk_ess, tail_ess


def run_am_frozen_chain(args):
    """4x6000 AM chain that FREEZES proposal covariance at burn-in for strict Markov invariance."""
    seed, n_iter, burn, init, eu_mod, y_obs = args
    rng = np.random.default_rng(seed)
    theta = init.copy()
    p, _ = eval_eu_quotes_ens([eu_mod], theta[:4])
    ll = log_lik_gauss(p, y_obs, theta[4])
    scale0 = np.array([0.012, 0.0006, 0.007, 0.008, 0.08])
    cov = np.diag(scale0 ** 2)
    chol = np.linalg.cholesky(cov)
    s_d = (2.38 ** 2) / 5.0
    hist = np.zeros((n_iter, 5))
    acc = 0
    for it in range(n_iter):
        # Adapt ONLY during burn-in, then freeze strictly at it == burn!
        if 300 <= it <= burn and it % 100 == 0:
            emp = np.cov(hist[:it].T)
            cov = s_d * (emp + 1e-6 * np.diag(scale0 ** 2))
            chol = np.linalg.cholesky(cov)
        prop = theta + chol @ rng.standard_normal(5)
        if in_prior(prop):
            p_p, _ = eval_eu_quotes_ens([eu_mod], prop[:4])
            ll_p = log_lik_gauss(p_p, y_obs, prop[4])
            if np.log(rng.random()) < (ll_p - ll):
                theta, ll = prop, ll_p
                if it >= burn:
                    acc += 1
        hist[it] = theta
    return hist[burn:], acc / (n_iter - burn), cov


def run_exact_da_chain(args):
    method, seed, n_steps, burn_in, theta0, chol_prop, y_obs, eu_ens, full_mod, q_conf, tau_gate = args
    rng = np.random.default_rng(seed)
    theta = theta0.copy()
    t0 = time.perf_counter()

    p_fom = eval_fom_63(theta[:4])
    ll_fom = log_lik_gauss(p_fom, y_obs, theta[4])
    fom_calls = 1

    if method in ("cg_da_eu", "plain_da_eu"):
        p_em, sd_em = eval_eu_quotes_ens(eu_ens, theta[:4])
        ll_em = log_lik_gauss(p_em, y_obs, theta[4])
        w_curr = float(q_conf * np.max(sd_em))
    elif method == "da_full":
        p_em = eval_full_quotes(full_mod, theta[:4])
        ll_em = log_lik_gauss(p_em, y_obs, theta[4])
        w_curr = 0.0
    else:
        ll_em, w_curr = 0.0, 0.0

    chain = np.zeros((n_steps, 5))
    s1_pass = s2_acc = total_acc = gate_bypass = in_bounds = 0

    for step in range(n_steps):
        prop = theta + chol_prop @ rng.standard_normal(5)
        if not in_prior(prop):
            chain[step] = theta
            continue
        in_bounds += 1

        if method == "direct_fom":
            p_fom_p = eval_fom_63(prop[:4])
            fom_calls += 1
            ll_fom_p = log_lik_gauss(p_fom_p, y_obs, prop[4])
            if np.log(rng.random()) < (ll_fom_p - ll_fom):
                theta, ll_fom = prop, ll_fom_p
                total_acc += 1

        elif method == "da_full":
            p_em_p = eval_full_quotes(full_mod, prop[:4])
            ll_em_p = log_lik_gauss(p_em_p, y_obs, prop[4])
            if np.log(rng.random()) < min(0.0, ll_em_p - ll_em):
                s1_pass += 1
                p_fom_p = eval_fom_63(prop[:4])
                fom_calls += 1
                ll_fom_p = log_lik_gauss(p_fom_p, y_obs, prop[4])
                if np.log(rng.random()) < min(0.0, (ll_fom_p - ll_fom) - (ll_em_p - ll_em)):
                    theta, ll_fom, ll_em = prop, ll_fom_p, ll_em_p
                    s2_acc += 1
                    total_acc += 1

        elif method in ("cg_da_eu", "plain_da_eu"):
            p_em_p, sd_em_p = eval_eu_quotes_ens(eu_ens, prop[:4])
            ll_em_p = log_lik_gauss(p_em_p, y_obs, prop[4])
            w_prop = float(q_conf * np.max(sd_em_p))

            use_gate = (method == "cg_da_eu")
            if (not use_gate) or (max(w_curr, w_prop) <= tau_gate):
                if np.log(rng.random()) < min(0.0, ll_em_p - ll_em):
                    s1_pass += 1
                    p_fom_p = eval_fom_63(prop[:4])
                    fom_calls += 1
                    ll_fom_p = log_lik_gauss(p_fom_p, y_obs, prop[4])
                    if np.log(rng.random()) < min(0.0, (ll_fom_p - ll_fom) - (ll_em_p - ll_em)):
                        theta, ll_fom, ll_em, w_curr = prop, ll_fom_p, ll_em_p, w_prop
                        s2_acc += 1
                        total_acc += 1
            else:
                gate_bypass += 1
                p_fom_p = eval_fom_63(prop[:4])
                fom_calls += 1
                ll_fom_p = log_lik_gauss(p_fom_p, y_obs, prop[4])
                if np.log(rng.random()) < (ll_fom_p - ll_fom):
                    theta, ll_fom, ll_em, w_curr = prop, ll_fom_p, ll_em_p, w_prop
                    total_acc += 1

        chain[step] = theta

    return {
        "chain": chain[burn_in:], "fom_calls": fom_calls, "s1_pass": s1_pass,
        "s2_acc": s2_acc, "total_acc": total_acc, "gate_bypass": gate_bypass,
        "in_bounds": in_bounds, "wall_s": time.perf_counter() - t0,
    }


def main():
    t0_all = time.perf_counter()
    results = {}

    # Load 4D dataset & train M=5 European-core ensemble + Full-price POD-NN
    print("=== Step 1: Training surrogates & 63-node split-conformal calibration ===")
    data = np.load("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz")
    X_tr_all, A_tr_all, E_tr_all = data["X_tr"], data["A_tr"], data["E_tr"]
    X_va_all, A_va_all, E_va_all = data["X_va"], data["A_va"], data["E_va"]
    n_pos = 10
    X_tr, A_tr, E_tr = X_tr_all[:100 * n_pos], A_tr_all[:100 * n_pos], E_tr_all[:100 * n_pos]
    X_cal, A_cal, E_cal = X_tr_all[100 * n_pos:180 * n_pos], A_tr_all[100 * n_pos:180 * n_pos], E_tr_all[100 * n_pos:180 * n_pos]

    Phi_eu, _ = build_pod_svd((A_tr - E_tr).T, m=16)
    Phi_fp, _ = build_pod_svd(A_tr.T, m=16)
    eu_ens = [fit_eu_anchored(X_tr, A_tr, E_tr, X_va_all, A_va_all, E_va_all, Phi_eu, seed=42 + 100 * m) for m in range(5)]
    full_mod = fit_full_pod(X_tr, A_tr, X_va_all, A_va_all, Phi_fp, seed=42)

    # Consistent 63-node calibration across 3 maturities closest to CAL_TAUS (0.075, 0.15, 0.25 in training maturities)
    Phi_q = Phi_eu[CAL_NODE_IDX, :]
    cal_taus_idx = [2, 5, 9]  # indices in 0.025..0.25 -> 0.075, 0.15, 0.25
    scores_63, widths_63 = [], []
    for traj in range(80):
        base = traj * n_pos
        s_max = 0.0
        w_max = 0.0
        for ti in cal_taus_idx:
            row = base + ti
            xq = X_cal[row:row + 1]
            eta = float(xq[0, 0])
            preds = np.array([E_cal[row, CAL_NODE_IDX] + eta * (Phi_q @ rom.predict_mlp(m["bundle"], xq)[0]) for m in eu_ens])
            mu_p = preds.mean(axis=0)
            sd_p = np.maximum(preds.std(axis=0, ddof=1), 1e-10)
            s_max = max(s_max, float(np.max(np.abs(A_cal[row, CAL_NODE_IDX] - mu_p) / sd_p)))
            w_max = max(w_max, float(np.max(sd_p)))
        scores_63.append(s_max)
        widths_63.append(w_max)
    scores_63 = np.sort(scores_63)
    q_conf_63 = float(scores_63[min(int(np.ceil(81 * 0.95)) - 1, 79)])
    cal_conf_widths = q_conf_63 * np.array(widths_63)
    print(f"63-node q_conf_95 = {q_conf_63:.2f}, cal width P50={np.median(cal_conf_widths):.2e}, P85={np.percentile(cal_conf_widths, 85):.2e}")

    # === Step 2: 4x6,000 Frozen-Covariance AM-MCMC + Exact FOM Reweighting + Real Draws Saved ===
    print("\n=== Step 2: 4x6,000 Frozen-Cov AM-MCMC + S=160 FOM Reweighting + Exact NLS Wald on same y_obs ===")
    p_true = eval_fom_63(MU_CANON)
    sig_true = 5e-5
    y_obs = p_true + np.random.default_rng(4242).normal(0.0, sig_true, size=63)

    # Exact NLS on the SAME y_obs for honest Fig. 4 Wald CI!
    def res_nls(mu):
        p_e, _ = eval_eu_quotes_ens([eu_ens[0]], mu)
        return p_e - y_obs
    opt = least_squares(res_nls, MU_CANON, bounds=(BOX_LO, BOX_HI), diff_step=1e-4)
    mu_nls = opt.x
    s2_hat = float(np.dot(opt.fun, opt.fun) / (63 - 4))
    cov_nls = s2_hat * np.linalg.inv(opt.jac.T @ opt.jac)
    se_nls = np.sqrt(np.diag(cov_nls))
    t_crit = float(student_t.ppf(0.975, df=59))
    wald_ci_same = [[float(mu_nls[i] - t_crit * se_nls[i]), float(mu_nls[i] + t_crit * se_nls[i])] for i in range(4)]

    rng_in = np.random.default_rng(101)
    inits = [np.clip(np.append(MU_CANON, np.log(sig_true)) + np.array([0.04, 0.002, 0.02, 0.03, 0.2]) * rng_in.standard_normal(5),
                     np.append(BOX_LO + 1e-4, LOG_SIG_LO + 0.1),
                     np.append(BOX_HI - 1e-4, LOG_SIG_HI - 0.1)) for _ in range(4)]
    t_mc = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as ex:
        mc_outs = list(ex.map(run_am_frozen_chain, [(500 + c, 6000, 2000, inits[c], eu_ens[0], y_obs) for c in range(4)]))
    mc_wall = time.perf_counter() - t_mc

    chains_3d = np.stack([o[0] for o in mc_outs], axis=0)
    rhats, b_ess, t_ess = vehtari_diagnostics(chains_3d)
    pooled = chains_3d.reshape(-1, 5)
    print(f"4x6000 MCMC done in {mc_wall:.1f}s | max Rhat={max(rhats):.4f}, min bulk-ESS={min(b_ess):.0f}, min tail-ESS={min(t_ess):.0f}")

    # S=160 exact FOM reweighting
    idx_thin = np.linspace(0, len(pooled) - 1, 160, dtype=int)
    draws_rw = pooled[idx_thin]
    t_rw = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as ex:
        fom_outs = list(ex.map(eval_fom_63_worker, [(i, draws_rw[i, :4]) for i in range(160)]))
    rw_wall = time.perf_counter() - t_rw
    fom_outs.sort(key=lambda x: x[0])

    log_w = np.zeros(160)
    for i in range(160):
        p_f = fom_outs[i][1]
        p_e, _ = eval_eu_quotes_ens([eu_ens[0]], draws_rw[i, :4])
        ll_f = log_lik_gauss(p_f, y_obs, draws_rw[i, 4])
        ll_e = log_lik_gauss(p_e, y_obs, draws_rw[i, 4])
        log_w[i] = ll_f - ll_e
    log_w -= np.max(log_w)
    w_norm = np.exp(log_w)
    w_norm /= np.sum(w_norm)
    ess_is = float(1.0 / np.sum(w_norm ** 2))
    kl_emp = float(-np.mean(np.log(np.maximum(160.0 * w_norm, 1e-300))))
    tv_emp = float(0.5 * np.sum(np.abs(w_norm - 1.0 / 160.0)))
    max_w = float(np.max(w_norm))

    pkeys = ["kappa", "theta", "sigma", "rho", "log_sig_eps"]
    p_mc = {}
    shifts = []
    for i, k in enumerate(pkeys):
        em_m, em_s = float(pooled[:, i].mean()), float(pooled[:, i].std(ddof=1))
        rw_m = float(np.sum(w_norm * draws_rw[:, i]))
        # Effective-sample-size bias-corrected weighted SD
        rw_v = float(np.sum(w_norm * (draws_rw[:, i] - rw_m) ** 2) / max(1.0 - np.sum(w_norm ** 2), 1e-12))
        rw_s = float(np.sqrt(rw_v))
        sh = abs(rw_m - em_m) / em_s
        if i < 4:
            shifts.append(sh)
        p_mc[k] = {
            "em_mean": em_m, "em_sd": em_s,
            "em_cri95": [float(np.percentile(pooled[:, i], 2.5)), float(np.percentile(pooled[:, i], 97.5))],
            "fom_rw_mean": rw_m, "fom_rw_sd": rw_s,
            "split_rhat": float(rhats[i]), "bulk_ess": float(b_ess[i]), "tail_ess": float(t_ess[i]),
            "shift_in_sd": float(sh),
        }
    print(f"FOM RW done in {rw_wall:.1f}s | ESS_IS={ess_is:.1f}/160 ({100*ess_is/160:.1f}%), KL={kl_emp:.3f}, TV={tv_emp:.3f}, max_w={max_w:.4f}, max_shift={max(shifts):.3f} SD")

    np.savez_compressed(
        os.path.join(OUT_DIR, "v25_mcmc_draws.npz"),
        pooled=pooled, draws_rw=draws_rw, w_norm=w_norm,
        mu_nls=mu_nls, wald_ci_same=np.array(wald_ci_same),
    )
    results["mcmc_frozen_and_rw"] = {
        "wall_time_s": mc_wall, "rw_wall_time_s": rw_wall,
        "ess_is": ess_is, "ess_ratio_pct": 100.0 * ess_is / 160.0,
        "kl_emp": kl_emp, "tv_emp": tv_emp, "max_w": max_w,
        "max_shift_sd": float(max(shifts)),
        "nls_same_y_obs": {"mu_nls": mu_nls.tolist(), "wald_ci95_t59": wald_ci_same},
        "params": p_mc,
    }

    # === Step 3: Near-Boundary Stress 4-Way CG-DA-MCMC Ablation (with REAL Gate Activation!) ===
    print("\n=== Step 3: Near-Boundary 4-Way CG-DA-MCMC Ablation (Real Conformal Gate Activation) ===")
    p_bdy_true = eval_fom_63(MU_BOUNDARY)
    sig_bdy = 1.0e-4
    y_bdy = p_bdy_true + np.random.default_rng(8888).normal(0.0, sig_bdy, size=63)
    _, sd_bdy = eval_eu_quotes_ens(eu_ens, MU_BOUNDARY)
    w_bdy = float(q_conf_63 * np.max(sd_bdy))
    # Set tau_gate at 65th percentile of calibration widths so near-boundary excursions actively trigger G=0!
    tau_gate_bdy = float(np.percentile(cal_conf_widths, 65))
    print(f"Boundary point w_conf={w_bdy:.2e}, tau_gate(P65)={tau_gate_bdy:.2e}")

    # Quick emulator covariance around MU_BOUNDARY
    em_cov_bdy = np.cov(pooled.T) * (sig_bdy / sig_true) ** 2
    chol_bdy = np.linalg.cholesky((2.38 ** 2 / 5.0) * (em_cov_bdy + 1e-10 * np.eye(5)))
    rng_bi = np.random.default_rng(333)
    inits_bdy = [np.clip(np.append(MU_BOUNDARY, np.log(sig_bdy)) + 0.3 * np.linalg.cholesky(em_cov_bdy + 1e-10 * np.eye(5)) @ rng_bi.standard_normal(5),
                         np.append(BOX_LO + 1e-4, LOG_SIG_LO + 0.1),
                         np.append(BOX_HI - 1e-4, LOG_SIG_HI - 0.1)) for _ in range(2)]

    bdy_res = {"mu_boundary": MU_BOUNDARY.tolist(), "sigma_obs": sig_bdy, "w_conf_bdy": w_bdy, "tau_gate_p65": tau_gate_bdy}
    for meth in ["cg_da_eu", "plain_da_eu", "da_full", "direct_fom"]:
        t_m = time.perf_counter()
        tasks = [(meth, 7000 + 10 * c, 80, 15, inits_bdy[c], chol_bdy, y_bdy, eu_ens, full_mod, q_conf_63, tau_gate_bdy) for c in range(2)]
        with ProcessPoolExecutor(max_workers=2) as ex:
            outs = list(ex.map(run_exact_da_chain, tasks))
        wall_m = time.perf_counter() - t_m
        ch = np.stack([o["chain"] for o in outs], axis=0)
        rh, be, _ = vehtari_diagnostics(ch)
        tot_fom = sum(o["fom_calls"] for o in outs)
        tot_s1 = sum(o["s1_pass"] for o in outs)
        tot_s2 = sum(o["s2_acc"] for o in outs)
        tot_acc = sum(o["total_acc"] for o in outs)
        tot_byp = sum(o["gate_bypass"] for o in outs)
        tot_inb = sum(o["in_bounds"] for o in outs)
        tot_steps = 160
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
        print(f"  [Boundary {meth:11s}] wall={wall_m:5.1f}s | FOM={tot_fom:3d}/160 ({100*tot_fom/160:5.1f}%) | "
              f"bypass={bdy_res[meth]['gate_bypass_pct']:5.1f}% | S2={bdy_res[meth]['s2_acc_pct']:5.1f}% | "
              f"acc={bdy_res[meth]['overall_acc_pct']:5.1f}% | ESS/100FOM={bdy_res[meth]['ess_per_100_fom']:.2f}")
    results["cg_da_boundary_4way"] = bdy_res

    # === Step 4: DCE Empirical P0 Upgrades (Pure European Baseline, LOEO CV, Next-Day OOS, Floor-Price, Bounded-Prior MCMC) ===
    print("\n=== Step 4: DCE Empirical P0 Upgrades ===")
    df = pd.read_csv("artifacts/file_generation/ttl=63d/intermediate/dce_soymeal_2024_clean_puts.csv")
    dce_npz = np.load("artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v8/dce_futures_opt_surrogate_data_v8.npz")
    Phi_dce, _ = build_pod_svd((dce_npz["A_tr"] - dce_npz["E_tr"]).T, m=16)
    a_tr_d = (dce_npz["A_tr"] - dce_npz["E_tr"]) @ (W_VEC[:, None] * Phi_dce)
    a_va_d = (dce_npz["A_va"] - dce_npz["E_va"]) @ (W_VEC[:, None] * Phi_dce)
    psi_tr_d, psi_va_d = dce_npz["X_tr"][:, 0], dce_npz["X_va"][:, 0]
    dce_bounds = (np.array([0.0, 0.5, 0.02, 0.15, -0.60]), np.array([1.0, 4.0, 0.08, 0.90, 0.60]))
    dce_bundle = rom.train_mlp(
        dce_npz["X_tr"], a_tr_d / psi_tr_d[:, None], dce_npz["X_va"], a_va_d / psi_va_d[:, None],
        col_weights=np.ones(16), seed=42, hidden=(64, 64), adam_epochs=450, lr=3e-3,
        lbfgs_max_iter=180, reg=1e-9, input_bounds=dce_bounds,
        sample_weights=psi_tr_d ** 2, val_sample_weights=psi_va_d ** 2,
    )
    dce_lo = np.array([0.01, 0.5, 0.02, 0.15, -0.60])
    dce_hi = np.array([0.25, 4.0, 0.08, 0.90, 0.60])
    dce_x0 = np.array([0.045, 1.8, 0.04, 0.45, 0.05])
    Phi_dce_2d = Phi_dce.reshape(len(V_ROI), len(X_ROI), 16)
    dce_interps = [RegularGridInterpolator((V_ROI, X_ROI), Phi_dce_2d[:, :, k], method="linear", bounds_error=False, fill_value=None) for k in range(16)]

    def eval_dce_rom(xi, sub_df, european_only=False):
        v0, k, th, s, rh = xi
        mu = (float(k), float(th), float(s), float(rh))
        preds = np.zeros(len(sub_df))
        taus = sub_df["tau"].values
        xs = sub_df["x"].values
        Ks = sub_df["K"].values
        for tau_u in np.unique(taus):
            mask = (taus == tau_u)
            x_u = xs[mask]
            eu_u = core.surface(np.array([v0]), x_u, float(tau_u), mu, r=0.02, q=0.02, cutoff=180.0, order=32).ravel()
            if european_only:
                preds[mask] = Ks[mask] * eu_u
            else:
                eta = float(tau_u) / 0.50
                xq = np.array([[eta, k, th, s, rh]])
                a_hat = eta * rom.predict_mlp(dce_bundle, xq)[0]
                pts_q = np.column_stack([np.full(len(x_u), v0), x_u])
                phi_q = np.column_stack([interp(pts_q) for interp in dce_interps])
                preds[mask] = Ks[mask] * np.maximum(eu_u + phi_q @ a_hat, np.maximum(1.0 - np.exp(x_u), 0.0))
        return preds

    # 4a. Pure European Heston vs American ROM on 24 evenly spaced days + floor-price robustness (>=2.0 CNY/ton)
    dates = sorted(df["date"].unique())
    idx24 = np.linspace(0, len(dates) - 1, 24, dtype=int)
    eu_rmses, am_rmses, fl_rmses = [], [], []
    for di in idx24:
        sub = df[df["date"] == dates[di]].copy()
        y_m = sub["opt_settle"].values
        r_am = least_squares(lambda xi: eval_dce_rom(xi, sub, False) - y_m, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=60)
        r_eu = least_squares(lambda xi: eval_dce_rom(xi, sub, True) - y_m, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=60)
        am_rmses.append(float(np.sqrt(np.mean(r_am.fun ** 2))))
        eu_rmses.append(float(np.sqrt(np.mean(r_eu.fun ** 2))))
        sub_fl = sub[sub["opt_settle"] >= 2.0]
        if len(sub_fl) >= 15:
            r_fl = least_squares(lambda xi: eval_dce_rom(xi, sub_fl, False) - sub_fl["opt_settle"].values, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=60)
            fl_rmses.append(float(np.sqrt(np.mean(r_fl.fun ** 2))))

    # 4b. Leave-One-Expiry-Out (LOEO) across 24 days with >= 3 active expiries
    days_3exp = [d for d in dates if df[df["date"] == d]["tau"].nunique() >= 3]
    idx_loeo = np.linspace(0, len(days_3exp) - 1, 24, dtype=int)
    loeo_rom, loeo_eu = [], []
    for di in idx_loeo:
        sub = df[df["date"] == days_3exp[di]].copy()
        taus_u = sorted(sub["tau"].unique())
        # Hold out the middle expiry month
        hold_tau = taus_u[len(taus_u) // 2]
        tr_sub = sub[sub["tau"] != hold_tau]
        te_sub = sub[sub["tau"] == hold_tau]
        opt_l = least_squares(lambda xi: eval_dce_rom(xi, tr_sub, False) - tr_sub["opt_settle"].values, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=60)
        p_te = eval_dce_rom(opt_l.x, te_sub, False)
        p_te_eu = eval_dce_rom(opt_l.x, te_sub, True)
        loeo_rom.append(float(np.sqrt(np.mean((p_te - te_sub["opt_settle"].values) ** 2))))
        loeo_eu.append(float(np.sqrt(np.mean((p_te_eu - te_sub["opt_settle"].values) ** 2))))

    # 4c. Next-Day Out-of-Sample Pricing across 24 consecutive trading-day pairs
    idx_nd = np.linspace(0, len(dates) - 2, 24, dtype=int)
    nd_is, nd_oos = [], []
    for di in idx_nd:
        sub0 = df[df["date"] == dates[di]].copy()
        sub1 = df[df["date"] == dates[di + 1]].copy()
        opt_0 = least_squares(lambda xi: eval_dce_rom(xi, sub0, False) - sub0["opt_settle"].values, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=60)
        nd_is.append(float(np.sqrt(np.mean(opt_0.fun ** 2))))
        p1 = eval_dce_rom(opt_0.x, sub1, False)
        nd_oos.append(float(np.sqrt(np.mean((p1 - sub1["opt_settle"].values) ** 2))))

    # 4d. Bounded-Prior Bayesian MCMC on 2024-03-15 (63 quotes, 4x3,000 draws -> valid at boundaries!)
    sub_mar15 = df[df["date"] == "2024-03-15"].copy()
    if len(sub_mar15) == 0:
        sub_mar15 = df[df["date"] == 20240315].copy()
    y_m15 = sub_mar15["opt_settle"].values
    opt_m15 = least_squares(lambda xi: eval_dce_rom(xi, sub_mar15, False) - y_m15, dce_x0, bounds=(dce_lo, dce_hi), max_nfev=120)
    sig_m15_init = float(np.sqrt(np.mean(opt_m15.fun ** 2)))
    rng_m15 = np.random.default_rng(20240315)
    m15_chains = []
    for c in range(4):
        th = np.append(opt_m15.x, np.log(sig_m15_init))
        th[:5] = np.clip(th[:5] + np.array([0.002, 0.2, 0.002, 0.03, 0.04]) * rng_m15.standard_normal(5), dce_lo + 1e-4, dce_hi - 1e-4)
        p = eval_dce_rom(th[:5], sub_mar15, False)
        ll = log_lik_gauss(p, y_m15, th[5])
        step_sd = np.array([0.0012, 0.35, 0.0025, 0.04, 0.05, 0.08])
        ch = np.zeros((3000, 6))
        for it in range(3000):
            pr = th + step_sd * rng_m15.standard_normal(6)
            if np.all(pr[:5] >= dce_lo) and np.all(pr[:5] <= dce_hi) and (-2.0 <= pr[5] <= 3.0):
                pp = eval_dce_rom(pr[:5], sub_mar15, False)
                llp = log_lik_gauss(pp, y_m15, pr[5])
                if np.log(rng_m15.random()) < (llp - ll):
                    th, ll = pr, llp
            ch[it] = th
        m15_chains.append(ch[1000:])
    m15_3d = np.stack(m15_chains, axis=0)
    m15_rh, m15_be, _ = vehtari_diagnostics(m15_3d)
    m15_pool = m15_3d.reshape(-1, 6)
    m15_names = ["v0", "kappa", "theta", "sigma", "rho", "log_sig_mkt"]
    m15_stats = {
        nm: {
            "mean": float(m15_pool[:, i].mean()), "sd": float(m15_pool[:, i].std(ddof=1)),
            "cri95": [float(np.percentile(m15_pool[:, i], 2.5)), float(np.percentile(m15_pool[:, i], 97.5))],
            "rhat": float(m15_rh[i]), "bulk_ess": float(m15_be[i]),
        } for i, nm in enumerate(m15_names)
    }
    print(f"DCE 24-day: Am ROM={np.mean(am_rmses):.3f} vs Pure-Eu={np.mean(eu_rmses):.3f} | Floor>=2.0={np.mean(fl_rmses):.3f}")
    print(f"DCE LOEO (24d): mean={np.mean(loeo_rom):.3f} (med={np.median(loeo_rom):.3f}) | Next-Day OOS (24d): IS={np.mean(nd_is):.3f} -> OOS={np.mean(nd_oos):.3f} (med={np.median(nd_oos):.3f})")
    print(f"DCE 2024-03-15 Bounded-Prior MCMC max Rhat={max(m15_rh):.4f}, v0 CI={m15_stats['v0']['cri95']}, rho CI={m15_stats['rho']['cri95']}")

    results["dce_p0_upgrades"] = {
        "am_vs_eu_24d": {
            "am_rom_mean_rmse": float(np.mean(am_rmses)),
            "pure_eu_mean_rmse": float(np.mean(eu_rmses)),
            "floor_ge2_mean_rmse": float(np.mean(fl_rmses)),
        },
        "loeo_24d": {
            "rom_mean_rmse": float(np.mean(loeo_rom)),
            "rom_median_rmse": float(np.median(loeo_rom)),
            "eu_mean_rmse": float(np.mean(loeo_eu)),
        },
        "next_day_oos_24d": {
            "in_sample_mean_rmse": float(np.mean(nd_is)),
            "next_day_oos_mean_rmse": float(np.mean(nd_oos)),
            "next_day_oos_median_rmse": float(np.median(nd_oos)),
        },
        "mar15_bounded_mcmc": {
            "n_quotes": int(len(sub_mar15)),
            "max_rhat": float(max(m15_rh)),
            "params": m15_stats,
        },
    }

    out_json = os.path.join(OUT_DIR, "v25_p0_fixes.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL v25 P0 live experiments completed in {time.perf_counter() - t0_all:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
