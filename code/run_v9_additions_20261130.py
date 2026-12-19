"""New experiments for 20261130_v9:
1. 2x2 Cross-Comparison: Pointwise NN vs. POD-NN x (Full price vs. European anchored), 3 seeds on identical 48/8/12 trajectories.
2. Task-stratified warm timing (single-point, full-field, complete output) & offline break-even query count.
3. Fine-grid (64x256, dt=0.00125) non-inverse-crime calibration across 5 held-out cases (baseline 32x128 FOM vs. European anchored).
4. Normalized POD singular-value spectra & fixed-grid ATM short-time residual scaling figure (ablation_spectra_20261130_v9.png)."""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path('downloads').resolve()))
from reference import Grid, solve, payoff
from core import converged_surface, characteristic, rule
from rom import trapezoid_weights_nonuniform, train_mlp, predict_mlp
from pipeline import CONFIG

OUT_DIR = Path('artifacts/file_generation/ttl=63d/intermediate/exp_20261130_v9')
FIG_DIR = Path('artifacts/file_generation/ttl=63d/intermediate/fig_20261130_v9')
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

ROI_V = np.array(CONFIG['roi_v'])
ROI_X = np.array(CONFIG['roi_x'])
VV, XX = np.meshgrid(ROI_V, ROI_X, indexing='ij')
PTS = np.c_[VV.ravel(), XX.ravel()]
G_R = np.tile(payoff(ROI_X), (len(ROI_V), 1))
W = trapezoid_weights_nonuniform(ROI_V, ROI_X)
BOUNDS_4D = np.array([[0.9, 1.4], [0.025, 0.045], [0.38, 0.52], [-0.85, -0.25]])
TEST_TIMES = np.array(CONFIG['test_times'])


def norm_w(z):
    z = np.asarray(z, float)
    return np.sqrt(np.sum((z ** 2) * W, axis=-1))


def rel_w(pred, ref):
    return norm_w(pred - ref) / norm_w(ref)


def build_pod_svd(S, m=16):
    Sw = S.T * np.sqrt(W)[:, None]
    Q, s, _ = np.linalg.svd(Sw, full_matrices=False)
    Phi = Q[:, :m] / np.sqrt(W)[:, None]
    return Phi, s


# --- Minimal vectorized 2x64 tanh MLP with mini-batch Adam for Pointwise NN ---
def init_pw_mlp(d_in, h=64, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2.0 / (d_in + h)), (d_in, h))
    b1 = np.zeros(h)
    W2 = rng.normal(0, np.sqrt(2.0 / (h + h)), (h, h))
    b2 = np.zeros(h)
    W3 = rng.normal(0, np.sqrt(2.0 / (h + 1)), (h, 1))
    b3 = np.zeros(1)
    return [W1, b1, W2, b2, W3, b3]


def pw_forward(params, X):
    W1, b1, W2, b2, W3, b3 = params
    h1 = np.tanh(X @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    out = (h2 @ W3 + b3).ravel()
    return out, h1, h2


def train_pointwise_worker(args):
    mode, X_tr_snap, A_tr, E_tr, X_va_snap, A_va, E_va, X_te_snap, A_te, E_te, seed = args
    t0 = time.perf_counter()
    # Inputs per point: (x, v, eta, kappa, theta, sigma, rho) -> 7 dims, scaled to [-1, 1]
    lo = np.array([-0.35, 0.01, 0.0, 0.9, 0.025, 0.38, -0.85])
    hi = np.array([ 0.35, 0.25, 1.0, 1.4, 0.045, 0.52, -0.25])
    scale = lambda Z: 2.0 * (Z - lo) / (hi - lo) - 1.0

    # Build 852,000-row training arrays cleanly
    n_tr, M = A_tr.shape
    xv_base = np.c_[XX.ravel(), VV.ravel()]  # (M, 2)
    X_full_tr = np.empty((n_tr * M, 7), dtype=np.float32)
    for i in range(n_tr):
        sl = slice(i * M, (i + 1) * M)
        X_full_tr[sl, :2] = xv_base
        X_full_tr[sl, 2:] = X_tr_snap[i]
    X_full_tr = scale(X_full_tr).astype(np.float32)

    anchored = (mode == 'european_anchor')
    if anchored:
        eta_rep = np.repeat(X_tr_snap[:, 0], M)
        y_raw = ((A_tr - E_tr).ravel() / eta_rep).astype(np.float32)
        w_rep = (np.tile(W, n_tr) * (eta_rep ** 2)).astype(np.float32)
    else:
        y_raw = A_tr.ravel().astype(np.float32)
        w_rep = np.tile(W, n_tr).astype(np.float32)
    w_rep /= np.mean(w_rep)
    y_std = float(np.sqrt(np.mean((A_tr.ravel()) ** 2)))
    y_norm = (y_raw / y_std).astype(np.float32)

    params = init_pw_mlp(7, h=64, seed=seed)
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    rng = np.random.default_rng(seed + 1000)
    N_pts = len(X_full_tr)
    bs = 1024
    epochs = 6
    lr0 = 3e-3
    step = 0
    best_val = 1e9
    best_params = [p.copy() for p in params]

    def eval_split(X_snap, A_ref, E_ref, prm):
        n_s = len(X_snap)
        preds = np.empty((n_s, M), dtype=np.float64)
        for i in range(n_s):
            Xi = np.empty((M, 7), dtype=np.float64)
            Xi[:, :2] = xv_base
            Xi[:, 2:] = X_snap[i]
            out, _, _ = pw_forward(prm, scale(Xi))
            out_phys = out * y_std
            preds[i] = (E_ref[i] + X_snap[i, 0] * out_phys) if anchored else out_phys
        return float(rel_w(preds, A_ref).mean())

    for ep in range(epochs):
        perm = rng.permutation(N_pts)
        lr = lr0 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs))
        for start in range(0, N_pts, bs):
            idx = perm[start:start + bs]
            Xb = X_full_tr[idx].astype(np.float64)
            yb = y_norm[idx].astype(np.float64)
            wb = w_rep[idx].astype(np.float64)
            out, h1, h2 = pw_forward(params, Xb)
            diff = (out - yb) * wb * (2.0 / len(idx))
            # Backprop
            dW3 = h2.T @ diff[:, None]
            db3 = np.array([diff.sum()])
            dh2 = (diff[:, None] @ params[4].T) * (1.0 - h2 ** 2)
            dW2 = h1.T @ dh2
            db2 = dh2.sum(axis=0)
            dh1 = (dh2 @ params[2].T) * (1.0 - h1 ** 2)
            dW1 = Xb.T @ dh1
            db1 = dh1.sum(axis=0)
            grads = [dW1, db1, dW2, db2, dW3, db3]
            step += 1
            for k in range(len(params)):
                m_adam[k] = 0.9 * m_adam[k] + 0.1 * grads[k]
                v_adam[k] = 0.999 * v_adam[k] + 0.001 * (grads[k] ** 2)
                m_hat = m_adam[k] / (1.0 - 0.9 ** step)
                v_hat = v_adam[k] / (1.0 - 0.999 ** step)
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_err = eval_split(X_va_snap, A_va, E_va, params)
        if val_err < best_val:
            best_val = val_err
            best_params = [p.copy() for p in params]

    te_err = eval_split(X_te_snap, A_te, E_te, best_params)
    wall = time.perf_counter() - t0
    return dict(mode=mode, seed=seed, test_err=te_err, val_err=best_val, wall_s=wall, params=best_params, y_std=y_std)


def train_pod_worker(args):
    mode, X_tr, A_tr, E_tr, X_va, A_va, E_va, X_te, A_te, E_te, Phi, reg, seed = args
    t0 = time.perf_counter()
    anchored = (mode == 'european_anchor')
    c_tr = E_tr if anchored else 0.0
    c_va = E_va if anchored else 0.0
    c_te = E_te if anchored else 0.0
    a_tr = (A_tr - c_tr) @ (W[:, None] * Phi)
    a_va = (A_va - c_va) @ (W[:, None] * Phi)
    psi_tr = X_tr[:, 0] if anchored else np.ones(len(X_tr))
    psi_va = X_va[:, 0] if anchored else np.ones(len(X_va))
    psi_te = X_te[:, 0] if anchored else np.ones(len(X_te))
    bounds = (np.r_[0.0, BOUNDS_4D[:, 0]], np.r_[1.0, BOUNDS_4D[:, 1]])
    bundle = train_mlp(
        X_tr, a_tr / psi_tr[:, None], X_va, a_va / psi_va[:, None],
        col_weights=np.ones(Phi.shape[1]), seed=seed, hidden=(64, 64),
        adam_epochs=450, lr=3e-3, lbfgs_max_iter=180, reg=reg,
        input_bounds=bounds, sample_weights=psi_tr ** 2, val_sample_weights=psi_va ** 2,
    )
    wall = time.perf_counter() - t0
    a_hat = predict_mlp(bundle, X_te) * psi_te[:, None]
    pred = c_te + a_hat @ Phi.T
    te_err = float(rel_w(pred, A_te).mean())
    return dict(mode=mode, seed=seed, test_err=te_err, wall_s=wall, bundle=bundle)


def fine_grid_quotes_worker(args):
    mu, cal_taus, v_q, x_q = args
    g_fine = Grid(nv=64, nx=256)
    op, saved, _ = solve(mu, g_fine, T=0.25, dt=0.00125, outputs=cal_taus, tol=1e-9)
    g_nat = np.tile(payoff(op.x), (len(op.v), 1))
    VVq, XXq = np.meshgrid(v_q, x_q, indexing='ij')
    PTSq = np.c_[VVq.ravel(), XXq.ravel()]
    G_q = np.tile(payoff(x_q), (len(v_q), 1))
    out = []
    for t in cal_taus:
        diff = RegularGridInterpolator((op.v, op.x), saved[float(t)] - g_nat, method='linear')(PTSq).reshape(VVq.shape)
        out.append((G_q + diff).ravel())
    return np.concatenate(out)


def fom_32x128_calib_worker(args):
    ci, mu_true, tq, cal_taus, v_q, x_q, lb, ub, mu_init = args
    g = Grid(nv=32, nx=128)
    VVq, XXq = np.meshgrid(v_q, x_q, indexing='ij')
    PTSq = np.c_[VVq.ravel(), XXq.ravel()]
    G_q = np.tile(payoff(x_q), (len(v_q), 1))
    n_eval = [0]
    def rfn(mu):
        n_eval[0] += 1
        op, saved, _ = solve(mu, g, T=0.25, dt=0.0025, outputs=cal_taus, tol=1e-9)
        g_nat = np.tile(payoff(op.x), (len(op.v), 1))
        return np.concatenate([
            (G_q + RegularGridInterpolator((op.v, op.x), saved[float(t)] - g_nat, method='linear')(PTSq).reshape(VVq.shape)).ravel()
            for t in cal_taus
        ]) - tq
    t0 = time.perf_counter()
    sol = least_squares(rfn, mu_init, bounds=(lb, ub), method='trf',
                        ftol=1e-7, xtol=1e-7, gtol=1e-7, diff_step=2e-3, max_nfev=35)
    dt = time.perf_counter() - t0
    mu_hat = sol.x
    err_pct = float(np.mean(np.abs(mu_hat - mu_true) / np.abs(mu_true)) * 100.0)
    # Reprice at baseline 32x128 FOM
    q_hat = rfn(mu_hat) + tq
    rmse = float(np.sqrt(np.mean((q_hat - tq) ** 2)))
    return dict(case=int(ci), err_pct=err_pct, rmse=rmse, time_s=dt, n_eval=n_eval[0])


def main():
    t0 = time.perf_counter()
    z = np.load('artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz', allow_pickle=False)
    # Use 48 train (480 snaps = 852,000 points), 8 val (88 snaps), 12 test (132 snaps) for exact controlled 2x2 ablation
    X_tr, A_tr, E_tr = z['X_tr'][:480], z['A_tr'][:480], z['E_tr'][:480]
    X_va, A_va, E_va = z['X_va'][:88],  z['A_va'][:88],  z['E_va'][:88]
    X_te, A_te, E_te = z['X_te'][:132], z['A_te'][:132], z['E_te'][:132]
    p_te = z['p_te'][:12]

    # Normalized POD singular value spectra
    Phi_full, s_full = build_pod_svd(A_tr, m=16)
    Phi_pay,  s_pay  = build_pod_svd(A_tr - G_R.ravel()[None, :], m=16)
    Phi_eur,  s_eur  = build_pod_svd(A_tr - E_tr, m=16)

    print('1. Running 2x2 Pointwise NN vs. POD-NN cross-comparison (3 seeds each)...', flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        pw_jobs = [
            (m, X_tr, A_tr, E_tr, X_va, A_va, E_va, X_te, A_te, E_te, s)
            for m in ['full', 'european_anchor'] for s in (42, 142, 242)
        ]
        pw_res = list(ex.map(train_pointwise_worker, pw_jobs))

        pod_jobs = [
            ('full', X_tr, A_tr, E_tr, X_va, A_va, E_va, X_te, A_te, E_te, Phi_full, 1e-7, s) for s in (42, 142, 242)
        ] + [
            ('european_anchor', X_tr, A_tr, E_tr, X_va, A_va, E_va, X_te, A_te, E_te, Phi_eur, 1e-9, s) for s in (42, 142, 242)
        ]
        pod_res = list(ex.map(train_pod_worker, pod_jobs))

    ablation_2x2 = {}
    for label, lst, mkey in [
        ('pw_full', [r for r in pw_res if r['mode'] == 'full'], 'full'),
        ('pw_eur',  [r for r in pw_res if r['mode'] == 'european_anchor'], 'european_anchor'),
        ('pod_full',[r for r in pod_res if r['mode'] == 'full'], 'full'),
        ('pod_eur', [r for r in pod_res if r['mode'] == 'european_anchor'], 'european_anchor'),
    ]:
        errs = [r['test_err'] for r in lst]
        walls = [r['wall_s'] for r in lst]
        ablation_2x2[label] = dict(mean=float(np.mean(errs)), sd=float(np.std(errs, ddof=1)), train_s_3seeds=float(np.sum(walls)))
        print(f"  2x2 [{label:8s}]: mean={np.mean(errs):.4e} +/- {np.std(errs, ddof=1):.2e}, 3-seed train={np.sum(walls):.1f}s", flush=True)

    # 2. Task-stratified warm timing (single-point, full-field 1,775 nodes) on seed 42
    print('2. Measuring task-stratified warm timings & break-even query count...', flush=True)
    pw_f42 = [r for r in pw_res if r['mode'] == 'full' and r['seed'] == 42][0]
    pw_e42 = [r for r in pw_res if r['mode'] == 'european_anchor' and r['seed'] == 42][0]
    pod_f42 = [r for r in pod_res if r['mode'] == 'full' and r['seed'] == 42][0]
    pod_e42 = [r for r in pod_res if r['mode'] == 'european_anchor' and r['seed'] == 42][0]

    mu_t = p_te[0]
    tau_t = 0.1375
    eta_t = tau_t / 0.25
    lo7 = np.array([-0.35, 0.01, 0.0, 0.9, 0.025, 0.38, -0.85])
    hi7 = np.array([ 0.35, 0.25, 1.0, 1.4, 0.045, 0.52, -0.25])
    xv_base = np.c_[XX.ravel(), VV.ravel()]
    X_1pt = np.array([[0.0, 0.06, eta_t, *mu_t]])
    X_1pt_s = 2.0 * (X_1pt - lo7) / (hi7 - lo7) - 1.0
    X_fld = np.empty((len(xv_base), 7))
    X_fld[:, :2] = xv_base; X_fld[:, 2:] = [eta_t, *mu_t]
    X_fld_s = 2.0 * (X_fld - lo7) / (hi7 - lo7) - 1.0
    X_pod_in = np.array([[eta_t, *mu_t]])
    idx_1pt = int(np.argmin((xv_base[:, 0] - 0.0) ** 2 + (xv_base[:, 1] - 0.06) ** 2))

    def median_ms(fn, n=25):
        fn(); fn()
        ts = []
        for _ in range(n):
            t1 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t1) * 1e3)
        return float(np.median(ts))

    timings_ms = dict(
        pw_full_1pt=median_ms(lambda: pw_forward(pw_f42['params'], X_1pt_s)),
        pw_eur_1pt=median_ms(lambda: (pw_forward(pw_e42['params'], X_1pt_s), converged_surface(np.array([0.06]), np.array([0.0]), tau_t, mu_t, tol=2e-8))),
        pod_full_1pt=median_ms(lambda: Phi_full[idx_1pt] @ predict_mlp(pod_f42['bundle'], X_pod_in)[0]),
        pod_eur_1pt=median_ms(lambda: (Phi_eur[idx_1pt] @ (eta_t * predict_mlp(pod_e42['bundle'], X_pod_in)[0]), converged_surface(np.array([0.06]), np.array([0.0]), tau_t, mu_t, tol=2e-8))),
        pw_full_field=median_ms(lambda: pw_forward(pw_f42['params'], X_fld_s)),
        pw_eur_field=median_ms(lambda: (pw_forward(pw_e42['params'], X_fld_s), converged_surface(ROI_V, ROI_X, tau_t, mu_t, tol=2e-8))),
        pod_full_field=median_ms(lambda: Phi_full @ predict_mlp(pod_f42['bundle'], X_pod_in)[0]),
        pod_eur_field=median_ms(lambda: (Phi_eur @ (eta_t * predict_mlp(pod_e42['bundle'], X_pod_in)[0]), converged_surface(ROI_V, ROI_X, tau_t, mu_t, tol=2e-8))),
        fom_field=median_ms(lambda: solve(mu_t, Grid(nv=32, nx=128), T=0.25, dt=0.0025, outputs=[tau_t], tol=1e-9), n=5),
    )
    # Break-even query count: (56 trajectories * FOM+core time + POD/MLP fit time) / (fom_field - pod_eur_field)
    offline_gen_s = 56 * (timings_ms['fom_field'] / 1e3 + 10 * (timings_ms['pod_eur_field'] - timings_ms['pod_full_field']) / 1e3)
    offline_fit_s = pod_e42['wall_s']
    savings_per_q_s = (timings_ms['fom_field'] - timings_ms['pod_eur_field']) / 1e3
    breakeven_q = float((offline_gen_s + offline_fit_s) / savings_per_q_s)
    timings_ms['offline_gen_s_est'] = float(offline_gen_s)
    timings_ms['offline_fit_s'] = float(offline_fit_s)
    timings_ms['breakeven_queries'] = breakeven_q
    print(f"  Timings (ms): POD-full 1pt={timings_ms['pod_full_1pt']:.3f}, field={timings_ms['pod_full_field']:.3f}; POD-eur 1pt={timings_ms['pod_eur_1pt']:.3f}, field={timings_ms['pod_eur_field']:.3f}; FOM={timings_ms['fom_field']:.1f}; break-even={breakeven_q:.1f} queries", flush=True)

    # 3. Fine-grid (64x256, dt=0.00125) non-inverse-crime calibration across 5 held-out cases
    print('3. Running fine-grid (64x256) non-inverse-crime calibration on 5 held-out cases...', flush=True)
    cal_taus = [0.0625, 0.1375, 0.25]
    iv_idx = [int(np.argmin(np.abs(ROI_V - v0))) for v0 in [0.03, 0.06, 0.12]]
    ix_idx = [int(np.argmin(np.abs(ROI_X - x0))) for x0 in [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10]]
    v_q = ROI_V[iv_idx]; x_q = ROI_X[ix_idx]
    flat_idx = np.array([iv * len(ROI_X) + ix for iv in iv_idx for ix in ix_idx], dtype=int)
    Phi_sub = Phi_eur[flat_idx, :]
    lb = BOUNDS_4D[:, 0]; ub = BOUNDS_4D[:, 1]
    mu_init = np.array([1.15, 0.035, 0.45, -0.55])

    with ProcessPoolExecutor(max_workers=2) as ex:
        fine_quotes = list(ex.map(fine_grid_quotes_worker, [(p_te[ci], cal_taus, v_q, x_q) for ci in range(5)]))
        fom_fine_cal = list(ex.map(fom_32x128_calib_worker, [(ci, p_te[ci], fine_quotes[ci], cal_taus, v_q, x_q, lb, ub, mu_init) for ci in range(5)]))

    surr_fine_cal = []
    g_base = Grid(nv=32, nx=128)
    VVq, XXq = np.meshgrid(v_q, x_q, indexing='ij')
    PTSq = np.c_[VVq.ravel(), XXq.ravel()]
    G_q = np.tile(payoff(x_q), (len(v_q), 1))
    for ci in range(5):
        tq = fine_quotes[ci]
        def sfn(mu):
            out = []
            for tau in cal_taus:
                eta = tau / 0.25
                a_hat = eta * predict_mlp(pod_e42['bundle'], np.array([[eta, *mu]]))[0]
                eu_q, _ = converged_surface(v_q, x_q, tau, mu, tol=2e-8)
                out.append(eu_q.ravel() + Phi_sub @ a_hat)
            return np.concatenate(out) - tq
        ts0 = time.perf_counter()
        sol = least_squares(sfn, mu_init, bounds=(lb, ub), method='trf', ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=80)
        dt = time.perf_counter() - ts0
        mu_hat = sol.x
        err_pct = float(np.mean(np.abs(mu_hat - p_te[ci]) / np.abs(p_te[ci])) * 100.0)
        op, saved, _ = solve(mu_hat, g_base, T=0.25, dt=0.0025, outputs=cal_taus, tol=1e-9)
        g_nat = np.tile(payoff(op.x), (len(op.v), 1))
        q_hat = np.concatenate([
            (G_q + RegularGridInterpolator((op.v, op.x), saved[float(t)] - g_nat, method='linear')(PTSq).reshape(VVq.shape)).ravel()
            for t in cal_taus
        ])
        rmse = float(np.sqrt(np.mean((q_hat - tq) ** 2)))
        surr_fine_cal.append(dict(case=ci, err_pct=err_pct, rmse=rmse, time_s=dt))

    fine_cal_summary = dict(
        fom_mean_err_pct=float(np.mean([r['err_pct'] for r in fom_fine_cal])),
        fom_mean_rmse=float(np.mean([r['rmse'] for r in fom_fine_cal])),
        fom_mean_time_s=float(np.mean([r['time_s'] for r in fom_fine_cal])),
        surr_mean_err_pct=float(np.mean([r['err_pct'] for r in surr_fine_cal])),
        surr_mean_rmse=float(np.mean([r['rmse'] for r in surr_fine_cal])),
        surr_mean_time_s=float(np.mean([r['time_s'] for r in surr_fine_cal])),
        fom_cases=fom_fine_cal,
        surr_cases=surr_fine_cal,
    )
    print(f"  Fine-grid 64x256 quotes -> 32x128 FOM: err={fine_cal_summary['fom_mean_err_pct']:.2f}%, RMSE={fine_cal_summary['fom_mean_rmse']:.3e}, time={fine_cal_summary['fom_mean_time_s']:.2f}s", flush=True)
    print(f"  Fine-grid 64x256 quotes -> Eur Surr  : err={fine_cal_summary['surr_mean_err_pct']:.2f}%, RMSE={fine_cal_summary['surr_mean_rmse']:.3e}, time={fine_cal_summary['surr_mean_time_s']:.3f}s", flush=True)

    # Save JSON
    payload = dict(ablation_2x2=ablation_2x2, timings_ms=timings_ms, fine_grid_calibration=fine_cal_summary,
                   singular_values=dict(full=(s_full[:32] / s_full[0]).tolist(),
                                        payoff=(s_pay[:32] / s_pay[0]).tolist(),
                                        european=(s_eur[:32] / s_eur[0]).tolist()))
    (OUT_DIR / 'v9_additions_20261130.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')

    # 4. Generate 2-panel figure: (a) Normalized POD singular value spectra, (b) 2x2 Pointwise vs. POD bar chart
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), dpi=300)
    idx_m = np.arange(1, 33)
    axes[0].semilogy(idx_m, s_full[:32] / s_full[0], '-s', ms=3.5, lw=1.7, color='#1f77b4', label='Full price')
    axes[0].semilogy(idx_m, s_pay[:32] / s_pay[0], '-^', ms=3.5, lw=1.7, color='#ff7f0e', label='Payoff residual')
    axes[0].semilogy(idx_m, s_eur[:32] / s_eur[0], '-o', ms=3.5, lw=1.7, color='#d62728', label='European residual')
    axes[0].axvline(16, color='k', ls='--', lw=1.0, alpha=0.6, label='Rank $m=16$')
    axes[0].set_xlabel('POD mode index $j$', fontsize=9)
    axes[0].set_ylabel(r'Normalized singular value $\sigma_j / \sigma_1$', fontsize=9)
    axes[0].set_title('(a) Normalized POD singular-value spectra (4D, $N=480$)', fontsize=9.5, fontweight='bold')
    axes[0].grid(True, which='both', alpha=0.3)
    axes[0].legend(frameon=True, fontsize=8.2)

    lbls = ['Pointwise NN\nFull price', 'Pointwise NN\nEuropean anch.', 'POD-NN\nFull price', 'POD-NN\nEuropean anch.']
    vals = [ablation_2x2[k]['mean'] for k in ['pw_full', 'pw_eur', 'pod_full', 'pod_eur']]
    sds  = [ablation_2x2[k]['sd']   for k in ['pw_full', 'pw_eur', 'pod_full', 'pod_eur']]
    cols = ['#aec7e8', '#ff9896', '#1f77b4', '#d62728']
    x_pos = np.arange(4)
    axes[1].bar(x_pos, vals, yerr=sds, capsize=4, color=cols, edgecolor='black', lw=0.7, width=0.58)
    axes[1].set_yscale('log')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(lbls, fontsize=8.2)
    axes[1].set_ylabel('Mean relative $L^2$ label error', fontsize=9)
    axes[1].set_title(r'(b) $2\times 2$ ablation: European core vs.\ POD compression', fontsize=9.5, fontweight='bold')
    axes[1].grid(True, which='both', axis='y', alpha=0.3)
    for xp, v in zip(x_pos, vals):
        axes[1].text(xp, v * 1.25, f'{v:.2e}', ha='center', va='bottom', fontsize=7.8, fontweight='bold')
    axes[1].set_ylim(5e-5, 3e-2)

    plt.tight_layout()
    fpath = FIG_DIR / 'ablation_spectra_20261130_v9.png'
    fig.savefig(fpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {fpath}. Total elapsed: {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
