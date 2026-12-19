"""Expanded 1-year (T = 1.0) 4D Heston benchmark:
96 train (960 snaps) / 16 val (176 snaps) / 48 test (528 snaps) / 8 extrap (88 snaps) = 168 trajectories (1,752 snapshots)."""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import qmc

sys.path.insert(0, str(Path('downloads').resolve()))
from reference import Grid, solve, payoff
from core import characteristic, rule
from rom import trapezoid_weights_nonuniform, train_mlp, predict_mlp
from pipeline import CONFIG

OUT_DIR = Path('artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6')
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROI_V = np.array(CONFIG['roi_v'])
ROI_X = np.array(CONFIG['roi_x'])
VV, XX = np.meshgrid(ROI_V, ROI_X, indexing='ij')
PTS = np.c_[VV.ravel(), XX.ravel()]
G_R = np.tile(payoff(ROI_X), (len(ROI_V), 1))
W = trapezoid_weights_nonuniform(ROI_V, ROI_X)
BOUNDS_4D = np.array([[0.9, 1.4], [0.025, 0.045], [0.38, 0.52], [-0.85, -0.25]])


def norm_w(z):
    z = np.asarray(z, float)
    return np.sqrt(np.sum((z ** 2) * W, axis=-1))


def rel_w(pred, ref):
    return norm_w(pred - ref) / norm_w(ref)


def european_surface_1yr(v, x, t, mu, r=0.04, q=0.0, tol=2e-8):
    if t <= 0.0:
        return np.tile(payoff(x), (len(v), 1))
    def eval_surf(cutoff, order):
        u, w = rule(float(cutoff), int(order), panel=15.0)
        E = np.exp(1j * np.outer(u, np.array(x))) / (1j * u[:, None] * np.pi)
        ps = []
        for j in (1, 2):
            C, D = characteristic(u, t, mu, r, q, j)
            ps.append(0.5 + np.real((w[None, :] * np.exp(C[None, :] + v[:, None] * D[None, :])) @ E))
        return np.exp(-r * t) * (1.0 - ps[1]) - np.exp(x - q * t)[None, :] * (1.0 - ps[0])

    prev = eval_surf(60.0, 24)
    cutoff = 120.0
    while cutoff <= 1920.0:
        low = eval_surf(cutoff, 24)
        high = eval_surf(cutoff, 48)
        eo = float(np.max(np.abs(high - low)))
        et = float(np.max(np.abs(high - prev)))
        if eo <= tol and et <= tol:
            return np.maximum(high, 0.0)
        prev = high
        cutoff *= 2.0
    raise RuntimeError(f'1yr Fourier convergence failed at t={t}, mu={mu}, eo={eo}, et={et}')


def solve_one_traj_1yr(args):
    mu, times = args
    g = Grid(nv=32, nx=128)
    op, saved, _ = solve(mu, g, T=1.0, dt=0.005, outputs=times, tol=1e-9)
    g_native = np.tile(payoff(op.x), (len(op.v), 1))
    A_list, E_list = [], []
    for t in times:
        t = float(t)
        if t == 0.0:
            a = G_R.copy()
        else:
            diff_interp = RegularGridInterpolator(
                (op.v, op.x), saved[t] - g_native, method='linear'
            )(PTS).reshape(VV.shape)
            a = G_R + diff_interp
        e = european_surface_1yr(ROI_V, ROI_X, t, mu, tol=2e-8)
        A_list.append(a)
        E_list.append(e)
    return np.array(A_list), np.array(E_list)


def build_pod_svd(S, m=16):
    Sw = S.T * np.sqrt(W)[:, None]
    Q, s, _ = np.linalg.svd(Sw, full_matrices=False)
    Phi = Q[:, :m] / np.sqrt(W)[:, None]
    return Phi, s


def train_seed_worker(args):
    X_tr, b_tr, X_va, b_va, seed, reg, bounds, psi_tr, psi_va, m = args
    return train_mlp(
        X_tr, b_tr, X_va, b_va,
        col_weights=np.ones(m),
        seed=seed, hidden=(64, 64),
        adam_epochs=450, lr=3e-3, lbfgs_max_iter=180,
        reg=reg, input_bounds=bounds,
        sample_weights=psi_tr ** 2,
        val_sample_weights=psi_va ** 2,
    )


def fit_and_eval(name, X_tr, A_tr, E_tr, X_va, A_va, E_va, X_te, A_te, E_te, X_ex, A_ex, E_ex, Phi, reg, ex_pool, seeds=(42, 142, 242)):
    if name == 'full':
        c_tr, c_va, c_te, c_ex = 0.0, 0.0, 0.0, 0.0
        anchored = False
    elif name.startswith('payoff'):
        g_row = G_R.ravel()[None, :]
        c_tr, c_va, c_te, c_ex = g_row, g_row, g_row, g_row
        anchored = name.endswith('_anchor')
    else:
        c_tr, c_va, c_te, c_ex = E_tr, E_va, E_te, E_ex
        anchored = name.endswith('_anchor')

    a_tr = (A_tr - c_tr) @ (W[:, None] * Phi)
    a_va = (A_va - c_va) @ (W[:, None] * Phi)
    a_te = (A_te - c_te) @ (W[:, None] * Phi)
    psi_tr = X_tr[:, 0] if anchored else np.ones(len(X_tr))
    psi_va = X_va[:, 0] if anchored else np.ones(len(X_va))
    psi_te = X_te[:, 0] if anchored else np.ones(len(X_te))
    psi_ex = X_ex[:, 0] if anchored else np.ones(len(X_ex))
    b_tr = a_tr / psi_tr[:, None]
    b_va = a_va / psi_va[:, None]

    bounds = (np.r_[0.0, BOUNDS_4D[:, 0]], np.r_[1.0, BOUNDS_4D[:, 1]])
    e_perp = (A_te - c_te) - a_te @ Phi.T
    P_i = norm_w(e_perp) / norm_w(A_te)
    tail_rms = float(np.sqrt(np.mean(P_i ** 2)))

    jobs = [(X_tr, b_tr, X_va, b_va, s, reg, bounds, psi_tr, psi_va, Phi.shape[1]) for s in seeds]
    bundles = list(ex_pool.map(train_seed_worker, jobs))

    seed_raw_means, seed_proj_means, seed_ext_means = [], [], []
    all_raw_errs, R_list, E_list, all_preds_te = [], [], [], []
    lower_te = np.maximum(G_R.ravel()[None, :], E_te)

    for bundle in bundles:
        b_hat_te = predict_mlp(bundle, X_te)
        a_hat_te = b_hat_te * psi_te[:, None]
        pred_te = c_te + a_hat_te @ Phi.T
        pred_te_proj = np.clip(pred_te, lower_te, 1.0)

        b_hat_ex = predict_mlp(bundle, X_ex)
        a_hat_ex = b_hat_ex * psi_ex[:, None]
        pred_ex = c_ex + a_hat_ex @ Phi.T

        errs = rel_w(pred_te, A_te)
        seed_raw_means.append(float(errs.mean()))
        seed_proj_means.append(float(rel_w(pred_te_proj, A_te).mean()))
        seed_ext_means.append(float(rel_w(pred_ex, A_ex).mean()))
        all_raw_errs.append(errs)
        all_preds_te.append(pred_te)

        R_i = np.linalg.norm(a_hat_te - a_te, axis=1) / norm_w(A_te)
        R_list.append(R_i)
        E_list.append(errs)

    pooled = np.concatenate(all_raw_errs)
    R_all = np.concatenate(R_list)
    E_all = np.concatenate(E_list)
    all_preds_te = np.array(all_preds_te)

    res = dict(
        name=name, reg=reg,
        test_raw_mean=float(np.mean(seed_raw_means)),
        test_raw_sd=float(np.std(seed_raw_means, ddof=1)),
        test_proj_mean=float(np.mean(seed_proj_means)),
        extrap_raw_mean=float(np.mean(seed_ext_means)),
        p90=float(np.percentile(pooled, 90)),
        max_err=float(np.max(pooled)),
        tail_rms=tail_rms,
        reg_rms=float(np.sqrt(np.mean(R_all ** 2))),
        reg_share=float(np.sum(R_all ** 2) / np.sum(E_all ** 2)),
    )
    if name == 'european_anchor':
        y_true = A_te - E_te
        y_pred = all_preds_te - E_te[None, :, :]
        num_sq = np.sum((y_pred - y_true[None, :, :]) ** 2 * W[None, None, :])
        den_y_sq = 3.0 * np.sum((y_true ** 2) * W[None, :])
        den_a_sq = 3.0 * np.sum((A_te ** 2) * W[None, :])
        res['premium_global'] = float(np.sqrt(num_sq / den_y_sq))
        res['price_global'] = float(np.sqrt(num_sq / den_a_sq))
        res['q_y'] = float(np.sqrt(den_y_sq / den_a_sq))
        res['premium_mean'] = float(np.mean(norm_w(y_pred - y_true[None, :, :]) / norm_w(y_true)[None, :]))
    return res


def main():
    t0 = time.perf_counter()
    def lhs(n, bounds, seed):
        return qmc.scale(qmc.LatinHypercube(len(bounds), seed=seed).random(n), bounds[:, 0], bounds[:, 1])

    p_tr = lhs(96, BOUNDS_4D, 20261201)
    p_va = lhs(16, BOUNDS_4D, 20261202)
    p_te = lhs(48, BOUNDS_4D, 20261203)
    p_ex = np.array([
        [1.50, 0.0348, 0.44, -0.55], [0.80, 0.0348, 0.44, -0.55],
        [1.15, 0.050, 0.44, -0.55],  [1.15, 0.021, 0.44, -0.55],
        [1.15, 0.0348, 0.55, -0.55], [1.15, 0.0348, 0.35, -0.55],
        [1.15, 0.0348, 0.44, -0.15], [1.15, 0.0348, 0.44, -0.92],
    ])
    train_times = np.linspace(0.1, 1.0, 10)
    test_times = np.r_[np.arange(0.05, 1.0, 0.1), 1.0]  # 11 maturities

    print('Generating 168 1-year 4D trajectories (96 train, 16 val, 48 test, 8 extrap = 1,752 snaps)...', flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        tr_res = list(ex.map(solve_one_traj_1yr, [(mu, train_times) for mu in p_tr]))
        va_res = list(ex.map(solve_one_traj_1yr, [(mu, test_times) for mu in p_va]))
        te_res = list(ex.map(solve_one_traj_1yr, [(mu, test_times) for mu in p_te]))
        ex_res = list(ex.map(solve_one_traj_1yr, [(mu, test_times) for mu in p_ex]))
        print(f'1-year FOM data generated in {time.perf_counter()-t0:.1f}s', flush=True)

        def stack_split(res_list, params, times):
            A = np.concatenate([r[0].reshape(len(times), -1) for r in res_list], axis=0)
            E = np.concatenate([r[1].reshape(len(times), -1) for r in res_list], axis=0)
            X = np.array([[t / 1.0, mu[0], mu[1], mu[2], mu[3]] for mu in params for t in times], float)
            return X, A, E

        X_tr, A_tr, E_tr = stack_split(tr_res, p_tr, train_times)
        X_va, A_va, E_va = stack_split(va_res, p_va, test_times)
        X_te, A_te, E_te = stack_split(te_res, p_te, test_times)
        X_ex, A_ex, E_ex = stack_split(ex_res, p_ex, test_times)

        eu_only_err = float(rel_w(E_te, A_te).mean())
        max_g_eu_err = float(rel_w(np.maximum(G_R.ravel()[None, :], E_te), A_te).mean())
        print(f'1-yr large baselines: European-only={eu_only_err:.4e}, max(g_R, c_E)={max_g_eu_err:.4e}', flush=True)

        Phi_full, _ = build_pod_svd(A_tr, m=16)
        Phi_pay, _ = build_pod_svd(A_tr - G_R.ravel()[None, :], m=16)
        Phi_eur, _ = build_pod_svd(A_tr - E_tr, m=16)

        results = dict(
            counts=dict(train=96, val=16, test=48, extrap=8, train_snaps=960, test_snaps=528, extrap_snaps=88, total_snaps=1752),
            baselines=dict(european_only=eu_only_err, max_payoff_european=max_g_eu_err),
            models={}
        )
        for name, Phi, reg in [
            ('full', Phi_full, 1e-7),
            ('payoff_anchor', Phi_pay, 0.0),
            ('european_free', Phi_eur, 1e-7),
            ('european_anchor', Phi_eur, 1e-9),
        ]:
            r = fit_and_eval(name, X_tr, A_tr, E_tr, X_va, A_va, E_va, X_te, A_te, E_te, X_ex, A_ex, E_ex, Phi, reg, ex)
            results['models'][name] = r
            print(f"1-yr large [{name:15s}]: test={r['test_raw_mean']:.4e} +/- {r['test_raw_sd']:.2e}, proj={r['test_proj_mean']:.4e}, extrap={r['extrap_raw_mean']:.4e}, p90={r['p90']:.3e}, max={r['max_err']:.3e}, tail={r['tail_rms']:.3e}, reg_share={r['reg_share']*100:.2f}%", flush=True)
            if name == 'european_anchor':
                print(f"  1-yr large premium: q_y={r['q_y']:.4f}, E_y_global={r['premium_global']*100:.3f}%, E_y_mean={r['premium_mean']*100:.3f}%", flush=True)

    (OUT_DIR / 'one_year_large_20261129_v6.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'1-year large benchmark complete in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
