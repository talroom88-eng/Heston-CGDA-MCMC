"""Large-scale 4D T=0.25 data-volume scaling (200 train / 20 val / 120 test / 20 extrap = 360 trajectories, 3,760 snapshots)
and 50-case (3,150-quote) end-to-end Heston American option calibration study for 20261129_v6."""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import sys, json, time, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from scipy.stats import qmc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path('downloads').resolve()))
from reference import Grid, solve, payoff
from core import converged_surface
from rom import trapezoid_weights_nonuniform, train_mlp, predict_mlp
from pipeline import CONFIG

OUT_DIR = Path('artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6')
FIG_DIR = Path('artifacts/file_generation/ttl=63d/intermediate/fig_20261129_v6')
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_CACHE = OUT_DIR / 'large_scale_4d_data_v6.npz'

ROI_V = np.array(CONFIG['roi_v'])
ROI_X = np.array(CONFIG['roi_x'])
VV, XX = np.meshgrid(ROI_V, ROI_X, indexing='ij')
PTS = np.c_[VV.ravel(), XX.ravel()]
G_R = np.tile(payoff(ROI_X), (len(ROI_V), 1))
W = trapezoid_weights_nonuniform(ROI_V, ROI_X)

BOUNDS_4D = np.array([[0.9, 1.4], [0.025, 0.045], [0.38, 0.52], [-0.85, -0.25]])
TRAIN_TIMES = np.array(CONFIG['train_times'])[1:]  # 10 positive times
TEST_TIMES = np.array(CONFIG['test_times'])        # 11 interleaved test times


def norm_w(z):
    z = np.asarray(z, float)
    return np.sqrt(np.sum((z ** 2) * W, axis=-1))


def rel_w(pred, ref):
    return norm_w(pred - ref) / norm_w(ref)


def solve_one_traj(args):
    mu, times = args
    g = Grid(nv=32, nx=128)
    op, saved, _ = solve(mu, g, T=0.25, dt=0.0025, outputs=times, tol=1e-9)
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
        e, _ = converged_surface(ROI_V, ROI_X, t, mu, tol=2e-8)
        A_list.append(a)
        E_list.append(e)
    return np.array(A_list, dtype=np.float64), np.array(E_list, dtype=np.float64)


def build_pod_svd(S, m=16):
    Sw = S.T * np.sqrt(W)[:, None]
    Q, s, _ = np.linalg.svd(Sw, full_matrices=False)
    Phi = Q[:, :m] / np.sqrt(W)[:, None]
    return Phi, s


def stage_data():
    t0 = time.perf_counter()
    def lhs(n, bounds, seed):
        return qmc.scale(qmc.LatinHypercube(len(bounds), seed=seed).random(n), bounds[:, 0], bounds[:, 1])

    p_tr = lhs(200, BOUNDS_4D, 20261129)
    p_va = lhs(20, BOUNDS_4D, 20261130)
    p_te = lhs(120, BOUNDS_4D, 20261131)

    single_face = np.array([
        [1.50, 0.0348, 0.44, -0.55], [0.80, 0.0348, 0.44, -0.55],
        [1.15, 0.050, 0.44, -0.55],  [1.15, 0.021, 0.44, -0.55],
        [1.15, 0.0348, 0.55, -0.55], [1.15, 0.0348, 0.35, -0.55],
        [1.15, 0.0348, 0.44, -0.15], [1.15, 0.0348, 0.44, -0.92],
    ])
    rng = np.random.default_rng(20261132)
    widths = BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0]
    shell = []
    while len(shell) < 12:
        pt = BOUNDS_4D[:, 0] + rng.uniform(-0.15, 1.15, size=4) * widths
        if np.any(pt < BOUNDS_4D[:, 0]) or np.any(pt > BOUNDS_4D[:, 1]):
            pt[0] = max(pt[0], 0.75); pt[1] = max(pt[1], 0.018)
            pt[2] = max(pt[2], 0.33); pt[3] = np.clip(pt[3], -0.93, -0.12)
            shell.append(pt)
    p_ex = np.vstack([single_face, np.array(shell)])

    print('Stage DATA: Generating 360 4D T=0.25 trajectories (3,760 snapshots)...', flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        tr_res = list(ex.map(solve_one_traj, [(mu, TRAIN_TIMES) for mu in p_tr]))
        va_res = list(ex.map(solve_one_traj, [(mu, TEST_TIMES) for mu in p_va]))
        te_res = list(ex.map(solve_one_traj, [(mu, TEST_TIMES) for mu in p_te]))
        ex_res = list(ex.map(solve_one_traj, [(mu, TEST_TIMES) for mu in p_ex]))

    def stack_split(res_list, params, times):
        A = np.concatenate([r[0].reshape(len(times), -1) for r in res_list], axis=0)
        E = np.concatenate([r[1].reshape(len(times), -1) for r in res_list], axis=0)
        X = np.array([[t / 0.25, mu[0], mu[1], mu[2], mu[3]] for mu in params for t in times], float)
        return X, A, E

    X_tr, A_tr, E_tr = stack_split(tr_res, p_tr, TRAIN_TIMES)
    X_va, A_va, E_va = stack_split(va_res, p_va, TEST_TIMES)
    X_te, A_te, E_te = stack_split(te_res, p_te, TEST_TIMES)
    X_ex, A_ex, E_ex = stack_split(ex_res, p_ex, TEST_TIMES)

    np.savez_compressed(
        DATA_CACHE,
        p_tr=p_tr, p_va=p_va, p_te=p_te, p_ex=p_ex,
        X_tr=X_tr, A_tr=A_tr, E_tr=E_tr,
        X_va=X_va, A_va=A_va, E_va=E_va,
        X_te=X_te, A_te=A_te, E_te=E_te,
        X_ex=X_ex, A_ex=A_ex, E_ex=E_ex,
    )
    print(f'Saved {DATA_CACHE} in {time.perf_counter()-t0:.1f}s', flush=True)


def train_one_seed_worker(args):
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


def fit_eval_model(name, X_tr, A_tr, E_tr, X_va, A_va, E_va, X_te, A_te, E_te, X_ex, A_ex, E_ex, Phi, reg, ex_pool, seeds=(42, 142, 242)):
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
    bundles = list(ex_pool.map(train_one_seed_worker, jobs))

    seed_raw_means, seed_proj_means, seed_ext_means = [], [], []
    all_raw_errs, R_list, E_list = [], [], []
    all_preds_te = []
    lower_te = np.maximum(G_R.ravel()[None, :], E_te)

    for bundle in bundles:
        b_hat_te = predict_mlp(bundle, X_te)
        a_hat_te = b_hat_te * psi_te[:, None]
        pred_te = c_te + a_hat_te @ Phi.T
        pred_te_proj = np.clip(pred_te, lower_te, 1.0)

        b_hat_ex = predict_mlp(bundle, X_ex)
        a_hat_ex = b_hat_ex * psi_ex[:, None]
        pred_ex = c_ex + a_hat_ex @ Phi.T

        errs_raw = rel_w(pred_te, A_te)
        seed_raw_means.append(float(errs_raw.mean()))
        seed_proj_means.append(float(rel_w(pred_te_proj, A_te).mean()))
        seed_ext_means.append(float(rel_w(pred_ex, A_ex).mean()))
        all_raw_errs.append(errs_raw)
        all_preds_te.append(pred_te)

        R_i = np.linalg.norm(a_hat_te - a_te, axis=1) / norm_w(A_te)
        R_list.append(R_i)
        E_list.append(errs_raw)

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
        median=float(np.median(pooled)),
        p90=float(np.percentile(pooled, 90)),
        p95=float(np.percentile(pooled, 95)),
        p99=float(np.percentile(pooled, 99)),
        max_err=float(np.max(pooled)),
        tail_rms=tail_rms,
        reg_rms=float(np.sqrt(np.mean(R_all ** 2))),
        reg_share=float(np.sum(R_all ** 2) / np.sum(E_all ** 2)),
    )
    if name == 'european_anchor':
        y_true = A_te - E_te
        y_pred = all_preds_te - E_te[None, :, :]
        num_sq = np.sum((y_pred - y_true[None, :, :]) ** 2 * W[None, None, :])
        den_y_sq = float(len(seeds)) * np.sum((y_true ** 2) * W[None, :])
        den_a_sq = float(len(seeds)) * np.sum((A_te ** 2) * W[None, :])
        res['premium_global'] = float(np.sqrt(num_sq / den_y_sq))
        res['price_global'] = float(np.sqrt(num_sq / den_a_sq))
        res['q_y'] = float(np.sqrt(den_y_sq / den_a_sq))
        res['premium_mean'] = float(np.mean(norm_w(y_pred - y_true[None, :, :]) / norm_w(y_true)[None, :]))
    return res, dict(name=name, Phi=Phi, bundle=bundles[0], anchored=anchored)


def direct_fom_calib_worker(args):
    idx, mu_true, target_quotes, cal_taus, iv_idx, ix_idx, lb, ub, mu_init = args
    g = Grid(nv=32, nx=128)
    v_q = ROI_V[iv_idx]
    x_q = ROI_X[ix_idx]
    VVq, XXq = np.meshgrid(v_q, x_q, indexing='ij')
    PTSq = np.c_[VVq.ravel(), XXq.ravel()]
    G_q = np.tile(payoff(x_q), (len(v_q), 1))
    n_fom = [0]

    def fom_res(mu):
        n_fom[0] += 1
        op, saved, _ = solve(mu, g, T=0.25, dt=0.0025, outputs=cal_taus, tol=1e-9)
        g_nat = np.tile(payoff(op.x), (len(op.v), 1))
        out = []
        for t in cal_taus:
            diff_i = RegularGridInterpolator((op.v, op.x), saved[float(t)] - g_nat, method='linear')(PTSq).reshape(VVq.shape)
            out.append((G_q + diff_i).ravel())
        return np.concatenate(out) - target_quotes

    t0 = time.perf_counter()
    sol = least_squares(fom_res, mu_init, bounds=(lb, ub), method='trf',
                        ftol=1e-6, xtol=1e-6, gtol=1e-6, diff_step=2e-3, max_nfev=35)
    dt = time.perf_counter() - t0
    mu_hat = sol.x
    rel_err = float(np.mean(np.abs(mu_hat - mu_true) / np.abs(mu_true)))
    op, saved, _ = solve(mu_hat, g, T=0.25, dt=0.0025, outputs=cal_taus, tol=1e-9)
    g_nat = np.tile(payoff(op.x), (len(op.v), 1))
    q_hat = np.concatenate([
        (G_q + RegularGridInterpolator((op.v, op.x), saved[float(t)] - g_nat, method='linear')(PTSq).reshape(VVq.shape)).ravel()
        for t in cal_taus
    ])
    rmse = float(np.sqrt(np.mean((q_hat - target_quotes) ** 2)))
    return dict(case_idx=int(idx), mu_true=mu_true.tolist(), mu_hat=mu_hat.tolist(),
                mean_rel_param_err=rel_err, fom_rmse=rmse, wall_s=dt, n_fom_solves=n_fom[0])


def stage_run():
    t0 = time.perf_counter()
    z = np.load(DATA_CACHE, allow_pickle=False)
    p_te = z['p_te']
    X_tr_all, A_tr_all, E_tr_all = z['X_tr'], z['A_tr'], z['E_tr']
    X_va, A_va, E_va = z['X_va'], z['A_va'], z['E_va']
    X_te, A_te, E_te = z['X_te'], z['A_te'], z['E_te']
    X_ex, A_ex, E_ex = z['X_ex'], z['A_ex'], z['E_ex']

    eu_only_err = float(rel_w(E_te, A_te).mean())
    max_g_eu_err = float(rel_w(np.maximum(G_R.ravel()[None, :], E_te), A_te).mean())
    print(f'120-case (1,320-snap) baselines: European-only={eu_only_err:.4e}, max(g_R, c_E)={max_g_eu_err:.4e}', flush=True)

    scaling_sizes = [24, 48, 96, 150, 200]
    scaling_results = {}
    trained_200 = {}

    with ProcessPoolExecutor(max_workers=2) as ex_pool:
        for n_traj in scaling_sizes:
            n_snap = n_traj * len(TRAIN_TIMES)
            X_tr = X_tr_all[:n_snap]
            A_tr = A_tr_all[:n_snap]
            E_tr = E_tr_all[:n_snap]
            Phi_full, _ = build_pod_svd(A_tr, m=16)
            Phi_pay, _ = build_pod_svd(A_tr - G_R.ravel()[None, :], m=16)
            Phi_eur, _ = build_pod_svd(A_tr - E_tr, m=16)

            row = {}
            cfgs = [('full', Phi_full, 1e-7), ('payoff_anchor', Phi_pay, 0.0), ('european_anchor', Phi_eur, 1e-9)]
            if n_traj == 200:
                cfgs.append(('european_free', Phi_eur, 1e-7))
            for name, Phi, reg in cfgs:
                r, mod = fit_eval_model(name, X_tr, A_tr, E_tr, X_va, A_va, E_va, X_te, A_te, E_te, X_ex, A_ex, E_ex, Phi, reg, ex_pool)
                row[name] = r
                if n_traj == 200:
                    trained_200[name] = mod
                print(f"SCALE N={n_traj:3d} ({n_snap:4d} snaps) [{name:15s}]: mean={r['test_raw_mean']:.4e} +/- {r['test_raw_sd']:.2e}, p90={r['p90']:.3e}, max={r['max_err']:.3e}, extrap={r['extrap_raw_mean']:.3e}", flush=True)
            scaling_results[str(n_traj)] = row

        # === 2. Large-Scale 50-Case (3,150-Quote) Calibration ===
        cal_taus = [0.0625, 0.1375, 0.25]
        iv_idx = [int(np.argmin(np.abs(ROI_V - v0))) for v0 in [0.03, 0.06, 0.12]]
        ix_idx = [int(np.argmin(np.abs(ROI_X - x0))) for x0 in [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10]]
        tau_idx = [int(np.argmin(np.abs(TEST_TIMES - t))) for t in cal_taus]
        v_q = ROI_V[iv_idx]
        x_q = ROI_X[ix_idx]
        flat_idx = np.array([iv * len(ROI_X) + ix for iv in iv_idx for ix in ix_idx], dtype=int)
        g_q_flat = G_R.ravel()[flat_idx]

        lb = BOUNDS_4D[:, 0].copy()
        ub = BOUNDS_4D[:, 1].copy()
        mu_init = np.array([1.15, 0.035, 0.45, -0.55])

        n_cal = 50
        cal_summary = {}
        g_fom = Grid(nv=32, nx=128)
        VVq, XXq = np.meshgrid(v_q, x_q, indexing='ij')
        PTSq = np.c_[VVq.ravel(), XXq.ravel()]
        G_q = np.tile(payoff(x_q), (len(v_q), 1))

        # Pre-extract 50 target quote vectors from A_te (shape 120*11, 1775)
        A_te_3d = A_te.reshape(len(p_te), len(TEST_TIMES), len(ROI_V), len(ROI_X))
        target_quotes_all = [
            np.concatenate([A_te_3d[ci, ti][np.ix_(iv_idx, ix_idx)].ravel() for ti in tau_idx])
            for ci in range(n_cal)
        ]

        for mname in ['full', 'payoff_anchor', 'european_anchor']:
            mod = trained_200[mname]
            Phi_sub = mod['Phi'][flat_idx, :]
            param_errs, f_rmses, times_s = [], [], []
            for ci in range(n_cal):
                mu_true = p_te[ci]
                tq = target_quotes_all[ci]
                def surr_res(mu):
                    out = []
                    for tau in cal_taus:
                        eta = tau / 0.25
                        X = np.array([[eta, mu[0], mu[1], mu[2], mu[3]]], float)
                        b_hat = predict_mlp(mod['bundle'], X)[0]
                        a_hat = (eta * b_hat) if mod['anchored'] else b_hat
                        res_q = Phi_sub @ a_hat
                        if mname == 'full':
                            pred_q = res_q
                        elif mname == 'payoff_anchor':
                            pred_q = g_q_flat + res_q
                        else:
                            eu_q, _ = converged_surface(v_q, x_q, tau, mu, tol=2e-8)
                            pred_q = eu_q.ravel() + res_q
                        out.append(pred_q)
                    return np.concatenate(out) - tq

                tc0 = time.perf_counter()
                sol = least_squares(surr_res, mu_init, bounds=(lb, ub), method='trf',
                                    ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=80)
                tc = time.perf_counter() - tc0
                mu_hat = sol.x
                rel_e = np.abs(mu_hat - mu_true) / np.abs(mu_true)
                param_errs.append(float(np.mean(rel_e)))
                times_s.append(tc)

                op, saved, _ = solve(mu_hat, g_fom, T=0.25, dt=0.0025, outputs=cal_taus, tol=1e-9)
                g_nat = np.tile(payoff(op.x), (len(op.v), 1))
                q_hat = np.concatenate([
                    (G_q + RegularGridInterpolator((op.v, op.x), saved[float(t)] - g_nat, method='linear')(PTSq).reshape(VVq.shape)).ravel()
                    for t in cal_taus
                ])
                f_rmses.append(float(np.sqrt(np.mean((q_hat - tq) ** 2))))

            cal_summary[mname] = dict(
                n_cases=n_cal, n_quotes=n_cal * 63,
                mean_param_err_pct=float(np.mean(param_errs) * 100),
                median_param_err_pct=float(np.median(param_errs) * 100),
                p90_param_err_pct=float(np.percentile(param_errs, 90) * 100),
                max_case_mean_err_pct=float(np.max(param_errs) * 100),
                mean_fom_rmse=float(np.mean(f_rmses)),
                median_fom_rmse=float(np.median(f_rmses)),
                mean_time_s=float(np.mean(times_s)),
                per_case_param_err_pct=[float(e * 100) for e in param_errs],
                per_case_time_s=[float(t) for t in times_s],
            )
            print(f"CALIB 50-case [{mname:15s}]: mean_err={cal_summary[mname]['mean_param_err_pct']:.3f}%, median={cal_summary[mname]['median_param_err_pct']:.3f}%, p90={cal_summary[mname]['p90_param_err_pct']:.3f}%, max={cal_summary[mname]['max_case_mean_err_pct']:.3f}%, FOM_RMSE={cal_summary[mname]['mean_fom_rmse']:.3e}, time={cal_summary[mname]['mean_time_s']:.3f}s", flush=True)

        print('Running direct FOM calibration on 5 held-out cases...', flush=True)
        fom_args = [(ci, p_te[ci], target_quotes_all[ci], cal_taus, iv_idx, ix_idx, lb, ub, mu_init) for ci in range(5)]
        fom_cals = list(ex_pool.map(direct_fom_calib_worker, fom_args))

    fom_errs = [c['mean_rel_param_err'] * 100 for c in fom_cals]
    fom_rmses = [c['fom_rmse'] for c in fom_cals]
    fom_times = [c['wall_s'] for c in fom_cals]
    cal_summary['direct_fom_5cases'] = dict(
        n_cases=5,
        mean_param_err_pct=float(np.mean(fom_errs)),
        max_case_mean_err_pct=float(np.max(fom_errs)),
        mean_fom_rmse=float(np.mean(fom_rmses)),
        mean_time_s=float(np.mean(fom_times)),
        cases=fom_cals,
    )
    print(f"CALIB 5-case [direct_fom     ]: mean_err={np.mean(fom_errs):.3f}%, FOM_RMSE={np.mean(fom_rmses):.3e}, time={np.mean(fom_times):.2f}s", flush=True)

    payload = dict(
        counts=dict(train=200, val=20, test=120, extrap=20, train_snaps=2000, test_snaps=1320, extrap_snaps=220, total_snaps=3760),
        baselines=dict(european_only=eu_only_err, max_payoff_european=max_g_eu_err),
        scaling=scaling_results,
        calibration_50cases=cal_summary,
    )
    (OUT_DIR / 'large_scale_4d_20261129_v6.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')

    # === 3. Generate 2-Panel Publication Figure ===
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=300)
    ns = np.array(scaling_sizes) * 10
    for mname, lbl, col, mk in [
        ('full', 'Full price', '#1f77b4', 's'),
        ('payoff_anchor', 'Payoff, anchored', '#ff7f0e', '^'),
        ('european_anchor', 'European, anchored', '#d62728', 'o'),
    ]:
        means = [scaling_results[str(n)][mname]['test_raw_mean'] for n in scaling_sizes]
        sds = [scaling_results[str(n)][mname]['test_raw_sd'] for n in scaling_sizes]
        axes[0].errorbar(ns, means, yerr=sds, marker=mk, lw=1.9, ms=5.5, capsize=3, color=col, label=lbl)
    axes[0].set_yscale('log')
    axes[0].set_xlabel(r'Training snapshots ($10 \times N_{\mathrm{traj}}$)', fontsize=9)
    axes[0].set_ylabel(r'Mean relative $L^2$ error (1,320 test fields)', fontsize=9)
    axes[0].set_title('(a) Sample-size scaling on 120 held-out 4D test cases', fontsize=9.5, fontweight='bold')
    axes[0].grid(True, which='both', alpha=0.3)
    axes[0].legend(frameon=True, fontsize=8.5)

    data_box = [
        cal_summary['full']['per_case_param_err_pct'],
        cal_summary['payoff_anchor']['per_case_param_err_pct'],
        cal_summary['european_anchor']['per_case_param_err_pct'],
    ]
    bp = axes[1].boxplot(data_box, tick_labels=['Full price\n(50 cases)', 'Payoff, anchored\n(50 cases)', 'European, anchored\n(50 cases)'],
                         patch_artist=True, widths=0.5, showfliers=True,
                         flierprops=dict(marker='o', markersize=3.5, alpha=0.55))
    for patch, c in zip(bp['boxes'], ['#aec7e8', '#ffbb78', '#ff9896']):
        patch.set_facecolor(c)
    for med in bp['medians']:
        med.set_color('black'); med.set_linewidth(1.6)
    axes[1].set_yscale('log')
    axes[1].set_ylabel('Mean relative parameter error [%]', fontsize=9)
    axes[1].set_title('(b) 4D Heston calibration across 50 cases (3,150 quotes)', fontsize=9.5, fontweight='bold')
    axes[1].grid(True, which='both', axis='y', alpha=0.3)

    plt.tight_layout()
    fig_path = FIG_DIR / 'scaling_largeN_20261129_v6.png'
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Stage RUN complete in {time.perf_counter()-t0:.1f}s. Saved {fig_path}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['data', 'run', 'all'], default='all')
    args = parser.parse_args()
    if args.stage in ('data', 'all'):
        stage_data()
    if args.stage in ('run', 'all'):
        stage_run()
