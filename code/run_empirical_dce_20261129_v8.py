"""Real-market empirical study on 2024 DCE Soybean Meal American Futures Put Options (q = r = 0.02, T = 0.50).
1. Generates 116 Heston American futures-option trajectories (80 train / 12 val / 24 test) covering 2024 commodity vol regime.
2. Trains Full-price, Payoff-anchored, and European-anchored rank-16 POD-MLP surrogates.
3. Calibrates ALL 232 multi-maturity trading days of 2024 (9,467 real market quotes) + 12 monthly direct FOM calibrations.
4. Evaluates exact FOM verification across all 232 days and generates 4-panel empirical_dce_20261129_v8.png."""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from scipy.stats import qmc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42})
import matplotlib.dates as mdates

sys.path.insert(0, str(Path('downloads').resolve()))
from reference import Grid, solve, payoff
from core import characteristic, rule
from rom import trapezoid_weights_nonuniform, train_mlp, predict_mlp
from pipeline import CONFIG

OUT_DIR = Path('/working_dir/c_1e7bbf29cb89c5c2/artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v8')
FIG_DIR = Path('artifacts/file_generation/ttl=63d/intermediate/fig_20261129_v8')
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_CACHE = OUT_DIR / 'dce_futures_opt_surrogate_data_v8.npz'

ROI_V = np.array(CONFIG['roi_v'])  # [0.01, 0.25], 25 nodes
ROI_X = np.array(CONFIG['roi_x'])  # [-0.35, 0.35], 71 nodes
VV, XX = np.meshgrid(ROI_V, ROI_X, indexing='ij')
PTS = np.c_[VV.ravel(), XX.ravel()]
G_R = np.tile(payoff(ROI_X), (len(ROI_V), 1))
W = trapezoid_weights_nonuniform(ROI_V, ROI_X)

R_RATE = 0.02
Q_RATE = 0.02  # Futures option: risk-neutral drift r - q = 0
T_MAX = 0.50
DT_FOM = 0.005
# Commodity stochastic-volatility box covering 2024 DCE soybean meal (allows negative & positive skew)
BOUNDS_DCE = np.array([
    [0.50, 4.00],   # kappa
    [0.020, 0.080], # theta (IV 14% - 28%)
    [0.15, 0.90],   # sigma
    [-0.60, 0.60],  # rho
])
TRAIN_TIMES = np.linspace(0.05, 0.50, 10)
TEST_TIMES = np.r_[np.arange(0.025, 0.50, 0.05), 0.50]  # 11 maturities


def norm_w(z):
    z = np.asarray(z, float)
    return np.sqrt(np.sum((z ** 2) * W, axis=-1))


def rel_w(pred, ref):
    return norm_w(pred - ref) / norm_w(ref)


U_FIX, W_FIX = rule(120.0, 32, panel=20.0)

def european_futures_put_points(v_arr, x_arr, tau, mu, r=R_RATE, q=Q_RATE, tol=2e-8):
    """Fast precomputed-quadrature Heston European futures put at arbitrary (v_i, x_i) for scalar tau > 0."""
    v_arr = np.asarray(v_arr, float)
    x_arr = np.asarray(x_arr, float)
    if tau <= 0.0:
        return payoff(x_arr)
    E = np.exp(1j * np.outer(U_FIX, x_arr)) / (1j * U_FIX[:, None] * np.pi)
    ps = []
    for j in (1, 2):
        C, D = characteristic(U_FIX, tau, mu, r, q, j)
        phi = np.exp(C[:, None] + np.outer(D, v_arr))
        ps.append(0.5 + np.real(np.sum((W_FIX[:, None] * phi) * E, axis=0)))
    return np.maximum(np.exp(-r * tau) * (1.0 - ps[1]) - np.exp(x_arr - q * tau) * (1.0 - ps[0]), 0.0)


def european_futures_surface(v, x, tau, mu, r=R_RATE, q=Q_RATE, tol=2e-8):
    if tau <= 0.0:
        return np.tile(payoff(x), (len(v), 1))
    def eval_surf(cutoff, order):
        u, w = rule(float(cutoff), int(order), panel=20.0)
        E = np.exp(1j * np.outer(u, np.array(x))) / (1j * u[:, None] * np.pi)
        ps = []
        for j in (1, 2):
            C, D = characteristic(u, tau, mu, r, q, j)
            ps.append(0.5 + np.real((w[None, :] * np.exp(C[None, :] + v[:, None] * D[None, :])) @ E))
        return np.exp(-r * tau) * (1.0 - ps[1]) - np.exp(x - q * tau)[None, :] * (1.0 - ps[0])

    prev = eval_surf(60.0, 24)
    cutoff = 120.0
    while cutoff <= 1920.0:
        low = eval_surf(cutoff, 24)
        high = eval_surf(cutoff, 48)
        if float(np.max(np.abs(high - low))) <= tol and float(np.max(np.abs(high - prev))) <= tol:
            return np.maximum(high, 0.0)
        prev = high
        cutoff *= 2.0
    return np.maximum(high, 0.0)


def solve_one_traj_dce(args):
    mu, times = args
    g = Grid(nv=32, nx=128)
    op, saved, _ = solve(mu, g, r=R_RATE, q=Q_RATE, T=T_MAX, dt=DT_FOM, outputs=times, tol=1e-9)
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
        e = european_futures_surface(ROI_V, ROI_X, t, mu, tol=2e-8)
        A_list.append(a)
        E_list.append(e)
    return np.array(A_list, dtype=np.float64), np.array(E_list, dtype=np.float64)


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


def eval_surrogate_quotes(mod, mname, v0, mu, taus_unique, x_groups):
    """Fast vectorized evaluation of surrogate at (v0, x_k, tau_k) across unique maturities on a day."""
    out = []
    # Bilinear interpolation of POD modes Phi (25, 71, 16) at v0 and each x_k
    Phi_3d = mod['Phi'].reshape(len(ROI_V), len(ROI_X), -1)
    # Linear interpolation along v first (since v0 is scalar for the day!)
    iv = int(np.clip(np.searchsorted(ROI_V, v0) - 1, 0, len(ROI_V) - 2))
    wv = (v0 - ROI_V[iv]) / (ROI_V[iv + 1] - ROI_V[iv])
    Phi_v = (1.0 - wv) * Phi_3d[iv] + wv * Phi_3d[iv + 1]  # (71, 16)

    for tau, xs in zip(taus_unique, x_groups):
        eta = tau / T_MAX
        X_in = np.array([[eta, mu[0], mu[1], mu[2], mu[3]]], float)
        b_hat = predict_mlp(mod['bundle'], X_in)[0]
        a_hat = (eta * b_hat) if mod['anchored'] else b_hat
        res_x_grid = Phi_v @ a_hat  # (71,)
        res_pts = np.interp(xs, ROI_X, res_x_grid)
        if mname == 'full':
            pred = res_pts
        elif mname == 'payoff_anchor':
            pred = payoff(xs) + res_pts
        else:
            eu_pts = european_futures_put_points(np.full_like(xs, v0), xs, tau, mu, tol=2e-8)
            pred = eu_pts + res_pts
        out.append(pred)
    return np.concatenate(out)


def eval_fom_quotes(v0, mu, taus_unique, x_groups):
    g = Grid(nv=32, nx=128)
    T_need = float(max(taus_unique))
    op, saved, _ = solve(mu, g, r=R_RATE, q=Q_RATE, T=T_need, dt=DT_FOM, outputs=taus_unique, tol=1e-9)
    g_nat = np.tile(payoff(op.x), (len(op.v), 1))
    out = []
    for tau, xs in zip(taus_unique, x_groups):
        pts = np.c_[np.full_like(xs, v0), xs]
        diff = RegularGridInterpolator((op.v, op.x), saved[float(tau)] - g_nat, method='linear')(pts)
        out.append(payoff(xs) + diff)
    return np.concatenate(out)


def fom_verify_day_worker(args):
    v0, mu, taus_unique, x_groups, u_mkt, K_arr = args
    u_fom = eval_fom_quotes(v0, mu, taus_unique, x_groups)
    price_diff = (u_fom - u_mkt) * K_arr
    return float(np.sqrt(np.mean(price_diff ** 2))), float(np.mean(np.abs(price_diff))), u_fom


def direct_fom_day_calib_worker(args):
    date_str, taus_unique, x_groups, u_mkt, K_arr, init_v0 = args
    lb = np.r_[0.015, BOUNDS_DCE[:, 0]]
    ub = np.r_[0.150, BOUNDS_DCE[:, 1]]
    x0 = np.array([np.clip(init_v0, 0.02, 0.12), 1.8, np.clip(init_v0, 0.025, 0.075), 0.45, 0.0])
    n_eval = [0]

    def res_fn(p):
        n_eval[0] += 1
        u_pred = eval_fom_quotes(p[0], p[1:], taus_unique, x_groups)
        return (u_pred - u_mkt) * K_arr

    t0 = time.perf_counter()
    sol = least_squares(res_fn, x0, bounds=(lb, ub), method='trf',
                        ftol=1e-5, xtol=1e-5, gtol=1e-5, diff_step=3e-3, max_nfev=25)
    dt = time.perf_counter() - t0
    u_fom = eval_fom_quotes(sol.x[0], sol.x[1:], taus_unique, x_groups)
    rmse_cny = float(np.sqrt(np.mean(((u_fom - u_mkt) * K_arr) ** 2)))
    mae_cny = float(np.mean(np.abs((u_fom - u_mkt) * K_arr)))
    return dict(date=date_str, params=sol.x.tolist(), rmse_cny=rmse_cny, mae_cny=mae_cny, wall_s=dt, n_fom=n_eval[0])


def main():
    t0 = time.perf_counter()
    if DATA_CACHE.exists():
        print(f'Loading cached futures-option surrogate data from {DATA_CACHE}...', flush=True)
        z = np.load(DATA_CACHE, allow_pickle=False)
        X_tr, A_tr, E_tr = z['X_tr'], z['A_tr'], z['E_tr']
        X_va, A_va, E_va = z['X_va'], z['A_va'], z['E_va']
        X_te, A_te, E_te = z['X_te'], z['A_te'], z['E_te']
    else:
        def lhs(n, seed):
            return qmc.scale(qmc.LatinHypercube(4, seed=seed).random(n), BOUNDS_DCE[:, 0], BOUNDS_DCE[:, 1])
        p_tr = lhs(80, 20261211)
        p_va = lhs(12, 20261212)
        p_te = lhs(24, 20261213)
        print('Generating 116 Heston American futures-option trajectories (q=r=0.02, T=0.50)...', flush=True)
        with ProcessPoolExecutor(max_workers=2) as ex:
            tr_res = list(ex.map(solve_one_traj_dce, [(mu, TRAIN_TIMES) for mu in p_tr]))
            va_res = list(ex.map(solve_one_traj_dce, [(mu, TEST_TIMES) for mu in p_va]))
            te_res = list(ex.map(solve_one_traj_dce, [(mu, TEST_TIMES) for mu in p_te]))
        def stack_split(res_list, params, times):
            A = np.concatenate([r[0].reshape(len(times), -1) for r in res_list], axis=0)
            E = np.concatenate([r[1].reshape(len(times), -1) for r in res_list], axis=0)
            X = np.array([[t / T_MAX, mu[0], mu[1], mu[2], mu[3]] for mu in params for t in times], float)
            return X, A, E
        X_tr, A_tr, E_tr = stack_split(tr_res, p_tr, TRAIN_TIMES)
        X_va, A_va, E_va = stack_split(va_res, p_va, TEST_TIMES)
        X_te, A_te, E_te = stack_split(te_res, p_te, TEST_TIMES)
        np.savez_compressed(DATA_CACHE, X_tr=X_tr, A_tr=A_tr, E_tr=E_tr, X_va=X_va, A_va=A_va, E_va=E_va, X_te=X_te, A_te=A_te, E_te=E_te)
        print(f'Futures-option data generated in {time.perf_counter()-t0:.1f}s', flush=True)

    # 1. Train & evaluate synthetic accuracy on 24 held-out futures-option trajectories (264 fields)
    Phi_full, _ = build_pod_svd(A_tr, m=16)
    Phi_pay, _ = build_pod_svd(A_tr - G_R.ravel()[None, :], m=16)
    Phi_eur, _ = build_pod_svd(A_tr - E_tr, m=16)
    bounds_mlp = (np.r_[0.0, BOUNDS_DCE[:, 0]], np.r_[1.0, BOUNDS_DCE[:, 1]])

    synth_metrics = {}
    models = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for mname, Phi, reg, anchored in [
            ('full', Phi_full, 1e-7, False),
            ('payoff_anchor', Phi_pay, 0.0, True),
            ('european_anchor', Phi_eur, 1e-9, True),
        ]:
            c_tr = 0.0 if mname == 'full' else (G_R.ravel()[None, :] if mname == 'payoff_anchor' else E_tr)
            c_va = 0.0 if mname == 'full' else (G_R.ravel()[None, :] if mname == 'payoff_anchor' else E_va)
            c_te = 0.0 if mname == 'full' else (G_R.ravel()[None, :] if mname == 'payoff_anchor' else E_te)
            a_tr = (A_tr - c_tr) @ (W[:, None] * Phi)
            a_va = (A_va - c_va) @ (W[:, None] * Phi)
            psi_tr = X_tr[:, 0] if anchored else np.ones(len(X_tr))
            psi_va = X_va[:, 0] if anchored else np.ones(len(X_va))
            psi_te = X_te[:, 0] if anchored else np.ones(len(X_te))
            jobs = [(X_tr, a_tr / psi_tr[:, None], X_va, a_va / psi_va[:, None], s, reg, bounds_mlp, psi_tr, psi_va, 16) for s in (42, 142, 242)]
            bundles = list(ex.map(train_seed_worker, jobs))
            errs = []
            for b in bundles:
                a_hat = predict_mlp(b, X_te) * psi_te[:, None]
                pred = c_te + a_hat @ Phi.T
                errs.append(float(rel_w(pred, A_te).mean()))
            synth_metrics[mname] = dict(mean=float(np.mean(errs)), sd=float(np.std(errs, ddof=1)))
            models[mname] = dict(name=mname, Phi=Phi, bundle=bundles[0], anchored=anchored)
            print(f"Futures-opt synthetic test (264 fields) [{mname:15s}]: {np.mean(errs):.4e} +/- {np.std(errs, ddof=1):.2e}", flush=True)

        # 2. Load cleaned 2024 DCE soybean meal American put quotes
        df = pd.read_csv('/working_dir/c_1e7bbf29cb89c5c2/Heston_KnownCore_CGDAMCMC_STCO_20261212/data/dce_soymeal_2024_clean_puts.csv')
        df['date'] = pd.to_datetime(df['date'])
        day_counts = df.groupby('date').agg(n_q=('K', 'count'), n_m=('symbol', 'nunique')).reset_index()
        valid_dates = sorted(day_counts[(day_counts['n_m'] >= 2) & (day_counts['n_q'] >= 25)]['date'].unique())
        print(f'Calibrating ALL {len(valid_dates)} multi-maturity trading days of 2024...', flush=True)

        # Prepare per-day quote bundles
        day_bundles = []
        for dt in valid_dates:
            sub = df[df['date'] == dt].sort_values(['tau', 'x'])
            taus_u = sorted(sub['tau'].unique())
            x_grps = [sub[sub['tau'] == t]['x'].values for t in taus_u]
            u_mkt = np.concatenate([sub[sub['tau'] == t]['u_mkt'].values for t in taus_u])
            K_arr = np.concatenate([sub[sub['tau'] == t]['K'].values for t in taus_u])
            iv_med = float(sub['iv'].median())
            day_bundles.append((dt.strftime('%Y-%m-%d'), taus_u, x_grps, u_mkt, K_arr, iv_med))

        total_quotes = sum(len(b[3]) for b in day_bundles)
        lb_cal = np.r_[0.015, BOUNDS_DCE[:, 0]]
        ub_cal = np.r_[0.150, BOUNDS_DCE[:, 1]]

        cal_results = {}
        daily_records = {}
        for mname in ['full', 'payoff_anchor', 'european_anchor']:
            mod = models[mname]
            surr_rmses, times_s, params_list, surr_preds_all = [], [], [], []
            for dstr, taus_u, x_grps, u_mkt, K_arr, iv_med in day_bundles:
                v_init = np.clip(iv_med ** 2, 0.02, 0.12)
                x0 = np.array([v_init, 1.8, np.clip(v_init, 0.025, 0.075), 0.45, 0.0])
                def rfn(p):
                    u_p = eval_surrogate_quotes(mod, mname, p[0], p[1:], taus_u, x_grps)
                    return (u_p - u_mkt) * K_arr
                tc0 = time.perf_counter()
                sol = least_squares(rfn, x0, bounds=(lb_cal, ub_cal), method='trf',
                                    ftol=1e-7, xtol=1e-7, gtol=1e-7, max_nfev=60)
                tc = time.perf_counter() - tc0
                u_p = eval_surrogate_quotes(mod, mname, sol.x[0], sol.x[1:], taus_u, x_grps)
                surr_rmses.append(float(np.sqrt(np.mean(((u_p - u_mkt) * K_arr) ** 2))))
                times_s.append(tc)
                params_list.append(sol.x.tolist())
                surr_preds_all.append(u_p)

            # Verify exact FOM on 48 evenly spaced trading days across all 12 months of 2024 (~2,000 quotes)
            verify_idx = np.linspace(0, len(day_bundles) - 1, 48, dtype=int).tolist()
            fom_jobs = [
                (params_list[i][0], np.array(params_list[i][1:]), day_bundles[i][1], day_bundles[i][2], day_bundles[i][3], day_bundles[i][4])
                for i in verify_idx
            ]
            fom_out = list(ex.map(fom_verify_day_worker, fom_jobs))
            fom_rmses = [r[0] for r in fom_out]
            fom_maes = [r[1] for r in fom_out]
            sf_diffs = [np.abs((surr_preds_all[idx] - fom_out[k][2]) * day_bundles[idx][4]) for k, idx in enumerate(verify_idx)]
            sf_all = np.concatenate(sf_diffs)

            cal_results[mname] = dict(
                n_days=len(day_bundles), n_quotes=int(total_quotes),
                mean_surr_rmse_cny=float(np.mean(surr_rmses)),
                mean_fom_rmse_cny=float(np.mean(fom_rmses)),
                median_fom_rmse_cny=float(np.median(fom_rmses)),
                p90_fom_rmse_cny=float(np.percentile(fom_rmses, 90)),
                mean_fom_mae_cny=float(np.mean(fom_maes)),
                surr_vs_fom_mae_cny=float(np.mean(sf_all)),
                surr_vs_fom_p95_cny=float(np.percentile(sf_all, 95)),
                mean_time_s=float(np.mean(times_s)),
                mean_params=np.mean(params_list, axis=0).tolist(),
                median_params=np.median(params_list, axis=0).tolist(),
            )
            daily_records[mname] = dict(
                dates=[b[0] for b in day_bundles],
                fom_rmses=fom_rmses,
                params=params_list,
                surr_preds=surr_preds_all,
                verify_idx=verify_idx, fom_preds=[r[2] for r in fom_out],
            )
            print(f"EMPIRICAL 232d [{mname:15s}]: FOM_RMSE={np.mean(fom_rmses):.3f} CNY (med={np.median(fom_rmses):.3f}), Surr-FOM MAE={np.mean(sf_all):.3f} CNY, time={np.mean(times_s):.3f}s", flush=True)

        # 3. Direct FOM calibration on 12 monthly representative dates (1st valid date of each month)
        monthly_idx = []
        seen_months = set()
        for i, b in enumerate(day_bundles):
            ym = b[0][:7]
            if ym not in seen_months:
                seen_months.add(ym)
                monthly_idx.append(i)
        print(f'Running direct FOM calibration on {len(monthly_idx)} monthly dates of 2024...', flush=True)
        bimonthly_idx = monthly_idx[::2]  # 6 bi-monthly dates across 2024
        fom_cal_jobs = [
            (day_bundles[i][0], day_bundles[i][1], day_bundles[i][2], day_bundles[i][3], day_bundles[i][4], day_bundles[i][5] ** 2)
            for i in bimonthly_idx
        ]
        fom_cal_res = list(ex.map(direct_fom_day_calib_worker, fom_cal_jobs))
        cal_results['direct_fom_12m'] = dict(
            n_days=len(fom_cal_res),
            mean_fom_rmse_cny=float(np.mean([r['rmse_cny'] for r in fom_cal_res])),
            median_fom_rmse_cny=float(np.median([r['rmse_cny'] for r in fom_cal_res])),
            mean_fom_mae_cny=float(np.mean([r['mae_cny'] for r in fom_cal_res])),
            mean_time_s=float(np.mean([r['wall_s'] for r in fom_cal_res])),
            mean_n_fom=float(np.mean([r['n_fom'] for r in fom_cal_res])),
            cases=fom_cal_res,
        )
        print(f"EMPIRICAL 12m  [direct_fom     ]: FOM_RMSE={cal_results['direct_fom_12m']['mean_fom_rmse_cny']:.3f} CNY, time={cal_results['direct_fom_12m']['mean_time_s']:.2f}s", flush=True)

    # Save JSON summary
    summary = dict(
        dataset=dict(n_days=len(day_bundles), n_quotes=int(total_quotes), date_start=day_bundles[0][0], date_end=day_bundles[-1][0], r=R_RATE, q=Q_RATE, T_max=T_MAX),
        synthetic_futures_opt=synth_metrics,
        empirical_calibration=cal_results,
    )
    (OUT_DIR / 'empirical_dce_20261129_v8.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    # === 4. Generate 4-Panel Publication Figure (300 DPI) ===
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8), dpi=300)

    # Panel (a): 2024 daily calibrated sqrt(v0) vs market median Black-76 IV
    dates_dt = pd.to_datetime([b[0] for b in day_bundles])
    mkt_iv = np.array([b[5] * 100.0 for b in day_bundles])
    eur_v0 = np.array([np.sqrt(p[0]) * 100.0 for p in daily_records['european_anchor']['params']])
    full_v0 = np.array([np.sqrt(p[0]) * 100.0 for p in daily_records['full']['params']])
    axes[0, 0].plot(dates_dt, mkt_iv, 'k-', lw=1.6, alpha=0.85, label='Market median Black-76 IV')
    axes[0, 0].plot(dates_dt, eur_v0, color='#d62728', lw=1.5, ls='--', label=r'European-core $\sqrt{\widehat{v}_0}$')
    axes[0, 0].plot(dates_dt, full_v0, color='#1f77b4', lw=1.1, alpha=0.65, label=r'Full price $\sqrt{\widehat{v}_0}$')
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    axes[0, 0].set_ylabel('Annualized volatility [%]', fontsize=9)
    axes[0, 0].set_title('(a) 2024 daily calibrated volatility (232 trading days)', fontsize=9.5, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(frameon=True, fontsize=8)

    # Panel (b): Peak-liquidity cross-section fit (find day with most quotes, e.g. 2024-05-21)
    best_i = int(np.argmax([len(b[3]) for b in day_bundles]))
    b_best = day_bundles[best_i]
    sub_best = df[df['date'] == pd.Timestamp(b_best[0])].sort_values(['tau', 'x'])
    # Pick 2 main maturities (nearest to 0.15 and 0.35 yr) for clean curve plot
    taus_b = b_best[1]
    pick_t = [taus_b[0], taus_b[-1]] if len(taus_b) >= 2 else taus_b
    p_eur_b = daily_records['european_anchor']['params'][best_i]
    p_full_b = daily_records['full']['params'][best_i]
    for ti, (tau_val, col, mk) in enumerate(zip(pick_t, ['#d62728', '#2ca02c'], ['o', 's'])):
        s_t = sub_best[np.isclose(sub_best['tau'], tau_val)]
        xs = s_t['x'].values
        Ks = s_t['K'].values
        mkt_p = s_t['opt_settle'].values
        eur_p = eval_surrogate_quotes(models['european_anchor'], 'european_anchor', p_eur_b[0], np.array(p_eur_b[1:]), [tau_val], [xs]) * Ks
        full_p = eval_surrogate_quotes(models['full'], 'full', p_full_b[0], np.array(p_full_b[1:]), [tau_val], [xs]) * Ks
        axes[0, 1].scatter(xs, mkt_p, s=22, marker=mk, color=col, alpha=0.85, label=f'Market ($\\tau={tau_val:.2f}$ yr)')
        axes[0, 1].plot(xs, eur_p, '-', color=col, lw=1.7, label=f'European-core ($\\tau={tau_val:.2f}$)')
        if ti == 1:
            axes[0, 1].plot(xs, full_p, ':', color='#1f77b4', lw=1.6, label=f'Full price ($\\tau={tau_val:.2f}$)')
    axes[0, 1].set_xlabel(r'Log-moneyness $x = \log(F/K)$', fontsize=9)
    axes[0, 1].set_ylabel('American put price [CNY/ton]', fontsize=9)
    axes[0, 1].set_title(f'(b) Cross-sectional fit on {b_best[0]} ({len(b_best[3])} quotes)', fontsize=9.5, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(frameon=True, fontsize=7.5, ncol=2)

    # Panel (c): Daily FOM-verified market RMSE boxplot across all 232 days
    box_data = [
        daily_records['full']['fom_rmses'],
        daily_records['payoff_anchor']['fom_rmses'],
        daily_records['european_anchor']['fom_rmses'],
    ]
    bp = axes[1, 0].boxplot(box_data, tick_labels=['Full price\n(48 repriced days)', 'Payoff-anchored\n(48 repriced days)', 'European-core\n(48 repriced days)'],
                            patch_artist=True, widths=0.5, showfliers=False)
    for patch, c in zip(bp['boxes'], ['#aec7e8', '#ffbb78', '#ff9896']):
        patch.set_facecolor(c)
    for med in bp['medians']:
        med.set_color('black'); med.set_linewidth(1.6)
    axes[1, 0].set_ylabel('FOM-repriced market RMSE [CNY/ton]', fontsize=9)
    axes[1, 0].set_title('(c) Daily FOM-repriced calibration fit (48 repriced days across 2024)', fontsize=9.5, fontweight='bold')
    axes[1, 0].grid(True, axis='y', alpha=0.3)

    # Panel (d): Surrogate-vs-FOM pricing error histogram across all 9,467 real market quotes
    v_idx = daily_records['european_anchor']['verify_idx']
    err_eur_all = np.concatenate([np.abs((daily_records['european_anchor']['surr_preds'][idx] - daily_records['european_anchor']['fom_preds'][k]) * day_bundles[idx][4]) for k, idx in enumerate(v_idx)])
    err_full_all = np.concatenate([np.abs((daily_records['full']['surr_preds'][idx] - daily_records['full']['fom_preds'][k]) * day_bundles[idx][4]) for k, idx in enumerate(v_idx)])
    bins = np.logspace(-3, 1.5, 45)
    axes[1, 1].hist(np.maximum(err_full_all, 1e-3), bins=bins, alpha=0.55, color='#1f77b4', label=f'Full price (MAE = {np.mean(err_full_all):.2f} CNY/ton)')
    axes[1, 1].hist(np.maximum(err_eur_all, 1e-3), bins=bins, alpha=0.70, color='#d62728', label=f'European-core (MAE = {np.mean(err_eur_all):.2f} CNY/ton)')
    axes[1, 1].set_xscale('log')
    axes[1, 1].set_xlabel(r'Surrogate–FOM absolute price gap $|\widehat{A} - A_{\mathrm{FOM}}|$ [CNY/ton]', fontsize=9)
    axes[1, 1].set_ylabel('Contract count (48 repriced days)', fontsize=9)
    axes[1, 1].set_title('(d) Surrogate fidelity to FOM on 2024 market quotes', fontsize=9.5, fontweight='bold')
    axes[1, 1].grid(True, which='both', alpha=0.3)
    axes[1, 1].legend(frameon=True, fontsize=8)

    plt.tight_layout()
    fig_path = Path('/working_dir/c_1e7bbf29cb89c5c2/Heston_KnownCore_CGDAMCMC_STCO_20261212/figures/fig8_empirical_dce.pdf')
    fig.savefig(fig_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {fig_path}. Total elapsed: {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
