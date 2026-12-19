"""Comprehensive Quantitative Finance v3 empirical audit suite for 2024 DCE Soybean Meal puts.

Produces:
  - data/results_json/qf_v3_empirical_suite.json
  - figures/fig_qf_v3_eep_and_floor.pdf

Uses the uploaded raw DCE HistoryDayQuotes workbook (74,584 rows), the matched futures daily CSV,
the cleaned puts CSV (9,672 rows), and the exact Heston American LCP + European Fourier pricers.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
import re
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.interpolate import RegularGridInterpolator
import openpyxl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from reference import Grid, solve, payoff
from core import surface as euro_surface

RAW_XLSX = ROOT.parent / "user_uploaded_files/ttl=63d/user_uploaded/m_opt.xlsx"
FUT_CSV = ROOT / "data/DCE_soymeal_2024_daily_v1.0.csv"
CLEAN_CSV = ROOT / "data/dce_soymeal_2024_clean_puts.csv"
V8_JSON = ROOT / "data/results_json/empirical_dce_20261129_v8.json"
OUT_JSON = ROOT / "data/results_json/qf_v3_empirical_suite.json"
OUT_FIG = ROOT / "figures/fig_qf_v3_eep_and_floor.pdf"

TICK = 0.50
R_BASE = 0.02
BOUNDS_LO = np.array([0.005, 0.50, 0.020, 0.15, -0.60])
BOUNDS_HI = np.array([0.250, 4.00, 0.080, 0.90,  0.60])


def parse_num(x):
    if x is None:
        return np.nan
    s = str(x).replace(",", "").strip()
    if s in ("", "-", "--"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_contract(code):
    # e.g., m2403-P-2750
    m = re.match(r"^(m\d{4})-([CP])-(\d+(?:\.\d+)?)$", str(code).strip())
    if not m:
        return None, None, np.nan
    return m.group(1), m.group(2), float(m.group(3))


def euro_put_price_cny(F, K, tau, phi, r=R_BASE):
    """Exact Heston European put price in CNY/tonne with q = r (futures option)."""
    v0, kappa, theta, sigma, rho = phi
    x = float(np.log(F / K))
    u = float(np.asarray(euro_surface([v0], [x], float(tau), (kappa, theta, sigma, rho),
                                      r=r, q=r, cutoff=960.0, order=24, kind="put")).ravel()[0])
    return K * max(u, 0.0)


def american_put_panel_fom(df_day, phi, r=R_BASE, dt=0.005):
    """Evaluate exact Heston American put FOM prices (CNY/tonne) and Delta_F for one trading day."""
    v0, kappa, theta, sigma, rho = phi
    mu = (kappa, theta, sigma, rho)
    T_max = float(max(df_day["tau"].max() + 0.01, 0.05))
    n_steps = max(int(np.ceil(T_max / dt)), 4)
    # Use the solver grid matching the empirical configuration
    grid = Grid(nx=201, nv=61, x_min=-2.5, x_max=2.5, v_max=1.5)
    t_arr, u_hist = solve(grid, mu, T=T_max, dt=T_max / n_steps, r=r, q=r, save_every=1)
    # Build interpolator on (t, v, x)
    # Check solve return shape
    return t_arr, grid, u_hist


def american_put_prices_from_fom(df_day, phi, r=R_BASE, dt=0.005, eps_f=1e-3):
    """Direct call to repo solver matching run_empirical_dce_20261129_v8.py."""
    v0, kappa, theta, sigma, rho = phi
    mu = (kappa, theta, sigma, rho)
    taus = df_day["tau"].to_numpy(float)
    Fs = df_day["F"].to_numpy(float)
    Ks = df_day["K"].to_numpy(float)
    xs = np.log(Fs / Ks)
    T_max = float(max(taus.max(), 0.02))
    g = Grid()
    # Check exact signature of solve
    sol = solve(g, mu, r=r, q=r, T=T_max, dt=dt)
    # Return price and finite-difference Delta_F = (K/F) * u_x
    if isinstance(sol, tuple):
        u_grid = sol[0]
        times = sol[1]
    else:
        u_grid = sol
        times = None
    return u_grid, times, g


def audit_raw_excel():
    print("[1/5] Auditing raw m_opt.xlsx (74,584 rows)...")
    t0 = time.perf_counter()
    wb = openpyxl.load_workbook(RAW_XLSX, read_only=True, data_only=True)
    ws = wb["HistoryDayQuotes"]
    rows = []
    header = None
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            header = list(r)
            continue
        rows.append(r)
    wb.close()
    raw = pd.DataFrame(rows, columns=header)
    for col in ["Open", "High", "Low", "Close", "Prev Settle", "Settle",
                "Delta", "IV(%)", "Volume", "OI", "Exercise Volume"]:
        raw[col] = raw[col].map(parse_num)
    parsed = raw["Contract"].map(parse_contract)
    raw["symbol"] = [p[0] for p in parsed]
    raw["cp"] = [p[1] for p in parsed]
    raw["K"] = [p[2] for p in parsed]
    raw["date"] = pd.to_datetime(raw["Trade Date"].astype(str), format="%Y%m%d").dt.strftime("%Y-%m-%d")

    fut = pd.read_csv(FUT_CSV)
    fut_map = fut[["symbol", "date", "settle"]].rename(columns={"settle": "F"})
    clean = pd.read_csv(CLEAN_CSV)
    clean_exp = clean[["symbol", "expiry"]].drop_duplicates("symbol")

    # Step-by-step filtering funnel
    funnel = []
    def rec(label, d):
        funnel.append({
            "step": label,
            "rows": int(len(d)),
            "unique_contracts": int(d["Contract"].nunique()),
            "trading_days": int(d["date"].nunique()),
            "puts": int((d["cp"] == "P").sum()),
            "calls": int((d["cp"] == "C").sum()),
        })

    rec("Raw DCE HistoryDayQuotes (2024)", raw)
    d1 = raw[raw["cp"] == "P"].copy()
    rec("Put options only (cp == 'P')", d1)

    d2 = d1.merge(fut_map, on=["symbol", "date"], how="inner")
    d2 = d2[d2["F"].notna() & (d2["F"] > 0)].copy()
    rec("Matched underlying futures settlement", d2)

    d3 = d2.merge(clean_exp, on="symbol", how="inner")
    d3["tau"] = (pd.to_datetime(d3["expiry"]) - pd.to_datetime(d3["date"])).dt.days / 365.0
    d3["x"] = np.log(d3["F"] / d3["K"])
    d3["intrinsic"] = np.maximum(d3["K"] - d3["F"], 0.0)
    d3["time_val"] = d3["Settle"] - d3["intrinsic"]
    d3["time_val_ticks"] = d3["time_val"] / TICK
    rec("Matched option expiry calendar", d3)

    d4 = d3[(d3["Settle"] > 0) & (d3["Volume"] > 0)].copy()
    rec("Active quotes (Settle > 0 and Volume > 0)", d4)

    d5 = d4[(d4["tau"] >= 7.0 / 365.0) & (d4["tau"] <= 0.50)].copy()
    rec("Maturity window (7/365 <= tau <= 0.50 yr)", d5)

    d6 = d5[d5["x"].abs() <= 0.35].copy()
    rec("Moneyness window (|log(F/K)| <= 0.35)", d6)

    d7 = d6[d6["time_val"] > 0].copy()
    rec("Strictly positive time value (m_i > 0)", d7)

    # Check exact intrinsic-value distribution BEFORE removing m_i <= 0
    tv_all = d6["time_val_ticks"].to_numpy(float)
    m_dist_active = {
        "n_total": int(len(tv_all)),
        "lt_0": int((tv_all < -1e-9).sum()),
        "eq_0": int((np.abs(tv_all) <= 1e-9).sum()),
        "0_to_0.5_ticks": int(((tv_all > 1e-9) & (tv_all <= 0.5 + 1e-9)).sum()),
        "0.5_to_1_ticks": int(((tv_all > 0.5 + 1e-9) & (tv_all <= 1.0 + 1e-9)).sum()),
        "1_to_2_ticks": int(((tv_all > 1.0 + 1e-9) & (tv_all <= 2.0 + 1e-9)).sum()),
        "gt_2_ticks": int((tv_all > 2.0 + 1e-9).sum()),
        "pct_eq_0": float(100.0 * (np.abs(tv_all) <= 1e-9).mean()),
        "pct_lt_0": float(100.0 * (tv_all < -1e-9).mean()),
        "pct_le_0.5": float(100.0 * (tv_all <= 0.5 + 1e-9).mean()),
        "sample_m_ticks_near_zero": [float(v) for v in np.sort(tv_all)[:10]],
    }

    # Check multi-expiry days in clean_puts.csv
    day_nexp = clean.groupby("date")["expiry"].nunique()
    valid_days = day_nexp[day_nexp >= 2].index
    clean_mm = clean[clean["date"].isin(valid_days)].copy()
    days_3plus = int((day_nexp >= 3).sum())

    # Exact match stats for clean_puts.csv
    clean_mm["intrinsic"] = np.maximum(clean_mm["K"] - clean_mm["F"], 0.0)
    clean_mm["time_val"] = clean_mm["opt_settle"] - clean_mm["intrinsic"]
    clean_mm["time_val_ticks"] = clean_mm["time_val"] / TICK

    print(f"  Raw audit done in {time.perf_counter()-t0:.1f}s")
    for s in funnel:
        print(f"    {s['step']:46s}: {s['rows']:6d} rows | {s['unique_contracts']:5d} contracts | {s['trading_days']:3d} days")
    print(f"  clean_puts.csv: {len(clean)} rows ({clean['date'].nunique()} days) -> >=2 expiries: {len(clean_mm)} rows ({clean_mm['date'].nunique()} days), >=3 expiries: {days_3plus} days")
    print(f"  m_i distribution (before m_i>0): {m_dist_active}")

    # Pick one representative ATM/near-boundary real contract on 2024-03-15
    sub_mar15 = clean_mm[(clean_mm["date"] == "2024-03-15")].copy()
    sub_mar15["abs_x"] = sub_mar15["x"].abs()
    rep = sub_mar15.sort_values(["abs_x", "opt_vol"], ascending=[True, False]).iloc[0]
    raw_match = raw[(raw["Contract"] == rep["合约名称"]) & (raw["date"] == "2024-03-15")].iloc[0]
    example_contract = {
        "contract": str(rep["合约名称"]),
        "trade_date": "2024-03-15",
        "futures_symbol": str(rep["symbol"]),
        "option_expiry": str(rep["expiry"]),
        "option_type": "Put (American, DCE futures option)",
        "K_cny": float(rep["K"]),
        "F_settle_cny": float(rep["F"]),
        "opt_settle_cny": float(rep["opt_settle"]),
        "opt_settle_prev_cny": float(raw_match["Prev Settle"]),
        "volume": int(rep["opt_vol"]),
        "oi": int(rep["opt_oi"]),
        "exercise_volume": int(raw_match["Exercise Volume"]) if pd.notna(raw_match["Exercise Volume"]) else 0,
        "dce_iv_pct": float(raw_match["IV(%)"]) if pd.notna(raw_match["IV(%)"]) else None,
        "dce_delta": float(raw_match["Delta"]) if pd.notna(raw_match["Delta"]) else None,
        "tau_yr": float(rep["tau"]),
        "x_log_F_over_K": float(rep["x"]),
        "u_mkt": float(rep["u_mkt"]),
        "intrinsic_cny": float(rep["intrinsic"]),
        "time_val_ticks": float(rep["time_val_ticks"]),
    }

    return {
        "funnel": funnel,
        "clean_puts_rows": int(len(clean)),
        "clean_puts_days": int(clean["date"].nunique()),
        "multimaturity_2plus_rows": int(len(clean_mm)),
        "multimaturity_2plus_days": int(clean_mm["date"].nunique()),
        "multimaturity_3plus_days": days_3plus,
        "m_dist_active_before_tv_filter": m_dist_active,
        "m_ticks_near_zero_hist": {
            "bins": [-2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 1000.0],
            "counts": [int(c) for c in np.histogram(
                tv_all, bins=[-2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 1000.0]
            )[0]],
        },
        "example_contract": example_contract,
    }, clean_mm, tv_all


def compute_upper_bound_diagnostics(clean_mm):
    print("[2/5] Computing futures continuous EEP upper bound diagnostics (r=1%, 2%, 3%)...")
    out = {}
    K = clean_mm["K"].to_numpy(float)
    F = clean_mm["F"].to_numpy(float)
    tau = clean_mm["tau"].to_numpy(float)
    y = clean_mm["opt_settle"].to_numpy(float)
    for r in (0.01, 0.02, 0.03):
        ub1 = K * (1.0 - np.exp(-r * tau))
        ub2 = (np.exp(r * tau) - 1.0) * y  # proxy using settlement put price for E
        ub = np.minimum(ub1, ub2)
        ub_ticks = ub / TICK
        out[f"r_{int(r*100)}pct"] = {
            "median_ub_cny": float(np.median(ub)),
            "p90_ub_cny": float(np.percentile(ub, 90)),
            "max_ub_cny": float(np.max(ub)),
            "median_ub_ticks": float(np.median(ub_ticks)),
            "pct_ub_lt_0.5_tick": float(100.0 * (ub_ticks < 0.5).mean()),
            "pct_ub_lt_1.0_tick": float(100.0 * (ub_ticks < 1.0).mean()),
            "pct_ub_ge_2.0_tick": float(100.0 * (ub_ticks >= 2.0).mean()),
        }
        print(f"  r={r:.2%}: med={np.median(ub):.3f} CNY ({np.median(ub_ticks):.2f} ticks), "
              f"<0.5 tick: {out[f'r_{int(r*100)}pct']['pct_ub_lt_0.5_tick']:.1f}%, "
              f"<1.0 tick: {out[f'r_{int(r*100)}pct']['pct_ub_lt_1.0_tick']:.1f}%")
    return out


def solve_american_day(df_day, phi, r=R_BASE, dt=0.005):
    """Exact repo FOM solve returning American put prices and Delta_F in CNY/tonne."""
    from reference import Grid, solve as lcp_solve
    v0, kappa, theta, sigma, rho = phi
    mu = (kappa, theta, sigma, rho)
    g = Grid()
    taus = df_day["tau"].to_numpy(float)
    Fs = df_day["F"].to_numpy(float)
    Ks = df_day["K"].to_numpy(float)
    xs = np.log(Fs / Ks)
    t_eval = [float(t) for t in np.sort(np.unique(taus))]
    T_max = float(max(t_eval))
    op, saved, _ = lcp_solve(mu, g=g, T=T_max, dt=dt, outputs=t_eval, r=r, q=r)
    interps = {
        float(t): RegularGridInterpolator((op.v, op.x), saved[t], bounds_error=False, fill_value=None)
        for t in t_eval
    }
    prices = np.empty(len(df_day))
    deltas = np.empty(len(df_day))
    eps_x = 1e-3
    for i in range(len(df_day)):
        interp = interps[float(taus[i])]
        u_val = float(interp([[v0, xs[i]]])[0])
        u_p = float(interp([[v0, xs[i] + eps_x]])[0])
        u_m = float(interp([[v0, xs[i] - eps_x]])[0])
        u_x = (u_p - u_m) / (2.0 * eps_x)
        prices[i] = Ks[i] * u_val
        deltas[i] = (Ks[i] / Fs[i]) * u_x
    return prices, deltas


def compute_matched_6d_and_eep(clean_mm):
    print("[3/5] Computing 6-matched-date exact EEP, A_floor, European recalibration cost & r-sensitivity...")
    v8 = json.loads(V8_JSON.read_text())
    cases = v8["empirical_calibration"]["direct_fom_12m"]["cases"]

    all_records = []
    date_summaries = []

    for c in cases:
        d_str = c["date"]
        phi_A = np.array(c["params"], float)
        df_d = clean_mm[clean_mm["date"] == d_str].copy().reset_index(drop=True)
        n_q = len(df_d)
        Fs = df_d["F"].to_numpy(float)
        Ks = df_d["K"].to_numpy(float)
        taus = df_d["tau"].to_numpy(float)
        y = df_d["opt_settle"].to_numpy(float)
        intr = np.maximum(Ks - Fs, 0.0)

        # 1. Exact American FOM at phi_A
        A_h, dF_A = solve_american_day(df_d, phi_A, r=R_BASE)
        # 2. Exact European Heston at phi_A
        E_at_A = np.array([euro_put_price_cny(Fs[i], Ks[i], taus[i], phi_A, r=R_BASE) for i in range(n_q)])
        A_floor_at_A = np.maximum(intr, E_at_A)

        # Analytical Euro Delta_F = (K/F) * u_x
        eps_x = 1e-3
        dF_E = np.empty(n_q)
        for i in range(n_q):
            up_um = np.asarray(euro_surface([phi_A[0]], [float(np.log(Fs[i] / Ks[i]) + eps_x), float(np.log(Fs[i] / Ks[i]) - eps_x)],
                                            float(taus[i]), tuple(phi_A[1:]), r=R_BASE, q=R_BASE, cutoff=960.0, order=24, kind="put")).ravel()
            up, um = float(up_um[0]), float(up_um[1])
            dF_E[i] = (Ks[i] / Fs[i]) * (up - um) / (2.0 * eps_x)
        # Floor Delta_F: -1 if intrinsic > E else Euro Delta_F
        dF_floor = np.where(intr > E_at_A, -1.0, dF_E)

        # 3. Recalibrate pure European Heston phi_E on the exact same quotes
        def res_eu(p):
            return np.array([euro_put_price_cny(Fs[i], Ks[i], taus[i], p, r=R_BASE) - y[i]
                             for i in range(n_q)])

        x0 = np.clip(phi_A, BOUNDS_LO + 1e-4, BOUNDS_HI - 1e-4)
        opt_e = least_squares(res_eu, x0, bounds=(BOUNDS_LO, BOUNDS_HI), max_nfev=80, ftol=1e-6, xtol=1e-6)
        phi_E = opt_e.x
        E_at_E = np.array([euro_put_price_cny(Fs[i], Ks[i], taus[i], phi_E, r=R_BASE) for i in range(n_q)])
        # Reprice American FOM at European-calibrated parameters phi_E!
        A_h_at_E, dF_h_at_E = solve_american_day(df_d, phi_E, r=R_BASE)

        # 4. Interest-rate sensitivity on same phi_A: r = 1% and 3%
        A_r1, _ = solve_american_day(df_d, phi_A, r=0.01)
        E_r1 = np.array([euro_put_price_cny(Fs[i], Ks[i], taus[i], phi_A, r=0.01) for i in range(n_q)])
        A_r3, _ = solve_american_day(df_d, phi_A, r=0.03)
        E_r3 = np.array([euro_put_price_cny(Fs[i], Ks[i], taus[i], phi_A, r=0.03) for i in range(n_q)])

        eep = A_h - E_at_A
        eep_ticks = eep / TICK
        ub = np.minimum(Ks * (1.0 - np.exp(-R_BASE * taus)), (np.exp(R_BASE * taus) - 1.0) * E_at_A)
        floor_err = A_floor_at_A - A_h
        misuse_diff = A_h_at_E - A_h

        rmse_A = float(np.sqrt(np.mean((A_h - y) ** 2)))
        rmse_E_own = float(np.sqrt(np.mean((E_at_E - y) ** 2)))
        rmse_Ah_at_E = float(np.sqrt(np.mean((A_h_at_E - y) ** 2)))
        mae_floor = float(np.mean(np.abs(floor_err)))
        rmse_misuse = float(np.sqrt(np.mean(misuse_diff ** 2)))
        mae_misuse = float(np.mean(np.abs(misuse_diff)))
        max_misuse = float(np.max(np.abs(misuse_diff)))
        mean_eep_ticks = float(np.mean(eep_ticks))
        max_eep_ticks = float(np.max(eep_ticks))
        pct_exceed_ub = float(100.0 * (eep > ub + 1e-3).mean())

        date_summaries.append({
            "date": d_str,
            "n_quotes": int(n_q),
            "phi_A": [float(v) for v in phi_A],
            "phi_E": [float(v) for v in phi_E],
            "rmse_Ah_at_phiA": rmse_A,
            "rmse_E_at_phiE": rmse_E_own,
            "rmse_Ah_at_phiE": rmse_Ah_at_E,
            "mae_floor_vs_Ah": mae_floor,
            "rmse_floor_vs_y": float(np.sqrt(np.mean((A_floor_at_A - y) ** 2))),
            "mean_eep_cny": float(np.mean(eep)),
            "median_eep_cny": float(np.median(eep)),
            "max_eep_cny": float(np.max(eep)),
            "mean_eep_ticks": mean_eep_ticks,
            "max_eep_ticks": max_eep_ticks,
            "pct_exceed_cont_ub": pct_exceed_ub,
            "mae_misuse_Ah_phiE_minus_phiA": mae_misuse,
            "rmse_misuse_Ah_phiE_minus_phiA": rmse_misuse,
            "max_misuse_cny": max_misuse,
            "mae_dF_misuse": float(np.mean(np.abs(dF_h_at_E - dF_A))),
            "mae_dF_floor": float(np.mean(np.abs(dF_floor - dF_A))),
            "mean_eep_r1_cny": float(np.mean(A_r1 - E_r1)),
            "mean_eep_r3_cny": float(np.mean(A_r3 - E_r3)),
        })
        print(f"  {d_str} (n={n_q:3d}): RMSE(A_h)={rmse_A:.3f}, RMSE(E)={rmse_E_own:.3f}, "
              f"RMSE(A_h@phi_E)={rmse_Ah_at_E:.3f}, MAE(floor)={mae_floor:.4f}, "
              f"EEP mean/max={mean_eep_ticks:.2f}/{max_eep_ticks:.2f} ticks, "
              f"misuse MAE={mae_misuse:.4f}")

        for i in range(n_q):
            all_records.append({
                "date": d_str,
                "symbol": str(df_d.loc[i, "symbol"]),
                "F": float(Fs[i]),
                "K": float(Ks[i]),
                "tau": float(taus[i]),
                "x": float(np.log(Fs[i] / Ks[i])),
                "y": float(y[i]),
                "A_h": float(A_h[i]),
                "E": float(E_at_A[i]),
                "A_floor": float(A_floor_at_A[i]),
                "eep_cny": float(eep[i]),
                "eep_ticks": float(eep_ticks[i]),
                "ub_cny": float(ub[i]),
                "abs_err_floor_cny": float(abs(floor_err[i])),
                "abs_err_dF_floor": float(abs(dF_floor[i] - dF_A[i])),
                "misuse_cny": float(misuse_diff[i]),
            })

    rdf = pd.DataFrame(all_records)
    # EEP tick buckets
    buckets = [
        ("Negative (<0)", rdf["eep_ticks"] < 0.0),
        ("[0, 0.5) ticks", (rdf["eep_ticks"] >= 0.0) & (rdf["eep_ticks"] < 0.5)),
        ("[0.5, 1.0) ticks", (rdf["eep_ticks"] >= 0.5) & (rdf["eep_ticks"] < 1.0)),
        ("[1.0, 2.0) ticks", (rdf["eep_ticks"] >= 1.0) & (rdf["eep_ticks"] < 2.0)),
        (">= 2.0 ticks", rdf["eep_ticks"] >= 2.0),
    ]
    bucket_rows = []
    for name, mask in buckets:
        sub = rdf[mask]
        if len(sub) == 0:
            bucket_rows.append({"bucket": name, "n": 0, "n_dates": 0})
            continue
        bucket_rows.append({
            "bucket": name,
            "n": int(len(sub)),
            "pct": float(100.0 * len(sub) / len(rdf)),
            "n_dates": int(sub["date"].nunique()),
            "floor_mae_cny": float(sub["abs_err_floor_cny"].mean()),
            "floor_p95_cny": float(np.percentile(sub["abs_err_floor_cny"], 95)),
            "floor_gt_1tick_pct": float(100.0 * (sub["abs_err_floor_cny"] > TICK).mean()),
            "floor_df_mae": float(sub["abs_err_dF_floor"].mean()),
            "mean_eep_ticks": float(sub["eep_ticks"].mean()),
            "misuse_mae_cny": float(sub["misuse_cny"].abs().mean()),
        })

    # Strike-direction static arbitrage check (on matched 6 dates, model A_h vs market settlement y)
    arb_stats = {"model_n_pairs": 0, "model_slope_viol": 0, "model_conv_viol": 0,
                 "mkt_n_pairs": 0, "mkt_slope_viol": 0, "mkt_conv_viol": 0}
    for (d_str, sym), grp in rdf.groupby(["date", "symbol"]):
        grp = grp.sort_values("K")
        if len(grp) < 2:
            continue
        Ks_g = grp["K"].to_numpy()
        for prefix, col in [("model", "A_h"), ("mkt", "y")]:
            Vs = grp[col].to_numpy()
            slopes = np.diff(Vs) / np.diff(Ks_g)
            arb_stats[f"{prefix}_n_pairs"] += int(len(slopes))
            arb_stats[f"{prefix}_slope_viol"] += int(((slopes < -1e-4) | (slopes > 1.0 + 1e-4)).sum())
            if len(slopes) >= 2:
                arb_stats[f"{prefix}_conv_viol"] += int((np.diff(slopes) < -1e-4).sum())

    return {
        "n_total_quotes_6d": int(len(rdf)),
        "date_summaries": date_summaries,
        "eep_buckets": bucket_rows,
        "overall_6d": {
            "mean_rmse_Ah_at_phiA": float(np.mean([d["rmse_Ah_at_phiA"] for d in date_summaries])),
            "mean_rmse_E_at_phiE": float(np.mean([d["rmse_E_at_phiE"] for d in date_summaries])),
            "mean_rmse_Ah_at_phiE": float(np.mean([d["rmse_Ah_at_phiE"] for d in date_summaries])),
            "mean_floor_mae_cny": float(rdf["abs_err_floor_cny"].mean()),
            "p95_floor_err_cny": float(np.percentile(rdf["abs_err_floor_cny"], 95)),
            "max_floor_err_cny": float(rdf["abs_err_floor_cny"].max()),
            "mean_floor_df_mae": float(rdf["abs_err_dF_floor"].mean()),
            "mean_eep_cny": float(rdf["eep_cny"].mean()),
            "median_eep_cny": float(rdf["eep_cny"].median()),
            "p90_eep_cny": float(np.percentile(rdf["eep_cny"], 90)),
            "max_eep_cny": float(rdf["eep_cny"].max()),
            "mean_eep_ticks": float(rdf["eep_ticks"].mean()),
            "max_eep_ticks": float(rdf["eep_ticks"].max()),
            "pct_neg_eep": float(100.0 * (rdf["eep_cny"] < 0).mean()),
            "pct_exceed_ub": float(100.0 * (rdf["eep_cny"] > rdf["ub_cny"] + 1e-3).mean()),
            "mean_misuse_mae_cny": float(rdf["misuse_cny"].abs().mean()),
            "mean_misuse_rmse_cny": float(np.sqrt(np.mean(rdf["misuse_cny"] ** 2))),
            "max_misuse_cny": float(rdf["misuse_cny"].abs().max()),
            "mean_eep_r1_cny": float(np.mean([d["mean_eep_r1_cny"] for d in date_summaries])),
            "mean_eep_r3_cny": float(np.mean([d["mean_eep_r3_cny"] for d in date_summaries])),
        },
        "static_arbitrage_6d": arb_stats,
    }, rdf


def make_figure(audit, rdf, tv_all):
    print("[4/5] Generating figures/fig_qf_v3_eep_and_floor.pdf...")
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35), constrained_layout=True)

    # Panel (a): Model-implied EEP (ticks) vs log(F/K), colored by maturity tau
    ax = axes[0]
    sc = ax.scatter(rdf["x"], rdf["eep_ticks"], c=rdf["tau"], cmap="viridis",
                    s=18, alpha=0.82, edgecolors="none")
    ax.axhline(0.0, color="#666666", lw=0.7, ls=":")
    ax.axhline(0.5, color="#c0392b", lw=0.9, ls="--", label="0.5 tick (0.25 CNY/ton)")
    ax.axhline(1.0, color="#1f4e79", lw=0.9, ls="-.", label="1.0 tick (0.50 CNY/ton)")
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.048)
    cb.set_label(r"Maturity $\tau$ (yr)", fontsize=8)
    ax.set_xlabel(r"Log-moneyness $\log(F/K)$")
    ax.set_ylabel(r"Model-implied EEP (ticks)")
    ax.set_title(r"(a) Discrete residual ($A_h - E$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none")
    ax.grid(alpha=0.2, lw=0.5)

    # Panel (b): Naive floor baseline error (CNY/t) vs POD-NN reference MAE (0.0375)
    ax = axes[1]
    bins_labels = ["<0", "[0,0.5)", "[0.5,1)", "[1,2)", r"$\geq 2$"]
    conds = [
        rdf["eep_ticks"] < 0.0,
        (rdf["eep_ticks"] >= 0.0) & (rdf["eep_ticks"] < 0.5),
        (rdf["eep_ticks"] >= 0.5) & (rdf["eep_ticks"] < 1.0),
        (rdf["eep_ticks"] >= 1.0) & (rdf["eep_ticks"] < 2.0),
        rdf["eep_ticks"] >= 2.0,
    ]
    maes = [rdf.loc[m, "abs_err_floor_cny"].mean() if m.sum() > 0 else 0.0 for m in conds]
    p95s = [np.percentile(rdf.loc[m, "abs_err_floor_cny"], 95) if m.sum() > 0 else 0.0 for m in conds]
    counts = [int(m.sum()) for m in conds]
    xpos = np.arange(len(bins_labels))
    w = 0.36
    ax.bar(xpos - w/2, maes, width=w, color="#4c72b0", label=r"$A_{\mathrm{floor}}$ MAE")
    ax.bar(xpos + w/2, p95s, width=w, color="#dd8452", label=r"$A_{\mathrm{floor}}$ P95")
    ax.axhline(0.0480, color="#2ca02c", lw=1.2, ls="--", label="European-core POD–NN (6d: 0.0480)")
    for i, c in enumerate(counts):
        ymax = max(maes[i], p95s[i])
        ax.text(xpos[i], ymax + 0.015, f"n={c}", ha="center", va="bottom", fontsize=6.8, color="#333333")
    ax.set_xticks(xpos)
    ax.set_xticklabels(bins_labels)
    ax.set_xlabel("Model-implied EEP bucket (ticks)")
    ax.set_ylabel("Pricing error vs. FOM (CNY/ton)")
    ax.set_title(r"(b) Floor baseline error by premium")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="none")
    ax.grid(axis="y", alpha=0.2, lw=0.5)

    # Panel (c): Distribution of raw time value m_i = y_i - (K-F)^+ near zero (ticks)
    ax = axes[2]
    tv_clip = tv_all[(tv_all >= -2.0) & (tv_all <= 15.0)]
    ax.hist(tv_clip, bins=np.arange(-2.0, 15.5, 1.0), color="#5975a4", edgecolor="white", lw=0.4)
    ax.axvline(0.0, color="#c0392b", lw=1.1, ls="--", label=r"$m_i = 0$ (filter cutoff)")
    ax.set_xlabel(r"Observed time value $m_i = y_i - (K-F)^+$ (ticks)")
    ax.set_ylabel("Contract-days")
    ax.set_title(r"(c) Observed time value near zero")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none")
    ax.grid(axis="y", alpha=0.2, lw=0.5)

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, format="pdf", dpi=300)
    plt.close(fig)
    print(f"  Saved {OUT_FIG}")


def main():
    audit, clean_mm, tv_all = audit_raw_excel()
    ub_diag = compute_upper_bound_diagnostics(clean_mm)
    matched6, rdf = compute_matched_6d_and_eep(clean_mm)
    make_figure(audit, rdf, tv_all)

    out = {
        "raw_audit": audit,
        "continuous_upper_bound_9467": ub_diag,
        "matched_6_dates_eep_and_floor": matched6,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[5/5] Saved {OUT_JSON}")
    print("\n=== KEY OVERALL 6-DATE SUMMARY ===")
    for k, v in matched6["overall_6d"].items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("\n=== EEP BUCKETS ===")
    for b in matched6["eep_buckets"]:
        print(" ", b)
    print("\n=== STATIC ARBITRAGE 6D ===")
    print(" ", matched6["static_arbitrage_6d"])


if __name__ == "__main__":
    main()
