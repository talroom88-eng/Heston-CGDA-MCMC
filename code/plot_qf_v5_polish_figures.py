#!/usr/bin/env python3
"""
Polish and regenerate Figures 1, 2, 5, and 7 as publication-grade vector PDFs
with zero label overlap, unified terminology (European-core, N_IS=160), and
standard scientific notation.
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import gaussian_kde

ROOT = Path("/working_dir/c_1e7bbf29cb89c5c2/Heston_KnownCore_CGDAMCMC_STCO_20261212")
sys.path.insert(0, str(ROOT / "code"))
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "data/results_json"
V6_NPZ = Path("/working_dir/c_1e7bbf29cb89c5c2/artifacts/file_generation/ttl=63d/intermediate/exp_20261129_v6/large_scale_4d_data_v6.npz")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig1_workflow():
    """Fig 1: Offline/Online workflow with widened corridor so arrows never cross ONLINE PHASE header."""
    fig, ax = plt.subplots(figsize=(12.4, 6.2))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Offline container (top: y = 3.65 to 6.02)
    ax.add_patch(FancyBboxPatch(
        (0.18, 3.65), 12.04, 2.37,
        boxstyle="round,pad=0.06,rounding_size=0.16",
        facecolor="#F1F5FA", edgecolor="#334E68", linewidth=1.4, zorder=1
    ))
    ax.text(
        0.42, 5.82,
        "OFFLINE PHASE  (One-Time Known-Core Emulation & Split-Conformal Calibration)",
        fontsize=10.3, fontweight="bold", color="#102A43", va="center", ha="left", zorder=3
    )

    # Online container (bottom: y = 0.16 to 3.06; header placed cleanly at bottom-left or top-left clear of arrows)
    ax.add_patch(FancyBboxPatch(
        (0.18, 0.16), 12.04, 2.90,
        boxstyle="round,pad=0.06,rounding_size=0.16",
        facecolor="#FFFBF2", edgecolor="#9C4221", linewidth=1.4, zorder=1
    ))
    # Place ONLINE PHASE header cleanly on left, with short clear label ending before x=3.8 (left of green arrow x=4.19)
    ax.text(
        0.40, 2.86,
        r"ONLINE PHASE  (Exact $\pi_{\mathrm{FOM}}$-Invariant CG-DA-MCMC)",
        fontsize=9.4, fontweight="bold", color="#7B341E", va="center", ha="left", zorder=5,
        bbox=dict(boxstyle="round,pad=0.12", fc="#FFFBF2", ec="none")
    )

    def draw_box(x, y, w, h, title, body, fc, ec, title_color, title_fs=9.0, body_fs=7.9):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.25, zorder=2
        ))
        ax.text(
            x + w / 2, y + h * 0.75, title,
            fontsize=title_fs, fontweight="bold", color=title_color,
            ha="center", va="center", zorder=3
        )
        ax.text(
            x + w / 2, y + h * 0.34, body,
            fontsize=body_fs, color="#1F2933",
            ha="center", va="center", linespacing=1.35, zorder=3
        )

    def arrow(x1, y1, x2, y2, color="#1D4ED8", lw=1.6):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32",
                            color=color, lw=lw, shrinkA=0, shrinkB=0),
            zorder=4
        )

    # Offline boxes
    y_off, h_off = 3.84, 1.72
    draw_box(
        0.38, y_off, 2.68, h_off,
        "1. Disjoint Trajectory Design",
        "360 4D Heston trajectories\n(Train / Val / Cal / Test)\n32×128 FOM + Gauss–Legendre",
        "#FFFFFF", "#2563EB", "#1E3A8A"
    )
    draw_box(
        3.38, y_off, 2.78, h_off,
        "2. Known-Core Decomposition",
        r"$\widehat{A}=u_{\mathrm{core}}+\psi(\eta)\Phi\widehat{a}(\eta,\mu)$" + "\nPayoff-consistent grid transfer\n" + r"Weighted POD ($m=16$ modes)",
        "#FFFFFF", "#2563EB", "#1E3A8A"
    )
    draw_box(
        6.48, y_off, 2.68, h_off,
        "3. Ensemble POD–NN",
        r"$B$-member GELU MLP ensemble" + "\n" + r"Mean $\overline{V}_{\mathrm{ens}}(\phi)$ & RMS SD $\widehat{s}_{\mathrm{rms}}(\phi)$" + "\nMillisecond online queries",
        "#FFFFFF", "#2563EB", "#1E3A8A"
    )
    draw_box(
        9.48, y_off, 2.54, h_off,
        "4. Split-Conformal UQ",
        "Disjoint calibration trajectories\n" + r"$w_{\mathrm{conf},2}(\phi)=\widehat{q}_{1-\alpha}^{(2)}\widehat{s}_{\mathrm{rms}}(\phi)$" + "\n" + r"$\tau_{\mathrm{gate}}=c_{\mathrm{gate}}\,\widehat{\sigma}_\varepsilon/\sqrt{n}$",
        "#ECFDF5", "#059669", "#065F46"
    )
    arrow(3.10, y_off + h_off / 2, 3.34, y_off + h_off / 2, "#2563EB")
    arrow(6.20, y_off + h_off / 2, 6.44, y_off + h_off / 2, "#2563EB")
    arrow(9.20, y_off + h_off / 2, 9.44, y_off + h_off / 2, "#059669")

    # Online boxes
    draw_box(
        0.38, 0.56, 2.15, 1.72,
        "Proposal Step",
        r"$\boldsymbol{\omega}' \sim q_{\mathrm{prop}}(\cdot \mid \boldsymbol{\omega})$" + "\nReject immediately if\n" + r"$\boldsymbol{\omega}' \notin \mathcal{K}$ (0 FOM)",
        "#FFFFFF", "#C05621", "#7B341E"
    )
    draw_box(
        2.88, 0.56, 2.62, 1.72,
        "State-Symmetric Gate",
        r"$G(\boldsymbol{\omega},\boldsymbol{\omega}')=\mathbf{1}\{\max(w_{\mathrm{conf},2}(\phi),$" + "\n" + r"$w_{\mathrm{conf},2}(\phi')) \leq \tau_{\mathrm{gate}}\}$",
        "#FEF3C7", "#D97706", "#92400E"
    )
    draw_box(
        6.42, 1.54, 3.16, 0.96,
        "Low-Uncertainty Branch (DA)",
        r"Stage 1: screen via $\pi_{\mathrm{em}}$ ($\alpha_1$); reject $\Rightarrow$ 0 FOM" + "\n" + r"Stage 2: exact correction $\alpha_2$ via $\pi_{\mathrm{FOM}}$",
        "#EFF6FF", "#2563EB", "#1E3A8A", title_fs=8.8, body_fs=7.6
    )
    draw_box(
        6.42, 0.36, 3.16, 0.96,
        "High-Uncertainty Bypass (Exact MH)",
        "Bypass degraded surrogate directly\n" + r"Exact full-order update $\alpha_{\mathrm{ex}}$ via $\pi_{\mathrm{FOM}}$",
        "#FEF2F2", "#DC2626", "#991B1B", title_fs=8.2, body_fs=7.5
    )
    draw_box(
        9.94, 0.64, 2.08, 1.58,
        r"Exact $\pi_{\mathrm{FOM}}(\cdot \mid y)$",
        "Detailed balance &\nuniform ergodicity\nPeskun–Tierney dominance",
        "#ECFDF5", "#059669", "#065F46", title_fs=9.0, body_fs=7.8
    )

    arrow(2.57, 1.42, 2.84, 1.42, "#C05621")
    arrow(5.54, 1.68, 6.38, 2.02, "#2563EB")
    ax.text(5.92, 2.04, r"$G=1$", fontsize=8.2, fontweight="bold", color="#1D4ED8",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFBF2", ec="none"), zorder=5)
    arrow(5.54, 1.16, 6.38, 0.84, "#DC2626")
    ax.text(5.92, 0.81, r"$G=0$", fontsize=8.2, fontweight="bold", color="#B91C1C",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFBF2", ec="none"), zorder=5)
    arrow(9.62, 2.02, 9.90, 1.60, "#059669")
    arrow(9.62, 0.84, 9.90, 1.26, "#059669")

    # Clean orthogonal connectors in y=3.12..3.60 corridor (completely above ONLINE PHASE box!)
    # Green connector: Box 4 (x=10.75) -> y=3.36 -> x=4.65 (well right of header!) -> Gate top (y=2.32)
    gx_start, gy_start = 10.75, 3.80
    gy_mid = 3.36
    gx_end, gy_end = 5.20, 2.32
    ax.plot([gx_start, gx_start, gx_end], [gy_start, gy_mid, gy_mid],
            color="#059669", lw=1.6, zorder=4)
    arrow(gx_end, gy_mid, gx_end, gy_end, "#059669", lw=1.6)
    ax.text(6.15, 3.36, r"$w_{\mathrm{conf},2},\;\tau_{\mathrm{gate}}$",
            fontsize=8.3, fontweight="bold", color="#065F46",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#A7F3D0", lw=0.8), zorder=5)

    # Blue vertical connector: Box 3 (x=7.82) -> Top DA branch top (y=2.54)
    bx = 7.82
    ax.plot([bx, bx], [3.80, 3.44], color="#2563EB", lw=1.6, zorder=4)
    ax.plot([bx, bx], [3.28, 2.54], color="#2563EB", lw=1.6, zorder=4)
    arrow(bx, 2.68, bx, 2.54, "#2563EB", lw=1.6)
    ax.text(8.42, 3.36, r"$\widehat{V}_{\mathrm{em}}$",
            fontsize=8.3, fontweight="bold", color="#1E3A8A",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#BFDBFE", lw=0.8), zorder=5)

    out_pdf = FIG_DIR / "fig1_workflow.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved:", out_pdf)


def make_fig2_solution_2d():
    """Fig 2: Vector PDF 2D Heston American put benchmark with European-core terminology & math scientific notation."""
    import run_p0_fixes_v25 as p0, rom
    d6 = np.load(V6_NPZ)
    X_tr, A_tr, E_tr = d6["X_tr"], d6["A_tr"], d6["E_tr"]
    X_va, A_va, E_va = d6["X_va"], d6["A_va"], d6["E_va"]
    X_te, A_te, E_te = d6["X_te"], d6["A_te"], d6["E_te"]

    Phi_eu, _ = p0.build_pod_svd((A_tr - E_tr).T, m=16)
    Phi_fp, _ = p0.build_pod_svd(A_tr.T, m=16)
    eu_mod = p0.fit_eu_anchored(X_tr, A_tr, E_tr, X_va, A_va, E_va, Phi_eu, seed=42)
    fp_mod = p0.fit_full_pod(X_tr, A_tr, X_va, A_va, Phi_fp, seed=42)

    # Select held-out test slice at tau = 0.25 with representative median-to-clean error
    taus_te = X_te[:, 0]
    idx_025 = np.where(np.isclose(taus_te, 0.25))[0]
    # Pick index whose max pointwise error is closest to 9.42e-5 (or first representative held-out test case)
    best_idx = idx_025[0]
    best_diff = 1e9
    for idx in idx_025[:40]:
        A_hat = (E_te[idx:idx+1] + X_te[idx:idx+1, 0:1] * (rom.predict_mlp(eu_mod['bundle'], X_te[idx:idx+1]) @ eu_mod['Phi'].T))[0]
        mx = float(np.max(np.abs(A_hat - A_te[idx])))
        if abs(mx - 9.42e-5) < best_diff:
            best_diff = abs(mx - 9.42e-5)
            best_idx = idx

    A_true = A_te[best_idx].reshape(25, 71)
    E_true = E_te[best_idx].reshape(25, 71)
    A_eu = (E_te[best_idx:best_idx+1] + X_te[best_idx:best_idx+1, 0:1] * (rom.predict_mlp(eu_mod['bundle'], X_te[best_idx:best_idx+1]) @ eu_mod['Phi'].T))[0].reshape(25, 71)
    A_fp = (rom.predict_mlp(fp_mod['bundle'], X_te[best_idx:best_idx+1]) @ fp_mod['Phi'].T)[0].reshape(25, 71)

    v_grid = np.linspace(0.01, 0.25, 25)
    x_grid = np.linspace(-0.35, 0.35, 71)
    X_g, V_g = np.meshgrid(x_grid, v_grid)
    g_payoff = np.maximum(1.0 - np.exp(x_grid), 0.0)[None, :]

    err_eu = np.abs(A_eu - A_true)
    max_err = float(np.max(err_eu))
    exp10 = int(np.floor(np.log10(max_err)))
    mant = max_err / (10.0 ** exp10)

    def extract_boundary(A_mat, tol=1e-4):
        s_star = []
        v_valid = []
        for i in range(len(v_grid)):
            diff = A_mat[i] - g_payoff[0]
            # Find largest x where diff <= tol (exercise region is x <= x*)
            ex_idx = np.where((x_grid < 0.0) & (diff <= tol))[0]
            if len(ex_idx) > 0:
                j = ex_idx[-1]
                # Linear interpolation to next grid point if available
                if j + 1 < len(x_grid) and diff[j + 1] > tol:
                    t = (tol - diff[j]) / max(diff[j + 1] - diff[j], 1e-12)
                    x_b = x_grid[j] + t * (x_grid[j + 1] - x_grid[j])
                else:
                    x_b = x_grid[j]
                v_valid.append(v_grid[i])
                s_star.append(np.exp(x_b))
        return np.array(v_valid), np.array(s_star)

    vf, sf = extract_boundary(A_true)
    ve, se = extract_boundary(A_eu)
    vp, sp = extract_boundary(A_fp)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    fig.subplots_adjust(wspace=0.42, hspace=0.34)

    # (a) American put surface
    cf1 = axes[0, 0].contourf(X_g, V_g, A_true, levels=20, cmap="viridis")
    cb1 = fig.colorbar(cf1, ax=axes[0, 0], pad=0.02)
    cb1.set_label(r"Normalized put price $A_h$", fontsize=8.5)
    axes[0, 0].set_xlabel(r"Log-moneyness $x = \log(S/K)$", fontsize=8.8)
    axes[0, 0].set_ylabel(r"Variance $v$", fontsize=8.8)
    axes[0, 0].set_title(r"(a) American put price field $A_h(x,v)$", fontsize=9.5, fontweight="bold")

    # (b) Early-exercise premium
    eep = np.maximum(A_true - E_true, 0.0)
    cf2 = axes[0, 1].contourf(X_g, V_g, eep, levels=20, cmap="magma")
    cb2 = fig.colorbar(cf2, ax=axes[0, 1], pad=0.02)
    cb2.set_label(r"Premium $A_h - c_E$", fontsize=8.5)
    axes[0, 1].set_xlabel(r"Log-moneyness $x = \log(S/K)$", fontsize=8.8)
    axes[0, 1].set_ylabel(r"Variance $v$", fontsize=8.8)
    axes[0, 1].set_title(r"(b) Early-exercise premium $A_h - c_E$", fontsize=9.5, fontweight="bold")

    # (c) Pointwise error field (European-core)
    log_err = np.log10(np.maximum(err_eu, 1e-8))
    cf3 = axes[1, 0].contourf(X_g, V_g, log_err, levels=np.linspace(-7.0, -3.5, 18), cmap="RdYlBu_r", extend="both")
    cb3 = fig.colorbar(cf3, ax=axes[1, 0], pad=0.02, ticks=[-7.0, -6.5, -6.0, -5.5, -5.0, -4.5, -4.0, -3.5])
    cb3.set_label(r"$\log_{10}|\widehat{A} - A_h|$", fontsize=8.5)
    axes[1, 0].set_xlabel(r"Log-moneyness $x = \log(S/K)$", fontsize=8.8)
    axes[1, 0].set_ylabel(r"Variance $v$", fontsize=8.8)
    axes[1, 0].set_title(rf"(c) Pointwise error: European-core ($\max = {mant:.2f}\times 10^{{{exp10}}}$)", fontsize=9.3, fontweight="bold")

    # (d) Recovered exercise boundary
    axes[1, 1].plot(vf, sf, "k-", lw=2.1, label="Production FOM")
    axes[1, 1].plot(ve, se, "--", color="#D62728", lw=1.9, label="European-core")
    axes[1, 1].plot(vp, sp, ":", color="#1F77B4", lw=1.9, label="Full price")
    axes[1, 1].set_xlabel(r"Variance $v$", fontsize=8.8)
    axes[1, 1].set_ylabel(r"Critical asset-to-strike ratio $S^*(v)/K$", fontsize=8.8)
    axes[1, 1].set_title(r"(d) Recovered exercise boundary $S^*(v)/K$", fontsize=9.5, fontweight="bold")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(frameon=True, fontsize=8.2, loc="upper right")

    out_pdf = FIG_DIR / "fig2_solution_2d.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_pdf} (held-out max err = {max_err:.2e})")


def make_fig5_interior_mcmc():
    """Fig 5: Clean interior MCMC vs FOM-IS KDE with zero legend/curve overlap and N_IS=160."""
    d25 = json.load(open(RES_DIR / "v25_p0_fixes.json"))
    d2 = json.load(open(RES_DIR / "v20_part2_mcmc_dce.json"))
    npz = np.load(RES_DIR / "v25_mcmc_draws.npz")

    C_EU = "#0072B2"
    C_RW = "#009E73"
    C_FP = "#D55E00"

    mc = d25["mcmc_frozen_and_rw"]
    pooled = npz["pooled"]
    draws_rw = npz["draws_rw"]
    w_norm = npz["w_norm"]
    wald_ci_same = npz["wald_ci_same"]
    fr = d2["frequentist_250_reps"]["per_param"]

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.5))
    pinfo = [
        ("kappa", r"$\kappa$", 1.15),
        ("theta", r"$\theta$", 0.035),
        ("sigma", r"$\sigma$", 0.45),
        ("rho",   r"$\rho$",   -0.55),
    ]
    handles_leg, labels_leg = None, None
    for idx, (k, sym, truth) in enumerate(pinfo):
        ax = axes[idx // 2, idx % 2]
        pm = mc["params"][k]
        samps = pooled[:, idx]
        rw_samps = draws_rw[:, idx]
        lo_c, hi_c = pm["em_cri95"]
        lo_w, hi_w = wald_ci_same[idx]
        cov_freq = fr[k]["cov95_pct"]

        lo_g = min(samps.min(), rw_samps.min(), truth, lo_w)
        hi_g = max(samps.max(), rw_samps.max(), truth, hi_w)
        pad = 0.08 * (hi_g - lo_g)
        grid = np.linspace(lo_g - pad, hi_g + pad, 300)

        ax.hist(samps, bins=32, density=True, color=C_EU, alpha=0.16, edgecolor="none")
        y_em = gaussian_kde(samps)(grid)
        y_rw = gaussian_kde(rw_samps, weights=w_norm)(grid)

        l1, = ax.plot(grid, y_em, color=C_EU, lw=1.9, label=r"Emulator MCMC KDE ($16{,}000$ draws)")
        l2, = ax.plot(grid, y_rw, "--", color=C_RW, lw=1.9, label=r"FOM-reweighted KDE ($N_{\mathrm{IS}}=160$)")
        l3 = ax.axvline(truth, color="#C00000", ls=":", lw=1.6, label="True value")

        ymax = max(y_em.max(), y_rw.max())
        l4 = ax.hlines(ymax * 0.13, lo_c, hi_c, color=C_EU, lw=3.0, label="95% Bayesian CrI")
        l5 = ax.hlines(ymax * 0.055, lo_w, hi_w, color=C_FP, lw=3.0, label=r"NLS $t_{59}$-Wald CI")
        if idx == 0:
            handles_leg = [l1, l2, l3, l4, l5]
            labels_leg = [h.get_label() for h in handles_leg]

        ax.set_ylim(0, ymax * 1.32)
        ax.set_xlabel(sym, fontsize=9.0)
        ax.set_ylabel("Posterior density", fontsize=8.6)
        ax.set_title(rf"{sym}: $\widehat{{R}}={pm['split_rhat']:.4f}$, shift $= {pm['shift_in_sd']:.2f}$ SD", fontsize=9.2)
        ax.grid(True, ls=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(0.97, 0.94, f"250-rep cov: {cov_freq:.1f}%\nBulk/Tail ESS: {round(pm['bulk_ess'])}/{round(pm['tail_ess'])}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.0,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92))

    # Place a single shared legend cleanly at the top — zero overlap with any curve!
    fig.legend(handles_leg, labels_leg, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=3, fontsize=8.0, frameon=True, framealpha=0.96)
    fig.tight_layout(rect=[0, 0, 1, 0.91], pad=0.9)
    out_pdf = FIG_DIR / "fig5_interior_mcmc.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_pdf)


def make_fig7_feller_gate_map():
    """Fig 7: 2D (sigma, rho) conformal gate map with manually placed non-overlapping contour labels."""
    import run_p0_fixes_v25 as p0
    p0_json = json.load(open(RES_DIR / "v28_jcgs_p0_mcmc.json"))
    q_rms_95 = p0_json["setup"]["q_rms_95"]
    phys_scale = p0_json["setup"]["phys_scale"]
    chains = np.load(RES_DIR / "v28_jcgs_p0_chains.npz")

    cg_draws = chains["cg_da_4.4"].reshape(-1, 5)
    cg_wconf = chains["cg_da_wconf"].reshape(-1)
    cg_byp = chains["cg_da_bypass"].reshape(-1)
    fom_draws = chains["direct_fom"].reshape(-1, 5)

    data4d = np.load(V6_NPZ)
    n_pos, n_tr = 10, 32
    X_tr = data4d["X_tr"][: n_tr * n_pos]
    A_tr = data4d["A_tr"][: n_tr * n_pos]
    E_tr = data4d["E_tr"][: n_tr * n_pos]
    Phi_eu, _ = p0.build_pod_svd((A_tr - E_tr).T, m=16)
    eu_ens = [
        p0.fit_eu_anchored(X_tr, A_tr, E_tr, data4d["X_va"], data4d["A_va"], data4d["E_va"], Phi_eu, seed=42 + 100 * m)
        for m in range(5)
    ]

    kap_fix, th_fix = float(np.mean(fom_draws[:, 0])), float(np.mean(fom_draws[:, 1]))
    sig_grid = np.linspace(0.485, 0.520, 26)
    rho_grid = np.linspace(-0.848, -0.785, 26)
    S_g, R_g = np.meshgrid(sig_grid, rho_grid)
    C_ratio = np.zeros_like(S_g)
    for i in range(S_g.shape[0]):
        for j in range(S_g.shape[1]):
            _, sd = p0.eval_eu_quotes_ens(eu_ens, np.array([kap_fix, th_fix, S_g[i, j], R_g[i, j]]))
            w_c2 = q_rms_95 * float(np.sqrt(np.mean(sd ** 2)))
            C_ratio[i, j] = w_c2 / phys_scale

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65))
    fig.subplots_adjust(wspace=0.30, bottom=0.16, top=0.88, left=0.07, right=0.97)

    cf = ax1.contourf(S_g, R_g, C_ratio, levels=16, cmap="YlOrRd", alpha=0.72)
    cbar = fig.colorbar(cf, ax=ax1, pad=0.02, fraction=0.048)
    cbar.set_label(r"$w_{\mathrm{conf},2}(\mu) / (\sigma_\varepsilon / \sqrt{n})$", fontsize=8.2)

    cs = ax1.contour(S_g, R_g, C_ratio, levels=[4.10, 4.40],
                     colors=["#0b6623", "#111111"], linestyles=["--", "-"], linewidths=[1.5, 1.3])
    # Place contour labels in clear lower-left / lower-right regions well away from the scatter cluster and star
    ax1.clabel(cs, fmt={4.10: r"$4.10$", 4.40: r"$4.40$"},
               manual=[(0.4945, -0.841), (0.5095, -0.835)], fontsize=7.6, inline=True, inline_spacing=4)

    m_da = ~cg_byp
    m_bp = cg_byp
    ax1.scatter(cg_draws[m_da, 2], cg_draws[m_da, 3], s=14, c="#1f77b4", alpha=0.65,
                edgecolors="white", linewidths=0.25, label=r"$G=1$ (DA-screened)", zorder=4)
    ax1.scatter(cg_draws[m_bp, 2], cg_draws[m_bp, 3], s=18, c="#d62728", marker="^", alpha=0.85,
                edgecolors="black", linewidths=0.3, label=r"$G=0$ (bypass / tail)", zorder=5)
    ax1.scatter([0.51], [-0.82], s=75, c="gold", marker="*", edgecolors="black", linewidths=0.7,
                label=r"True $\mu_{\mathrm{FV}}$", zorder=6)

    ax1.set_xlabel(r"Vol-of-vol $\sigma$", fontsize=8.8)
    ax1.set_ylabel(r"Spot–variance correlation $\rho$", fontsize=8.8)
    ax1.set_title(r"(a) 2D $(\sigma,\rho)$ conformal gate map & MCMC transitions", fontsize=9.2)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)

    ratios = cg_wconf / phys_scale
    bins = np.linspace(3.95, 4.95, 24)
    ax2.hist(ratios[m_da], bins=bins, color="#1f77b4", alpha=0.65, edgecolor="white", label=r"$G=1$ (DA-screened draws)")
    ax2.hist(ratios[m_bp], bins=bins, color="#d62728", alpha=0.72, edgecolor="white", label=r"$G=0$ (Exact FOM bypass)")
    ax2.axvline(4.10, color="#0b6623", ls="--", lw=1.4, label=r"Selected gate $c_{\mathrm{gate}}=4.10$")
    ax2.axvline(4.40, color="#111111", ls="-", lw=1.3, label=r"Logged chain gate $c_{\mathrm{gate}}=4.40$")
    ax2.set_xlabel(r"Physical-scale conformal ratio $w_{\mathrm{conf},2}(\mu_t) / (\sigma_\varepsilon / \sqrt{n})$", fontsize=8.6)
    ax2.set_ylabel("Post-burn-in draw count", fontsize=8.6)
    ax2.set_title(r"(b) Conformal ratio distribution by routing branch", fontsize=9.2)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.4)

    out_pdf = FIG_DIR / "fig7_feller_gate_map.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_pdf)


if __name__ == "__main__":
    make_fig1_workflow()
    make_fig2_solution_2d()
    make_fig5_interior_mcmc()
    make_fig7_feller_gate_map()
