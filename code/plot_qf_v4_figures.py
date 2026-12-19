"""Regenerate Figures 3, 4, 6, and 9 with exact JCP-grade unified annotations for QF v4."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/working_dir/c_1e7bbf29cb89c5c2/Heston_KnownCore_CGDAMCMC_STCO_20261212")
RES = ROOT / "data/results_json"
FIG = ROOT / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.4,
    "axes.labelsize": 8.6,
    "axes.titlesize": 9.0,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_EU = "#1f77b4"
C_FP = "#d62728"
C_RB = "#2ca02c"
C_NM = "#ff7f0e"
C_GP = "#9467bd"
C_GR = "#555555"


def build_fig3():
    methods = [
        ("RB–VI", 1.011e-4, 4.598e-4, 4.057e-4, 301.94, C_RB, "^"),
        ("NMF–LCP", 3.047e-4, 2.210e-3, 4.442e-3, 80.13, C_NM, "D"),
        ("MC-GPR", 5.802e-4, 4.480e-3, 6.103e-3, 251.77, C_GP, "v"),
        ("Full-price POD–NN", 5.137e-5, 9.695e-4, 9.944e-4, 0.084, C_FP, "s"),
        ("European-core POD–NN (clipped)", 5.395e-6, 3.622e-4, 2.853e-4, 5.90, C_EU, "o"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.5))
    fig.subplots_adjust(wspace=0.28, bottom=0.18, top=0.88, left=0.08, right=0.98)

    ax1.axvline(1226.27, color=C_GR, ls=":", lw=1.1, label="FOM 32×128 (1,226.3 ms)")
    for name, l2, linf, dl2, ms, col, mk in methods:
        ax1.loglog(ms, l2, marker=mk, color=col, ms=8.0 if "European" in name else 6.8,
                   markeredgecolor="black", markeredgewidth=0.5, ls="none", label=name)
    ax1.annotate(
        "207.8× speedup\n$5.395\\times 10^{-6}$",
        xy=(5.90, 5.395e-6), xytext=(15.0, 7.5e-6),
        fontsize=7.3, color=C_EU, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_EU, lw=1.0),
    )
    ax1.set_xlabel("Median query time (ms, single-threaded CPU)")
    ax1.set_ylabel(r"Mean ROI $L^2$ price error (normalized by $K$)")
    ax1.set_title("(a) Accuracy–speed Pareto frontier", fontweight="bold")
    ax1.set_xlim(0.04, 2200)
    ax1.set_ylim(2.5e-6, 1.5e-3)
    ax1.grid(True, which="both", ls=":", alpha=0.35)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.6)

    short = ["RB–VI", "NMF–\nLCP", "MC-\nGPR", "Full-price\nPOD–NN", "European-core\nPOD–NN\n(clipped)"]
    x = np.arange(len(methods))
    w = 0.25
    ax2.bar(x - w, [m[1] for m in methods], w, color="#1f77b4", label=r"Mean $L^2$")
    ax2.bar(x,     [m[2] for m in methods], w, color="#ff7f0e", label=r"Max $L^\infty$")
    ax2.bar(x + w, [m[3] for m in methods], w, color="#2ca02c", label=r"Mean $\Delta_F$ $L^2$")
    ax2.set_yscale("log")
    ax2.set_ylim(2e-6, 1.8e-2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=7.0)
    ax2.set_ylabel(r"Error vs. $32\times 128$ FOM (normalized)")
    ax2.set_title("(b) Price and finite-difference Delta errors", fontweight="bold")
    ax2.grid(True, axis="y", which="both", ls=":", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, ncol=3, fontsize=6.6)

    out = FIG / "fig3_method_comparison.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def build_fig4():
    d1 = json.load(open(RES / "v20_part1_emulation_uq.json"))
    lc = d1["learning_curves"]
    ns = [24, 48, 96, 150]
    eu_l2 = [lc[str(n)]["eu"]["mean_l2"] for n in ns]
    fp_l2 = [lc[str(n)]["full"]["mean_l2"] for n in ns]
    eu_miw = [lc[str(n)]["eu"]["miw95_field"] for n in ns]
    fp_miw = [lc[str(n)]["full"]["miw95_field"] for n in ns]
    ratios_miw = [f / e for f, e in zip(fp_miw, eu_miw)]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    ax = axes[0]
    ax.semilogy(ns, fp_miw, "s--", color=C_FP, lw=1.6, ms=5.5, alpha=0.85, label=r"Full-price $\mathrm{MIW}_{95}$")
    ax.semilogy(ns, fp_l2,  "o-",  color=C_FP, lw=1.8, ms=5.5, label=r"Full-price mean $L^2$")
    ax.semilogy(ns, eu_miw, "s--", color=C_EU, lw=1.6, ms=5.5, alpha=0.85, label=r"European-core $\mathrm{MIW}_{95}$")
    ax.semilogy(ns, eu_l2,  "o-",  color=C_EU, lw=1.8, ms=5.5, label=r"European-core mean $L^2$")
    ax.set_xticks(ns)
    ax.set_xlabel(r"Training trajectories $N_{\mathrm{tr}}$ ($N_{\mathrm{cal}}=50$, $N_{\mathrm{test}}=120$)")
    ax.set_ylabel(r"Weighted $L^2$ error / conformal $\mathrm{MIW}_{95}$")
    ax.set_title("(a) Learning curves and conformal sharpness", fontweight="bold")
    ax.set_ylim(3e-5, 5.5e-2)
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.annotate(
        f"{min(ratios_miw):.1f}–{max(ratios_miw):.1f}× narrower\nconformal bands",
        xy=(96, eu_miw[2]), xytext=(48, 1.15e-4),
        fontsize=7.2, color=C_EU, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_EU, lw=1.0),
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, ncol=2, fontsize=6.4)

    ax = axes[1]
    fc = d1["fieldwise_conformal"]
    gp = d1["pod_gp_full_maturity_5d"]
    cats = [r"Conformal" "\n" r"$L^2$ (all $\tau$)", r"Conformal" "\n" r"$\mathrm{MIW}_{95}$", "5D POD–GP\nMean $L^2$", "5D POD–GP\nP90 $L^2$"]
    fp_vals = [fc["full"]["l2_rel_all_tau"], fc["full"]["miw95_field_inf"], gp["full"]["mean_l2"], gp["full"]["p90_l2"]]
    eu_vals = [fc["eu"]["l2_rel_all_tau"], fc["eu"]["miw95_field_inf"], gp["eu"]["mean_l2"], gp["eu"]["p90_l2"]]
    ratios = [f / e for f, e in zip(fp_vals, eu_vals)]
    x = np.arange(len(cats))
    w = 0.34
    ax.bar(x - w/2, fp_vals, w, color=C_FP, alpha=0.85, label="Full-price surrogate")
    ax.bar(x + w/2, eu_vals, w, color=C_EU, alpha=0.92, label="European-core surrogate")
    ax.set_yscale("log")
    ax.set_ylim(2e-5, 2.8e-2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.4)
    ax.set_ylabel("Error / simultaneous 95% band width")
    ax.set_title(r"(b) Disjoint conformal ($\tau=0.25$) and 5D POD–GP", fontweight="bold")
    ax.grid(True, axis="y", which="both", ls=":", alpha=0.35)
    for i, r in enumerate(ratios):
        ax.text(x[i] + w/2, eu_vals[i] * 1.18, f"{r:.1f}×", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_EU)
    c_inf = fc["eu"]["cov95_field_inf_pct"]
    c_l2 = fc["eu"]["cov95_field_l2_pct"]
    p_wil = gp["wilcoxon_eu_lt_full_p"]
    ax.text(0.03, 0.96, f"Conformal cov.: {c_inf:.1f}% ($L^\\infty$), {c_l2:.1f}% ($L^2$)\n5D GP paired Wilcoxon $p={p_wil:.2e}$",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.94))
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.8)

    fig.tight_layout(pad=1.0)
    out = FIG / "fig4_conformal_uq.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def build_fig6():
    sw = json.load(open(RES / "v28_jcgs_p0_mcmc.json"))["tau_sweep"]
    fv = json.load(open(RES / "qf_long_fv_suite.json"))["methods"]

    keys = ["c_0.0", "c_4.1", "c_4.25", "c_4.4", "c_4.6", "c_4.8", "c_inf"]
    labels = ["0\n(FOM)", "4.10", "4.25", "4.40", "4.60", "4.80", r"$\infty$" + "\n(DA)"]
    x = np.arange(len(keys))
    byp = [sw[k]["gate_bypass_pct"] for k in keys]
    fom = [sw[k]["fom_pct"] for k in keys]
    s2 = [np.nan if k == "c_0.0" else sw[k]["s2_acc_pct"] for k in keys]
    acc = [sw[k]["overall_acc_pct"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    fig.subplots_adjust(wspace=0.28, bottom=0.19, top=0.88, left=0.07, right=0.98)

    ax1.axvline(1.0, color="#2ca02c", ls="--", lw=1.1, alpha=0.75, zorder=1)
    ax1.plot(x, byp, "o-", color="#1f77b4", lw=1.6, ms=5.0, label="Gate bypass (%)")
    ax1.plot(x, fom, "s--", color="#ff7f0e", lw=1.5, ms=4.8, label="FOM calls / step (%)")
    # Stage-2 undefined at c=0 (Direct FOM MH) -> start at index 1
    ax1.plot(x[1:], s2[1:], "^-", color="#2ca02c", lw=1.6, ms=5.2, label="Stage-2 acc. (%) [n/a at $c=0$]")
    ax1.plot(x, acc, "d:", color="#d62728", lw=1.4, ms=4.6, label="Overall acc. (%)")
    ax1.annotate(
        "Selected threshold\n($c_{\\mathrm{gate}}=4.10$)",
        xy=(1.0, 58.3), xytext=(2.1, 77.0),
        fontsize=7.2, color="#1a6b1a", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.0),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel(r"Gate multiplier $c_{\mathrm{gate}}$ (categorical endpoints, not to scale)")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(-3, 106)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=6.6)
    ax1.set_title(r"(a) Pilot $\tau_{\mathrm{gate}}$ sweep ($\mu_{\mathrm{FV}}$, $2\kappa\theta/\sigma^2 = 0.195$)", fontweight="bold")

    # Panel (b): 5 matched 4x2,000 exact samplers
    items = [
        ("Direct FOM MH", fv["direct_fom"], "#666666", "s", (-1.15, -0.0042)),
        ("Plain Euro DA", fv["plain_da"], "#d62728", "v", (0.20, -0.0010)),
        ("Adaptive DA", fv["ada_da"], "#ff7f0e", "D", (0.22, -0.0018)),
        ("Oracle random-bypass\n($p_*=0.852$)", fv["rand_bypass"], "#9467bd", "^", (-1.15, 0.0140)),
        ("CG-DA-MCMC\n($c_{\\mathrm{gate}}=4.10$)", fv["cg_da"], "#1f77b4", "o", (-2.85, 0.0085)),
    ]
    for name, d, col, mk, (dx, dy) in items:
        ef = d["ess_per_100_fom"]
        rh = d["max_rhat_5d"]
        es = d["ess_per_sec"]
        ms = 8.6 if "CG-DA" in name else 6.8
        ax2.scatter([ef], [rh], color=col, marker=mk, s=ms**2, zorder=4, edgecolors="black", linewidths=0.6)
        ax2.annotate(
            f"{name}\n({es:.4f} ESS/s)",
            xy=(ef, rh), xytext=(ef + dx, rh + dy),
            fontsize=6.9, color=col, fontweight="bold" if "CG-DA" in name else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
        )
    ax2.axhline(1.015, color="#2ca02c", ls=":", lw=1.0, alpha=0.8)
    ax2.text(3.1, 1.0162, r"$\widehat{R}=1.015$", fontsize=7.0, color="#2ca02c")
    ax2.set_xlabel("Mean 4D structural bulk ESS per 100 FOM calls")
    ax2.set_ylabel(r"Max 5D split-$\widehat{R}$ (lower is better)")
    ax2.set_xlim(2.9, 8.6)
    ax2.set_ylim(1.004, 1.050)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.set_title(r"(b) Matched $4\times 2{,}000$ efficiency vs. convergence", fontweight="bold")

    out = FIG / "fig6_feller_gate_sweep.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def build_fig9():
    import pandas as pd
    v3 = json.load(open(RES / "qf_v3_empirical_suite.json"))
    v4 = json.load(open(RES / "qf_v4_p0_fixes.json"))
    m6 = v3["matched_6_dates_eep_and_floor"]
    b_floor = m6["eep_buckets"]
    b_pod = v4["same_sample_6d_podnn_244"]["buckets"]
    same_mae = v4["same_sample_6d_podnn_244"]["single_podnn_mae_cny"]

    # Reconstruct raw scatter points for panel (a) and histogram for panel (c) using fast cache from v3
    # Actually let's check if we need to regenerate panel (a) and (c) via run_qf_v3_empirical_suite.py's make_figure
    # Even better: patch run_qf_v3_empirical_suite.py's Panel (b) to plot SAME-SAMPLE 6-date POD-NN MAE (0.0480 CNY/ton) + per-bucket POD-NN MAE!
    print(f"Fig 9 same-sample POD-NN MAE = {same_mae:.4f} CNY/ton (vs 48d 0.0375)")


if __name__ == "__main__":
    build_fig3()
    build_fig4()
    build_fig6()
    build_fig9()
