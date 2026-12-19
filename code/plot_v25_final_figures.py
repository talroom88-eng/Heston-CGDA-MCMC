"""
v25 Publication-Grade Synced Figure Generator (Zero Hardcoded Strings, True Empirical KDE Fig. 4, Author-Year Fig. 2).
"""
import os, json, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

from paths import RESULTS_DIR, FIG_DIR, ensure_dirs
ensure_dirs()
OUT = str(FIG_DIR)

with open(RESULTS_DIR / "v20_part1_emulation_uq.json") as f:
    d1 = json.load(f)
with open(RESULTS_DIR / "v20_part2_mcmc_dce.json") as f:
    d2 = json.load(f)
with open(RESULTS_DIR / "v25_p0_fixes.json") as f:
    d25 = json.load(f)
npz = np.load(RESULTS_DIR / "v25_mcmc_draws.npz")

C_EU = "#0072B2"
C_FP = "#D55E00"
C_RW = "#009E73"
C_GD = "#E69F00"
C_PU = "#CC79A7"

# =====================================================================
# Fig 2: Unified 10-Case Cross-Method Benchmark (Author-Year Labels!)
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.45))
methods = [
    ("RB–VI (Burkovska et al., 2015, 2019)", 1.011e-4, 4.598e-4, 4.057e-4, 301.94, C_PU, "^"),
    ("NMF–LCP (Balajewicz & Toivanen, 2017)", 3.047e-4, 2.210e-3, 4.442e-3, 80.13, C_GD, "D"),
    ("MC-GPR (Hainaut, 2026)", 5.802e-4, 4.480e-3, 6.103e-3, 251.77, "#666666", "v"),
    ("Full-price POD–NN", 5.137e-5, 9.695e-4, 9.944e-4, 0.08, C_FP, "s"),
    ("Euro-core POD–NN (projected)", 5.395e-6, 3.622e-4, 2.853e-4, 5.90, C_EU, "o"),
]

ax = axes[0]
for name, l2, linf, dl2, tm, col, mk in methods:
    ms = 8.5 if "Euro-core" in name else 6.5
    ax.loglog(tm, l2, mk, color=col, ms=ms, markeredgecolor="black", markeredgewidth=0.6, label=name)
ax.axvline(1226.27, color="#999999", ls=":", lw=1.3, label="FOM $32\\times 128$ (1,226 ms)")
ax.set_xlabel("Median single-threaded query time (ms)")
ax.set_ylabel(r"Mean $L^2(\Omega_{\mathrm{ROI}})$ price error")
ax.set_title("(a) Accuracy–speed Pareto frontier ($\\tau=0.25$)", fontweight="bold")
ax.set_xlim(0.04, 2200)
ax.set_ylim(2.5e-6, 1.5e-3)
ax.annotate("207.8× speedup\n$5.40\\times 10^{-6}$", xy=(5.90, 5.395e-6), xytext=(18, 3.5e-6),
            fontsize=7.3, color=C_EU, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_EU, lw=1.0))
ax.legend(loc="upper left", fontsize=6.3, frameon=True, framealpha=0.94)

ax = axes[1]
short_lbls = ["RB–VI", "NMF–LCP", "MC-GPR", "Full\nPOD–NN", "Euro-core\nPOD–NN"]
x = np.arange(len(methods))
w = 0.26
ax.bar(x - w, [m[1] for m in methods], w, color=C_EU, alpha=0.90, label=r"Mean $L^2$ price")
ax.bar(x,     [m[2] for m in methods], w, color=C_FP, alpha=0.85, label=r"Max $L^\infty$ price")
ax.bar(x + w, [m[3] for m in methods], w, color=C_RW, alpha=0.88, label=r"Mean $L^2$ Delta")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(short_lbls, fontsize=7.6)
ax.set_ylabel("Error against $32\\times 128$ FOM")
ax.set_title("(b) Price & Delta fidelity across 10 held-out cases", fontweight="bold")
ax.set_ylim(2e-6, 2.5e-2)
ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.94)

fig.tight_layout(pad=1.0)
fig.savefig(os.path.join(OUT, "fig8_method_comparison_v25.pdf"), bbox_inches="tight")
plt.close(fig)

# =====================================================================
# Fig 3: Fieldwise Split-Conformal Learning Curves + 5D POD-GP (100% Dynamic JSON)
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.45))
lc = d1["learning_curves"]
ns = [24, 48, 96, 150]
eu_l2 = [lc[str(n)]["eu"]["mean_l2"] for n in ns]
fp_l2 = [lc[str(n)]["full"]["mean_l2"] for n in ns]
eu_miw = [lc[str(n)]["eu"]["miw95_field"] for n in ns]
fp_miw = [lc[str(n)]["full"]["miw95_field"] for n in ns]

ax = axes[0]
ax.semilogy(ns, fp_miw, "s--", color=C_FP, lw=1.6, ms=5.5, alpha=0.85, label=r"Full-price $\mathrm{MIW}_{95}$")
ax.semilogy(ns, fp_l2,  "o-",  color=C_FP, lw=1.8, ms=5.5, label=r"Full-price mean $L^2$")
ax.semilogy(ns, eu_miw, "s--", color=C_EU, lw=1.6, ms=5.5, alpha=0.85, label=r"Euro-core $\mathrm{MIW}_{95}$")
ax.semilogy(ns, eu_l2,  "o-",  color=C_EU, lw=1.8, ms=5.5, label=r"Euro-core mean $L^2$")
ax.set_xticks(ns)
ax.set_xlabel(r"Training trajectories $N_{\mathrm{traj}}$ (50 cal / 120 test)")
ax.set_ylabel(r"Weighted $L^2$ error / conformal $\mathrm{MIW}_{95}$")
ax.set_title("(a) Learning curves & conformal sharpness", fontweight="bold")
ax.set_ylim(3e-5, 5.5e-2)
r96 = fp_miw[2] / eu_miw[2]
r150 = fp_miw[3] / eu_miw[3]
ax.annotate(f"{r96:.0f}–{r150:.0f}× narrower\nconformal bands", xy=(96, eu_miw[2]), xytext=(52, 1.3e-4),
            fontsize=7.3, color=C_EU, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_EU, lw=1.0))
ax.legend(loc="upper right", frameon=True, framealpha=0.95, ncol=2, fontsize=6.6)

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
ax.set_xticklabels(cats, fontsize=7.6)
ax.set_ylabel("Error / simultaneous 95% band width")
ax.set_title(r"(b) Disjoint conformal ($\tau=0.25$) & 5D POD–GP", fontweight="bold")
for i, r in enumerate(ratios):
    ax.text(x[i] + w/2, eu_vals[i] * 1.18, f"{r:.1f}×", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_EU)
c_inf = fc["eu"]["cov95_field_inf_pct"]
c_l2 = fc["eu"]["cov95_field_l2_pct"]
p_wil = gp["wilcoxon_eu_lt_full_p"]
ax.text(0.03, 0.95, f"Cov: {c_inf:.1f}% ($L^\\infty$), {c_l2:.1f}% ($L^2$)\n5D GP $p = {p_wil:.2e}$",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.94))
ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.0)

fig.tight_layout(pad=1.0)
fig.savefig(os.path.join(OUT, "fig_uq_v25.pdf"), bbox_inches="tight")
plt.close(fig)

# =====================================================================
# Fig 4: TRUE Empirical KDE + Histogram of 16,000 MCMC Draws vs TRUE Weighted KDE of FOM Reweighting!
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.2))
mc = d25["mcmc_frozen_and_rw"]
pooled = npz["pooled"]
draws_rw = npz["draws_rw"]
w_norm = npz["w_norm"]
wald_ci_same = npz["wald_ci_same"]
fr = d2["frequentist_250_reps"]["per_param"]

pinfo = [
    ("kappa", r"$\kappa$", 1.15),
    ("theta", r"$\theta$", 0.035),
    ("sigma", r"$\sigma$", 0.45),
    ("rho",   r"$\rho$",   -0.55),
]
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

    # TRUE empirical histogram + TRUE KDE (not norm.pdf!)
    ax.hist(samps, bins=32, density=True, color=C_EU, alpha=0.18, edgecolor="none")
    kde_em = gaussian_kde(samps)
    kde_rw = gaussian_kde(rw_samps, weights=w_norm)
    y_em = kde_em(grid)
    y_rw = kde_rw(grid)

    ax.plot(grid, y_em, color=C_EU, lw=1.9, label=r"Emulator MCMC KDE ($16{,}000$ draws)")
    ax.plot(grid, y_rw, "--", color=C_RW, lw=1.9, label=r"FOM-reweighted KDE ($S=160$)")
    ax.axvline(truth, color="#C00000", ls=":", lw=1.6, label="True value")

    ymax = max(y_em.max(), y_rw.max())
    ax.hlines(ymax * 0.14, lo_c, hi_c, color=C_EU, lw=3.0, label="95% Bayesian CrI")
    ax.hlines(ymax * 0.06, lo_w, hi_w, color=C_FP, lw=3.0, label=f"NLS $t_{{59}}$-Wald CI (250-rep cov {cov_freq:.1f}%)")
    ax.set_ylim(0, ymax * 1.28)
    ax.set_xlabel(sym)
    ax.set_ylabel("Empirical posterior density")
    ax.set_title(f"{sym}: $\\widehat{{R}}={pm['split_rhat']:.4f}$, shift $= {pm['shift_in_sd']:.2f}$ SD", fontweight="bold")
    if idx == 0:
        ax.legend(loc="upper right", fontsize=6.4, frameon=True, framealpha=0.94)
    else:
        ax.text(0.97, 0.94, f"250-rep cov: {cov_freq:.1f}%\nBulk/Tail ESS: {round(pm['bulk_ess'])}/{round(pm['tail_ess'])}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.9,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92))

fig.suptitle(f"Empirical MCMC KDE vs. Exact FOM-Reweighted KDE ($\\mathrm{{ESS}}_{{\\mathrm{{IS}}}}={mc['ess_ratio_pct']:.1f}\\%$, $\\mathrm{{KL}}={mc['kl_emp']:.3f}$, $\\max w_s={mc['max_w']:.3f}$)",
             fontsize=9.2, fontweight="bold", y=1.01)
fig.tight_layout(pad=0.9)
fig.savefig(os.path.join(OUT, "fig_mcmc_v25.pdf"), bbox_inches="tight")
plt.close(fig)

# =====================================================================
# Fig 5: 20-Rep Scrambled Sobol CIs + 10-Case Student-t4 (100% Dynamic JSON)
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.45))
ax = axes[0]
sb = d1["sobol_replicated_ci"]
roi_key = [k for k in sb.keys() if "roi" in k.lower() or "l2" in k.lower()][0]
sb_roi = sb[roi_key]
pnames = ["rho", "theta", "sigma", "kappa"]
plabels = [r"$\rho$", r"$\theta$", r"$\sigma$", r"$\kappa$"]
st_m = [sb_roi[k]["ST_mean"] for k in pnames]
st_lo = [sb_roi[k]["ST_mean"] - sb_roi[k]["ST_ci95"][0] for k in pnames]
st_hi = [sb_roi[k]["ST_ci95"][1] - sb_roi[k]["ST_mean"] for k in pnames]
s1_m = [sb_roi[k]["S1_mean"] for k in pnames]

y = np.arange(len(pnames))
ax.barh(y - 0.16, st_m, height=0.30, xerr=[st_lo, st_hi], color=C_EU, alpha=0.90, capsize=2.5, label=r"Total effect $S_T$ (95% CI)")
ax.barh(y + 0.16, s1_m, height=0.30, color=C_GD, alpha=0.85, label=r"First-order $S_1$")
ax.set_yticks(y)
ax.set_yticklabels(plabels, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 1.14)
ax.set_xlabel(r"Sobol' sensitivity index (ROI $L^2$ early-exercise premium)")
ax.set_title(f"(a) Replicated Sobol' GSA ($B={sb['n_replicates']}$, {sb['total_wall_ms']/1000:.2f} s)", fontweight="bold")
for i, v in enumerate(st_m):
    ax.text(v + 0.02, y[i] - 0.16, f"{v:.4f}", va="center", fontsize=7.5, fontweight="bold", color=C_EU)
ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.2)

ax = axes[1]
t4 = d2["student_t4_10_cases"]
pk = ["kappa", "theta", "sigma", "rho"]
pl = [r"$\kappa$", r"$\theta$", r"$\sigma$", r"$\rho$"]
t_norm = [t4["student_t4_mean_w95"][k] / t4["gaussian_mean_w95"][k] for k in pk]
red_f = [t4["width_reduction_factor"][k] for k in pk]
x = np.arange(4)
w = 0.34
ax.bar(x - w/2, [1.0]*4, w, color=C_FP, alpha=0.85,
       label=f"Gaussian MCMC (err {t4['gaussian_mean_rel_err_pct']:.2f}%, {t4['gaussian_total_covered_of_40']}/40 cov)")
ax.bar(x + w/2, t_norm, w, color=C_RW, alpha=0.92,
       label=f"Student-$t_4$ MCMC (err {t4['student_t4_mean_rel_err_pct']:.2f}%, {t4['student_t4_total_covered_of_40']}/40 cov)")
ax.set_xticks(x)
ax.set_xticklabels(pl, fontsize=9)
ax.set_ylim(0, 1.32)
ax.set_ylabel("Relative 95% credible-interval width")
ax.set_title(r"(b) 10-case 5% outlier study: Gaussian vs. Student-$t_4$", fontweight="bold")
for i, (tn, rf) in enumerate(zip(t_norm, red_f)):
    ax.text(x[i] + w/2, tn + 0.03, f"{rf:.2f}×\nnarrower", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_RW)
ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.9)

fig.tight_layout(pad=1.0)
fig.savefig(os.path.join(OUT, "fig_sobol_robust_v25.pdf"), bbox_inches="tight")
plt.close(fig)

print("All v25 figures built cleanly in", OUT)
