"""Generate JCGS P0 2-panel vector figure: physical-scale tau_gate sweep & 4-method Pareto."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import RESULTS_DIR, FIG_DIR

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.8,
    "axes.titlesize": 9.2,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

data = json.load(open(RESULTS_DIR / "v28_jcgs_p0_mcmc.json"))
sw = data["tau_sweep"]
m4 = data["main_4way"]

# Ordered sweep keys
keys = ["c_0.0", "c_4.1", "c_4.25", "c_4.4", "c_4.6", "c_4.8", "c_inf"]
labels = ["0\n(FOM)", "4.10", "4.25", "4.40", "4.60", "4.80", r"$\infty$" + "\n(DA)"]
x = np.arange(len(keys))

byp = [sw[k]["gate_bypass_pct"] for k in keys]
fom = [sw[k]["fom_pct"] for k in keys]
s2 = [np.nan if k == "c_0.0" else sw[k]["s2_acc_pct"] for k in keys]
acc = [sw[k]["overall_acc_pct"] for k in keys]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55), dpi=300)
fig.subplots_adjust(wspace=0.28, bottom=0.18, top=0.88, left=0.07, right=0.98)

# Panel (a): Physical-scale tau_gate sweep
ax1.axvline(1.0, color="#2ca02c", ls="--", lw=1.1, alpha=0.75, zorder=1)
ax1.plot(x, byp, "o-", color="#1f77b4", lw=1.6, ms=5.0, label="Gate bypass (%)")
ax1.plot(x, fom, "s--", color="#ff7f0e", lw=1.5, ms=4.8, label="FOM calls / step (%)")
ax1.plot(x[1:], s2[1:], "^-", color="#2ca02c", lw=1.6, ms=5.2, label="Stage-2 acc. (%)")
ax1.plot(x, acc, "d:", color="#d62728", lw=1.4, ms=4.6, label="Overall acc. (%)")
ax1.annotate(
    "Peak efficiency\n($c_{\\mathrm{gate}}=4.10$)",
    xy=(1.0, 58.3), xytext=(2.15, 76.0),
    fontsize=7.4, color="#1a6b1a", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.0),
)
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_xlabel(r"Physical-scale gate $c_{\mathrm{gate}} = \tau_{\mathrm{gate}} / (\sigma_\varepsilon / \sqrt{n})$")
ax1.set_ylabel("Percentage (%)")
ax1.set_ylim(-3, 106)
ax1.grid(True, ls=":", alpha=0.45)
ax1.legend(loc="center right", frameon=True, framealpha=0.92)
ax1.set_title(r"(a) Physical-scale $\tau_{\mathrm{gate}}$ sweep ($\mu_{\mathrm{FV}}$, Feller $= 0.195$)")

# Panel (b): 4-method comparison (ESS/100 FOM vs max split-Rhat)
methods = [
    ("Direct FOM MH\n($G\\equiv 0$)", m4["direct_fom"], "#7f7f7f", "s"),
    ("Plain Euro DA\n(Christen & Fox)", m4["plain_da"], "#d62728", "v"),
    ("Adaptive DA\n(Sherlock et al.)", m4["ada_da"], "#ff7f0e", "D"),
    ("CG-DA-MCMC\n($c_{\\mathrm{gate}}=4.10$)", sw["c_4.1"], "#1f77b4", "o"),
]
ess_fom = [m[1]["ess_per_100_fom"] for m in methods]
rhats = [m[1]["max_rhat_4d"] for m in methods]
ess_sec = [m[1]["ess_per_sec"] for m in methods]

for (name, d, col, mk), ef, rh, es in zip(methods, ess_fom, rhats, ess_sec):
    ms = 8.5 if "CG-DA" in name else 6.8
    ax2.scatter([ef], [rh], color=col, marker=mk, s=ms**2, zorder=4, edgecolors="black", linewidths=0.6)

# Non-overlapping annotations
offsets = {
    "Direct FOM MH\n($G\\equiv 0$)": (0.28, 0.03),
    "Plain Euro DA\n(Christen & Fox)": (0.28, -0.02),
    "Adaptive DA\n(Sherlock et al.)": (0.28, -0.05),
    "CG-DA-MCMC\n($c_{\\mathrm{gate}}=4.10$)": (-2.45, 0.05),
}
for (name, d, col, mk), ef, rh, es in zip(methods, ess_fom, rhats, ess_sec):
    dx, dy = offsets[name]
    txt = f"{name}\n({es:.3f} ESS/s)"
    ax2.annotate(
        txt, xy=(ef, rh), xytext=(ef + dx, rh + dy),
        fontsize=7.3, color=col, fontweight="bold" if "CG-DA" in name else "normal",
        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
    )

ax2.axhline(1.20, color="#2ca02c", ls=":", lw=1.0, alpha=0.7)
ax2.text(2.15, 1.215, r"$\widehat{R}=1.20$", fontsize=7.2, color="#2ca02c")
ax2.set_xlabel("Cost-normalized efficiency (Bulk ESS per 100 FOM calls)")
ax2.set_ylabel(r"Max 4D split-$\widehat{R}$ (lower is better)")
ax2.set_xlim(1.8, 9.6)
ax2.set_ylim(1.12, 1.82)
ax2.grid(True, ls=":", alpha=0.45)
ax2.set_title("(b) Efficiency vs. convergence at Feller-violating corner")

out_pdf = FIG_DIR / "fig_jcgs_p0_sweep.pdf"
out_png = "/tmp/fig_jcgs_p0_sweep.png"
fig.savefig(out_pdf, bbox_inches="tight")
fig.savefig(out_png, bbox_inches="tight", dpi=180)
print("Saved:", out_pdf)
