#!/usr/bin/env python3
"""
Generate Fig. 1 (Offline / Online Workflow Schematic) for v30_TopJournal,
modeled after Zacchei et al. (2025, Fig. 3) with clean orthogonal routing
and zero text-box overlap.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "none",
})

fig, ax = plt.subplots(figsize=(12.4, 5.8))
ax.set_xlim(0, 12.4)
ax.set_ylim(0, 5.8)
ax.axis("off")

# ---------- Outer containers ----------
# Offline container (top)
ax.add_patch(FancyBboxPatch(
    (0.18, 3.22), 12.04, 2.40,
    boxstyle="round,pad=0.06,rounding_size=0.16",
    facecolor="#F1F5FA", edgecolor="#334E68", linewidth=1.4, zorder=1
))
ax.text(
    0.42, 5.42,
    "OFFLINE PHASE  (One-Time Known-Core Emulation & Split-Conformal Calibration)",
    fontsize=10.5, fontweight="bold", color="#102A43", va="center", ha="left", zorder=3
)

# Online container (bottom)
ax.add_patch(FancyBboxPatch(
    (0.18, 0.16), 12.04, 2.66,
    boxstyle="round,pad=0.06,rounding_size=0.16",
    facecolor="#FFFBF2", edgecolor="#9C4221", linewidth=1.4, zorder=1
))
ax.text(
    0.42, 2.62,
    r"ONLINE PHASE  (Exact $\pi_{\mathrm{FOM}}$-Invariant Conformal-Gated Delayed-Acceptance MCMC)",
    fontsize=10.5, fontweight="bold", color="#7B341E", va="center", ha="left", zorder=3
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

# ---------- Offline boxes (y=3.42, h=1.74) ----------
y_off, h_off = 3.42, 1.74
draw_box(
    0.38, y_off, 2.68, h_off,
    "1. Disjoint Trajectory Design",
    "360 i.i.d. 4D Heston trajectories\n(Train / Val / Cal / Test)\n32×128 FOM + COS Euro Core",
    "#FFFFFF", "#2563EB", "#1E3A8A"
)
draw_box(
    3.38, y_off, 2.78, h_off,
    "2. Known-Core Decomposition",
    r"$u(\mu)=u_{\mathrm{core}}(\mu)+\psi\,\Phi_m c(\mu)$" + "\nPayoff-consistent transfer\n" + r"Weighted POD ($m=16$ modes)",
    "#FFFFFF", "#2563EB", "#1E3A8A"
)
draw_box(
    6.48, y_off, 2.68, h_off,
    "3. Ensemble POD-NN",
    r"$B$-member neural ensemble" + "\n" + r"Mean $\widehat{u}_{\mathrm{em}}(\mu)$ & RMS SD $\widehat{s}_{\mathrm{rms}}(\mu)$" + "\n121–208× online speedup",
    "#FFFFFF", "#2563EB", "#1E3A8A"
)
draw_box(
    9.48, y_off, 2.54, h_off,
    "4. Split-Conformal UQ",
    "Disjoint calibration set\n" + r"$w_{\mathrm{conf},2}(\mu)=\widehat{q}_{1-\alpha}^{(2)}\widehat{s}_{\mathrm{rms}}(\mu)$" + "\n" + r"$\tau_{\mathrm{gate}}=c_{\mathrm{gate}}\,\widehat{\sigma}_\varepsilon/\sqrt{n}$",
    "#ECFDF5", "#059669", "#065F46"
)

# Offline horizontal arrows
arrow(3.10, y_off + h_off / 2, 3.34, y_off + h_off / 2, "#2563EB")
arrow(6.20, y_off + h_off / 2, 6.44, y_off + h_off / 2, "#2563EB")
arrow(9.20, y_off + h_off / 2, 9.44, y_off + h_off / 2, "#059669")

# ---------- Online boxes ----------
# Proposal
draw_box(
    0.38, 0.56, 2.15, 1.66,
    "Proposal Step",
    r"$\boldsymbol{\omega}' \sim q_{\mathrm{prop}}(\cdot \mid \boldsymbol{\omega})$" + "\nReject immediately if\n" + r"$\boldsymbol{\omega}' \notin \mathrm{supp}(\pi_0)$",
    "#FFFFFF", "#C05621", "#7B341E"
)
# State-Symmetric Gate
draw_box(
    2.88, 0.56, 2.62, 1.66,
    "State-Symmetric Gate",
    r"$G(\boldsymbol{\omega},\boldsymbol{\omega}')=\mathbf{1}\{\max(w_{\mathrm{conf},2}(\mu),$" + "\n" + r"$w_{\mathrm{conf},2}(\mu')) \leq \tau_{\mathrm{gate}}\}$",
    "#FEF3C7", "#D97706", "#92400E"
)
# Top branch: Low-Uncertainty DA
draw_box(
    6.42, 1.48, 3.16, 0.94,
    "Low-Uncertainty Branch (DA)",
    r"Stage 1: screen via $\pi_{\mathrm{em}}$ ($\alpha_1$); reject $\Rightarrow$ 0 FOM" + "\n" + r"Stage 2: exact correction $\alpha_2$ via $\pi_{\mathrm{FOM}}$",
    "#EFF6FF", "#2563EB", "#1E3A8A", title_fs=8.8, body_fs=7.6
)
# Bottom branch: High-Uncertainty Bypass
draw_box(
    6.42, 0.34, 3.16, 0.94,
    "High-Uncertainty Bypass (Exact MH)",
    "Bypass degraded surrogate directly\n" + r"Exact full-order update $\alpha_{\mathrm{ex}}$ via $\pi_{\mathrm{FOM}}$",
    "#FEF2F2", "#DC2626", "#991B1B", title_fs=8.8, body_fs=7.6
)
# Exact Posterior Output
draw_box(
    9.94, 0.62, 2.08, 1.54,
    r"Exact $\pi_{\mathrm{FOM}}(\cdot \mid y)$",
    "Detailed balance &\nuniform ergodicity\nPeskun–Tierney optimal",
    "#ECFDF5", "#059669", "#065F46", title_fs=9.0, body_fs=7.8
)

# Online horizontal / branch arrows
arrow(2.57, 1.39, 2.84, 1.39, "#C05621")

# Gate -> Top branch (G=1)
arrow(5.54, 1.64, 6.38, 1.95, "#2563EB")
ax.text(5.92, 1.97, r"$G=1$", fontsize=8.2, fontweight="bold", color="#1D4ED8",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFBF2", ec="none"), zorder=5)

# Gate -> Bottom branch (G=0)
arrow(5.54, 1.14, 6.38, 0.81, "#DC2626")
ax.text(5.92, 0.78, r"$G=0$", fontsize=8.2, fontweight="bold", color="#B91C1C",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFBF2", ec="none"), zorder=5)

# Branches -> Exact posterior
arrow(9.62, 1.95, 9.90, 1.54, "#059669")
arrow(9.62, 0.81, 9.90, 1.24, "#059669")

# ---------- Clean orthogonal Offline -> Online connectors (in the y=2.82..3.22 corridor) ----------
# 1. Green orthogonal connector: Box 4 (x=10.75, y=3.38) -> corridor y=3.02 -> x=4.19 -> Gate top (y=2.26)
gx_start, gy_start = 10.75, 3.38
gy_mid = 3.02
gx_end, gy_end = 4.19, 2.26
ax.plot([gx_start, gx_start, gx_end], [gy_start, gy_mid, gy_mid],
        color="#059669", lw=1.6, zorder=4)
arrow(gx_end, gy_mid, gx_end, gy_end, "#059669", lw=1.6)
ax.text(5.55, 3.02, r"$w_{\mathrm{conf},2},\;\tau_{\mathrm{gate}}$",
        fontsize=8.3, fontweight="bold", color="#065F46",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#A7F3D0", lw=0.8), zorder=5)

# 2. Blue vertical connector: Box 3 (x=7.82, y=3.38) -> Top DA branch top (x=7.82, y=2.46)
# Break cleanly across green corridor using white halo
bx = 7.82
ax.plot([bx, bx], [3.38, 3.09], color="#2563EB", lw=1.6, zorder=4)
ax.plot([bx, bx], [2.95, 2.46], color="#2563EB", lw=1.6, zorder=4)
arrow(bx, 2.60, bx, 2.46, "#2563EB", lw=1.6)
ax.text(8.38, 3.02, r"$\widehat{u}_{\mathrm{em}}$",
        fontsize=8.3, fontweight="bold", color="#1E3A8A",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#BFDBFE", lw=0.8), zorder=5)

out_pdf = Path("Heston_KnownCore_CGDAMCMC_v30_TopJournal/figures/fig_workflow_v30.pdf")
out_pdf.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06, dpi=300)
plt.close(fig)
print("Saved:", out_pdf.resolve())
