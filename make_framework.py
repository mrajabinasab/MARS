#!/usr/bin/env python3
"""Framework figure of the MARS paper (full text width), computed from one draw of the Scenario 2 model.

    python make_framework.py                                   # seeded draw of the Scenario 2 model (default)
    python make_framework.py data.csv out.pdf                  # any long-format file with three methods A, B, C

The default draw (seed 2851) is one in which standard ranks favour the failing method A and MARS favours B; such draws
occur in about 28% of the replicates of Scenario 2 (Table 7 reports how often each procedure selects B).
"""
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import mars

SRC = sys.argv[1] if len(sys.argv) > 1 else None
SEED = 2851
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/tex/framework.pdf"
DELTA = 0.01
W, H = 6.5, 2.75                                   # inches (TMLR text width)
FS = 9
INK, INK2, MUTED, RULE, PANEL = "#111111", "#4a4946", "#8a8984", "#d9d8d3", "#f6f5f2"
METHOD = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}      # three slots, validated all-pairs

mpl.rcParams.update({"font.family": "serif", "font.serif": mars.SERIF, "mathtext.fontset": "stix",
                     "font.size": FS, "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})

if SRC:
    X, names, _ = mars.to_matrix(pd.read_csv(SRC))
else:
    from simulations import s2_consistency_v1
    X, names = np.clip(s2_consistency_v1(np.random.default_rng(SEED)), 0, 1), ["A", "B", "C"]
U, P = mars.components(X, DELTA)
g_hat, are_u, are_p = mars.select_gamma(U, P)
C = U * (1 + g_hat * P)
R0 = mars.rank_matrix(X)
s_rank, s_mars = R0.mean(axis=0), C.mean(axis=0)
cd_rank, cd_mars = mars.cd_analytic(R0), mars.cd_analytic(C)
Xd = np.round(X / DELTA) * DELTA
G = Xd.max(axis=1, keepdims=True) - Xd

fig = plt.figure(figsize=(W, H))
cols = [(0.004, 0.232), (0.256, 0.232), (0.508, 0.232), (0.760, 0.236)]   # (x, width) in figure fractions
top, bottom = 0.975, 0.025
titles = ["Results", "Magnitude weights", r"Automatic $\gamma$", "Critical difference"]
notes = ["bold: best; shaded: failure", "a gap enters by its percentile", r"$\rho_U$: ranks, $\rho_P$: magnitude",
         "ranks favour A, MARS favours B"]
formulas = [r"$r_{ij}$,  $g_{ij}=\max_l y_{il}-y_{ij}$",
            r"$w_{ij}=1+\gamma P_{ij}$,  $c_{ij}=r_{ij}\,w_{ij}$",
            r"$\hat\gamma=\arg\max\,\min\{\rho_U,\rho_P\}$",
            r"$\mathit{CD}=\frac{q_{\alpha,k}}{N}\sqrt{\frac{k}{k-1}\sum_i s_i^2}$"]

# background panels, headers, formulas, arrows
bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
bg.axis("off")
for n, ((x, w), t, f, nt) in enumerate(zip(cols, titles, formulas, notes), start=1):
    bg.add_patch(FancyBboxPatch((x, bottom), w, top - bottom, boxstyle="round,pad=0,rounding_size=0.012",
                                transform=fig.transFigure, facecolor=PANEL, edgecolor=RULE, lw=0.6))
    cy = top - 0.07
    fig.text(x + 0.012, cy, str(n), ha="left", va="center", color="white", fontsize=7.5, fontweight="bold",
             bbox=dict(boxstyle="circle,pad=0.18", facecolor=INK, edgecolor="none"))
    fig.text(x + 0.040, cy, t, ha="left", va="center", fontsize=FS, fontweight="bold", color=INK)
    fig.text(x + w / 2, cy - 0.075, nt, ha="center", va="center", fontsize=7.5, color=INK2, style="italic")
    fig.text(x + w / 2, bottom + 0.06, f, ha="center", va="center", fontsize=8.5, color=INK)
    if n < 4:
        x_next = cols[n][0]
        bg.add_patch(FancyArrowPatch((x + w + 0.001, cy), (x_next - 0.001, cy), transform=fig.transFigure,
                                     arrowstyle="-|>,head_length=4,head_width=2.4", color=INK2, lw=0.9,
                                     mutation_scale=1))

# ---- panel 1: results matrix (first six datasets)
x, w = cols[0]
ax = fig.add_axes([x + 0.012, 0.215, w - 0.024, 0.565])
ax.set_xlim(-0.5, 3.0)
ax.set_ylim(6.9, -1.0)
ax.axis("off")
rows = 6
for j, nm in enumerate(names):
    ax.text(j + 0.55, -0.55, nm, ha="center", va="center", fontsize=FS, fontweight="bold", color=METHOD[nm])
for i in range(rows):
    ax.text(-0.45, i, f"$D_{{{i + 1}}}$", ha="left", va="center", fontsize=8.5, color=INK2)
    best = int(np.argmax(X[i]))
    for j in range(3):
        fail = G[i, j] > 0.2
        ax.add_patch(plt.Rectangle((j + 0.12, i - 0.42), 0.86, 0.84, facecolor="#fde7dc" if fail else "white",
                                   edgecolor=RULE, lw=0.5))
        ax.text(j + 0.55, i, f"{X[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                fontweight="bold" if j == best else "normal", color=INK)
ax.text(1.55, 6.4, r"$\vdots$" + f"  ({X.shape[0]} datasets)", ha="center", va="center", fontsize=8, color=INK2)

# ---- panel 2: pooled gap distribution -> percentile weights
x, w = cols[1]
ax = fig.add_axes([x + 0.048, 0.27, w - 0.065, 0.47])
pos = np.sort(G[G > 1e-12])
ax.step(pos, (np.arange(1, len(pos) + 1) - 0.5) / len(pos), where="post", color=INK, lw=1.0)
ax.set_xscale("log")
ax.set_xlim(pos.min() * 0.7, 1.0)
ax.set_ylim(0, 1.05)
ax.set_yticks([0, 0.5, 1])
ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
ax.minorticks_off()
ax.set_xlabel("gap to the best, $g_{ij}$", fontsize=8, labelpad=1)
ax.set_ylabel("$P_{ij}$", fontsize=8.5, labelpad=1)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.patch.set_alpha(0)
ia = np.where(G[:, 0] > 0.2)[0][0]                 # a failure of A
ib = np.where((G[:, 0] > 0) & (G[:, 0] < 0.05))[0]
ib = ib[0] if len(ib) else np.where(G[:, 1] > 0)[0][0]
for (ii, jj), lab in [((ia, 0), "failure"), ((ib, 0 if G[ib, 0] > 0 else 1), "small loss")]:
    gx, py = G[ii, jj], P[ii, jj]
    ax.plot([gx, gx], [0, py], color=METHOD[names[jj]], lw=0.8, ls=(0, (2, 1.5)))
    ax.plot([pos.min() * 0.7, gx], [py, py], color=METHOD[names[jj]], lw=0.8, ls=(0, (2, 1.5)))
    ax.plot(gx, py, "o", ms=4, color=METHOD[names[jj]], zorder=5)
    txt = f"{lab}: $w={1 + g_hat * py:.2f}$"
    if lab == "failure":
        ax.text(pos.min() * 0.78, py + 0.035, txt, ha="left", va="bottom", fontsize=8, color=INK)
    else:
        ax.annotate(f"{lab}\n$w={1 + g_hat * py:.2f}$", (gx, py), xytext=(0.0135, 0.6), textcoords="data",
                    ha="left", va="center", fontsize=8, linespacing=1.1,
                    color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=3))


# ---- panel 3: efficiency curves and the maximin weight
x, w = cols[2]
ax = fig.add_axes([x + 0.048, 0.27, w - 0.065, 0.47])
V = U * P
ip = mars._ip
a, b, c, pu, pv, pp = ip(U, U), ip(U, V), ip(V, V), ip(P, U), ip(P, V), ip(P, P)
gam = np.concatenate([[0], np.geomspace(0.02, 10, 300)])
sd = np.sqrt(a + 2 * gam * b + gam ** 2 * c)
rU, rP = (a + gam * b) / (np.sqrt(a) * sd), (pu + gam * pv) / (np.sqrt(pp) * sd)
xs = np.concatenate([[0.012], gam[1:]])
ax.plot(xs, rU ** 2, color=INK, lw=1.1)
ax.plot(xs, rP ** 2, color=INK, lw=1.1, ls=(0, (3, 1.6)))
ax.fill_between(xs, np.minimum(rU, rP) ** 2, 0.5, color="#e9e8e3", lw=0)
ax.plot([g_hat, g_hat], [0.5, are_u], color=INK2, lw=0.7, ls=":")
ax.plot(g_hat, are_u, "o", ms=4.2, color=INK, zorder=5)
ax.annotate(rf"$\hat\gamma={g_hat:.2f}$", (g_hat, are_u), xytext=(0.0145, 0.918), textcoords="data", fontsize=8.5,
            ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=3))
ax.text(0.0145, rU[0] ** 2 - 0.006, "$\\rho_U^2$", fontsize=8.5, va="top", ha="left")
ax.text(9.0, rP[-1] ** 2 + 0.006, "$\\rho_P^2$", fontsize=8.5, va="bottom", ha="right")
ax.set_xscale("log")
ax.set_xlim(0.012, 10)
ax.set_xticks([0.012, 0.1, 1, 10], ["0", "0.1", "1", "10"])
ax.minorticks_off()
lo = np.floor(min((rU ** 2).min(), (rP ** 2).min()) * 20) / 20
ax.set_ylim(max(0.5, lo - 0.02), 1.02)
ax.set_xlabel(r"weight $\gamma$", fontsize=8, labelpad=1)
ax.set_ylabel("ARE", fontsize=8.5, labelpad=1)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.patch.set_alpha(0)


# ---- panel 4: scores on two axes with their critical differences
x, w = cols[3]
for r, (lab, s, cd) in enumerate([("standard ranks", s_rank, cd_rank), (rf"MARS, $\hat\gamma={g_hat:.2f}$", s_mars, cd_mars)]):
    ax = fig.add_axes([x + 0.02, 0.53 - r * 0.265, w - 0.04, 0.215])
    lo_, hi_ = 1.0, max(s.max(), 1 + 1e-9) * 1.06
    ax.set_xlim(hi_, lo_ - 0.06 * (hi_ - 1))                       # best at the right, as in CD diagrams
    ax.set_ylim(-1.45, 1.6)
    ax.axis("off")
    ax.patch.set_alpha(0)
    ax.plot([lo_, hi_], [0, 0], color=INK2, lw=0.8)
    best = s.min()
    ax.plot([best, best + cd], [-1.15, -1.15], color=INK, lw=2.4, solid_capstyle="butt")
    ax.text(best + cd, -1.15, "CD  ", ha="right", va="center", fontsize=7.5, color=INK2)
    order = np.argsort(s)
    for t, j in enumerate(order):
        ax.plot(s[j], 0, "o", ms=5.5, color=METHOD[names[j]], zorder=4, mec="white", mew=0.6)
        up = t % 2 == 0
        ax.text(s[j], 0.32 if up else -0.32, names[j], ha="center", va="bottom" if up else "top", fontsize=FS,
                fontweight="bold", color=METHOD[names[j]])
    ax.text(hi_, 1.6, lab, ha="left", va="top", fontsize=8.5, color=INK)


fig.savefig(OUT)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=300)
print(f"written {OUT}: gamma={g_hat:.2f}, ranks {dict(zip(names, s_rank.round(2)))}, MARS {dict(zip(names, s_mars.round(2)))}")
