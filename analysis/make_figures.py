"""Draw Figures 1 to 5 from the SAM 3 run. Run after analysis.reproduce_results.

    python -m analysis.make_figures

Writes outputs/figures/*.pdf (vector) and *.png (600 dpi).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage as ndi

from crackskel.common import OUTPUTS, RESULTS, SAM3  # noqa: E402
from crackskel.features import skeletonize  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
M = ["ratio", "mask", "graph"]
COL = {"ratio": "#7A7A7A", "mask": "#D9730D", "graph": "#1F5FA8"}
MK = {"ratio": "s", "mask": "^", "graph": "o"}
ST = {"ratio": ":", "mask": "--", "graph": "-"}
LAB = {"ratio": "Calibrated enclosure ratio", "mask": "Mask geometry", "graph": "Mask geometry + skeleton"}
G = {"Attain_V2": "Attain", "Czech": "Czech Republic", "India": "India", "Norway": "Norway", "United_States": "United States"}
ROWS, NAMES, Y = [*G, "Mean"], [*G.values(), "Mean of groups"], [0, 1, 2, 3, 4, 5.4]
EXAMPLES = [("c3cc8f3e9f6bfcf5135b", "Alligator,\nUnited States"), ("0c8ec31b434cdd3d658d", "Alligator,\nUnited States"), ("2ff501e58cd2f48d042a", "Linear,\nIndia"), ("46c707c2eac4d3194bfc", "Linear,\nCzech Republic")]

pred = pd.read_csv(SAM3 / "predictions.csv")
ci = pd.read_csv(RESULTS / "intervals.csv")
ci = ci[ci.subset == "all"].set_index(["group", "method", "metric"])
FIGS = {}


def letter(ax, s, dx):
    ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def points(ax, group, method, metric, y, k=1, **kw):
    r = ci.loc[(group, method, metric)]
    e, a, b = k * r.estimate, k * r.low, k * r.high
    ax.errorbar(e, y, xerr=[[max(e - a, 0)], [max(b - e, 0)]], **kw)


def rows(ax):
    ax.set_ylim(6, -0.6)
    ax.set_yticks(Y, NAMES)
    ax.axhline(4.7, color="#cccccc", lw=0.6)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color="#e8e8e8", lw=0.6)
    ax.set_axisbelow(True)


def fig1():
    f, axs = plt.subplots(1, 4, figsize=(6.4, 2.8), layout="constrained")
    for k, (ax, (i, title)) in enumerate(zip(axs, EXAMPLES)):
        m = np.load(SAM3 / "cache" / f"{i}_1.npz")["mask"].astype(bool)
        s = skeletonize(m)
        im = np.ones(m.shape + (3,))
        im[m], im[ndi.binary_fill_holes(m) & ~m], im[s] = 0.80, (0.98, 0.80, 0.45), 0.15
        ax.imshow(im, interpolation="nearest")
        n = ndi.convolve(s.astype(int), np.ones((3, 3), int), mode="constant") - s
        lab, nj = ndi.label(s & (n >= 3), np.ones((3, 3)))
        c = np.array(ndi.center_of_mass(lab > 0, lab, range(1, nj + 1))).reshape(-1, 2)
        e = np.argwhere(s & (n == 1))
        ax.plot(e[:, 1], e[:, 0], "^", ms=2.6, mfc="white", mec="#C2410C", mew=0.7, ls="")
        ax.plot(c[:, 1], c[:, 0], "o", ms=2.8, color=COL["graph"], ls="")
        r = pred[pred.id == i].iloc[0]
        assert nj == int(r.f4) and len(e) == int(r.f5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
        ax.set_title(title, fontsize=8, loc="left", x=0.16)
        ax.set_xlabel(f"Enclosed regions {int(r.f0)}\nJunctions {int(r.f4)}\nEndpoints {int(r.f5)}\nComponents {int(r.f6)}\nScore {r.graph:.2f}", fontsize=7.5, loc="left")
        ax.annotate("abcd"[k], (0, 1), xytext=(0, 14), xycoords="axes fraction", textcoords="offset points", fontsize=10, fontweight="bold")
    f.legend(handles=[Patch(fc=(0.8,) * 3, label="Mask"), Patch(fc=(0.98, 0.80, 0.45), label="Enclosed region"), Line2D([], [], color=(0.15,) * 3, label="Skeleton"), Line2D([], [], marker="o", ls="", color=COL["graph"], ms=4, label="Junction"), Line2D([], [], marker="^", ls="", mfc="white", mec="#C2410C", ms=4, label="Endpoint")], loc="outside lower center", ncols=5)
    return f


def fig2():
    f, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.0), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1]))
    for m, off in zip(M, (-0.24, 0, 0.24)):
        for y, g in zip(Y, ROWS):
            points(a, g, m, "auc", y + off, fmt=MK[m], color=COL[m], ms=4.2, lw=1, label=LAB[m] if y == 0 else None)
    for y, g in zip(Y, ROWS):
        points(b, g, "graph-mask", "auc", y, fmt="D" if g == "Mean" else "o", color="black" if g == "Mean" else COL["graph"], ms=4.5, lw=1.1)
    a.axvline(0.5, color="#9a9a9a", lw=0.8, ls=":")
    b.axvline(0, color="#6b6b6b", lw=0.8, ls="--")
    a.set(xlim=(0.47, 0.96), xlabel="AUC (95% interval)")
    b.set(xlim=(-0.08, 0.17), xlabel="AUC difference, with skeleton\nminus mask geometry")
    rows(a)
    rows(b)
    b.set_yticklabels([])
    letter(a, "a", -0.3)
    letter(b, "b", -0.06)
    f.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return f


def fig3():
    f, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), layout="constrained", sharey=True)
    for ax, q, label in zip(axs, ("recall", "fpr"), ("Alligator crops identified (%)", "Linear crops flagged as alligator (%)")):
        for m, off in zip(M, (-0.24, 0, 0.24)):
            for y, g in zip(Y, ROWS):
                points(ax, g, m, q, y + off, 100, fmt=MK[m], color=COL[m], ms=4.2, lw=1, label=LAB[m] if y == 0 else None)
        ax.set_xlabel(label)
        rows(ax)
    axs[0].set_xlim(15, 90)
    axs[1].set_xlim(-1.5, 36)
    axs[1].axvline(5, color="black", lw=0.9, ls="--", label="5% target")
    letter(axs[0], "a", -0.36)
    letter(axs[1], "b", -0.06)
    f.legend(*axs[1].get_legend_handles_labels(), loc="outside lower center", ncols=4, columnspacing=1.0, handletextpad=0.4)
    return f


def fig4():
    n, grid = pred[pred.f0 == 0], np.linspace(0, 1, 201)
    f, axs = plt.subplots(1, 3, figsize=(6.4, 2.75), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    for m in M:
        curves = []
        for g in G:
            x = n[n.region == g]
            s, y = x[m].to_numpy(), x.truth.to_numpy()
            u = np.r_[np.inf, np.unique(s)[::-1]]
            curves.append(np.interp(grid, [(s[y == 0] >= c).mean() for c in u], [(s[y == 1] >= c).mean() for c in u]))
        axs[0].plot(grid, np.mean(curves, 0), color=COL[m], ls=ST[m], lw=1.6, label=LAB[m])
    axs[0].set(xlabel="False-positive rate", ylabel="True-positive rate", xlim=(-0.02, 1.02), ylim=(-0.02, 1.04))
    for ax, c, label in zip(axs[1:], ("f5", "f6"), ("Skeleton endpoints", "Skeleton components")):
        v = [n[n.truth == t][c].to_numpy() for t in (0, 1)]
        bp = ax.boxplot(v, widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True, medianprops=dict(color="black", lw=1.4))
        for p, k in zip(bp["boxes"], ("#D9D9D9", "#A9C4E4")):
            p.set(facecolor=k, linewidth=0.8)
        ax.set_xticks([1, 2], [f"Linear\n(n={len(v[0])})", f"Alligator\n(n={len(v[1])})"])
        ax.set_ylabel(label)
        ax.set_ylim(bottom=-1)
    for ax, s, dx in zip(axs, "abc", (-0.24, -0.3, -0.3)):
        letter(ax, s, dx)
    f.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return f


def fig5():
    s = pd.read_csv(RESULTS / "deletion.csv")
    f, axs = plt.subplots(1, 3, figsize=(6.4, 2.7), layout="constrained")
    for m in M:
        x = s[s.method == m].sort_values("level")
        for ax, q, k in zip(axs, ("auc", "recall", "fpr"), (1, 100, 100)):
            ax.plot(100 * x.level, k * x[q], marker=MK[m], color=COL[m], ls=ST[m], ms=4.2, lw=1.4, label=LAB[m])
    for ax, label, lim, c in zip(axs, ("AUC", "Alligator crops\nidentified (%)", "Linear crops flagged\nas alligator (%)"), ((0.64, 0.83), (35, 75), (0, 58)), "abc"):
        ax.set(ylabel=label, xlabel="Skeleton pixels selected\nfor deletion (%)", xticks=[0, 1, 3, 5], ylim=lim)
        ax.margins(x=0.06)
        letter(ax, c, -0.3)
    axs[2].axhline(5, color="black", lw=0.9, ls="--", label="5% target")
    f.legend(*axs[2].get_legend_handles_labels(), loc="outside lower center", ncols=4, columnspacing=1.0, handletextpad=0.4)
    return f


out = OUTPUTS / "figures"
out.mkdir(parents=True, exist_ok=True)
for name, draw in dict(Figure_1_examples=fig1, Figure_2_auc=fig2, Figure_3_operating_points=fig3, Figure_4_no_enclosed_regions=fig4, Figure_5_foreground_deletion=fig5).items():
    FIGS[name] = draw()
    FIGS[name].savefig(out / f"{name}.pdf")
    FIGS[name].savefig(out / f"{name}.png", dpi=600)
print("Figures written to", out)
