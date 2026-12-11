"""Figures for the report, drawn from the committed result files.

    python report/make_figures.py

Writes report/figures/{causal_vs_full,bon_vs_majority}.pdf (and .png previews).
Run from the repository root.
"""

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

OUT = os.path.join("report", "figures")
# \columnwidth of acl.sty (219.09pt). Figures are drawn at exactly this width and
# saved without a tight bounding box, so LaTeX places them at scale 1.0 and the
# font sizes below are the sizes that get printed.
COLUMN_IN = 219.09 / 72.27
BLUE, ORANGE = "#2a78d6", "#eb6834"      # validated categorical slots 1 and 2
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
HEADS = ["attention", "attention_pe", "gru", "cnn", "mlp", "linear"]
LABEL = {"attention_pe": "attention+PE"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "pdf.fonttype": 42,
})


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    # Without a tight bounding box, anything drawn past the canvas edge is silently
    # clipped -- an axis label centred under a right-shifted axes, say. Refuse to
    # save if that would happen. fig.get_tightbbox() alone cannot tell: it measures
    # axis labels "for layout only", with their width collapsed, which is also why
    # constrained layout does not pull a wide label back in. Each axis's own tight
    # bbox measures the label in full, and covers only tick labels that get drawn.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)]
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_visible() and axis.get_tightbbox(renderer) is not None:
                boxes.append(axis.get_tightbbox(renderer))
    drawn = Bbox.union(boxes)
    width, height = fig.bbox.width, fig.bbox.height
    tolerance = 1.0  # display pixels
    if (drawn.x0 < -tolerance or drawn.y0 < -tolerance
            or drawn.x1 > width + tolerance or drawn.y1 > height + tolerance):
        raise RuntimeError(
            "{0}: content spans x {1:.1f}..{2:.1f}, y {3:.1f}..{4:.1f} px on a "
            "{5:.1f} x {6:.1f} px canvas and would be clipped".format(
                name, drawn.x0, drawn.x1, drawn.y0, drawn.y1, width, height))
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, name + "." + ext), dpi=300)
    plt.close(fig)


def causal_vs_full():
    full = {r["head"]: r for r in csv.DictReader(open("results_final/step_metrics_ci.csv"))}
    causal = json.load(open("results_final/causal_metrics_ci.json"))["heads"]
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.1), layout="constrained")
    for y, head in enumerate(HEADS):
        f = float(full[head]["roc_auc"])
        c = causal[head]["causal_roc_auc"]
        ax.plot([c, f], [y, y], color=GRID, linewidth=2, zorder=1)
        ax.errorbar(f, y, xerr=[[f - float(full[head]["roc_auc_ci_low"])],
                                [float(full[head]["roc_auc_ci_high"]) - f]],
                    fmt="o", ms=5, mfc="white", mec=MUTED, ecolor=MUTED,
                    elinewidth=0.8, capsize=0, zorder=2)
        ax.errorbar(c, y + 0.18, xerr=[[c - causal[head]["causal_roc_auc_ci_low"]],
                                       [causal[head]["causal_roc_auc_ci_high"] - c]],
                    fmt="o", ms=5, color=BLUE, elinewidth=0.8, capsize=0, zorder=3)
    ax.set_yticks(range(len(HEADS)))
    ax.set_yticklabels([LABEL.get(h, h) for h in HEADS])
    ax.invert_yaxis()
    ax.set_xlabel("held-out step ROC-AUC (95% CI)")
    style(ax)
    ax.plot([], [], "o", mfc="white", mec=MUTED, label="full trajectory")
    ax.plot([], [], "o", color=BLUE, label="causal prefix")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False,
              handletextpad=0.2, columnspacing=1.2, fontsize=7)
    save(fig, "causal_vs_full")


def bon_rows(path, pick):
    rows = [r for r in csv.DictReader(open(path)) if r["k"] == "16"]
    return [r for r in rows if pick(r)]


def bon_vs_majority():
    def best(path, method):
        rows = bon_rows(path, lambda r: r["method"] == method)
        return max(rows, key=lambda r: float(r["accuracy"]))

    lora = "results_ablations/bon_lora/bon_results.csv"
    entries = [
        ("frozen, argmax", best("results_final/bon_results.csv", "argmax"), BLUE, "s"),
        ("frozen, vote", best("results_final/bon_results.csv", "weighted_vote"), BLUE, "o"),
        ("frozen BCE, vote",
         best("results_ablations/bon_bce/bon_results.csv", "weighted_vote"), BLUE, "o"),
        ("LoRA, argmax (last)",
         bon_rows(lora, lambda r: r["method"] == "argmax" and r["agg"] == "last")[0], ORANGE, "s"),
    ] + [("LoRA, vote ({0})".format(agg),
          bon_rows(lora, lambda r, a=agg: r["method"] == "weighted_vote" and r["agg"] == a)[0],
          ORANGE, "o") for agg in ("last", "min", "mean")]

    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.2), layout="constrained")
    ax.axvline(0, color=INK, linewidth=0.8, zorder=1)
    for y, (label, r, color, marker) in enumerate(entries):
        d = float(r["diff_vs_majority"])
        lo, hi = float(r["diff_vs_majority_ci_low"]), float(r["diff_vs_majority_ci_high"])
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt=marker, ms=5, color=color,
                    elinewidth=0.9, capsize=0, zorder=3)
    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels([e[0] for e in entries])
    ax.set_xlabel("BoN@16 − majority voting (95% CI)")
    ax.text(0.002, -0.6, "majority voting", fontsize=7, color=MUTED, va="bottom", ha="left")
    ax.set_ylim(len(entries) - 0.5, -1.3)
    style(ax)
    save(fig, "bon_vs_majority")


if __name__ == "__main__":
    causal_vs_full()
    bon_vs_majority()
    print("[saved] " + OUT)
