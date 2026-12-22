"""Entry point for a toy illustration on synthetic data.

Inspired by Vlontzos et al., Incremental Recommendation via Causal Models
(arXiv:2608.26804). The toy asks one question. If the treated arm is scored
over a short window and the holdback arm over a longer window, what happens
to a naive per-segment uplift estimate (treated rate minus holdback rate)?
All data are generated here with a fixed seed. Nothing here reproduces any
result from the paper.

The simulation needs only the Python standard library. The figure uses
matplotlib when it is installed and otherwise a built-in PNG writer
(png_plot.py), so the demo runs on a bare Python 3. results.json is the same
either way.

Run from the repo root with:  python3 src/run_demo.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")

# Make the sibling modules importable regardless of how Python was started.
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import toy_sim  # noqa: E402
import png_plot  # noqa: E402

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # matplotlib missing or broken: use the built-in renderer
    plt = None

WINDOWS = [1, 2, 3, 5, 7, 10, 14]  # holdback windows in days (toy choice)
REPORT = [1, 7, 14]  # windows written to results.json
SHOWN = [(1, "(c)"), (7, "(d)")]  # windows shown as scatter panels

LABEL_NAIVE = "naive (treated 1 day minus holdback W days)"
LABEL_TRUE = "true uplift (both arms 1 day)"
LABEL_RHO = "rank corr. with true uplift"
LABEL_NEG = "share of segments estimated < 0"
SUPTITLE = "Synthetic data (toy): holdback window length vs naive uplift estimates"


def sweep(sim):
    """Compute the naive estimate and summary metrics for each holdback window."""
    truth = toy_sim.true_cell_uplift(sim)
    rows = []
    for w in WINDOWS:
        est = toy_sim.naive_cell_uplift(sim, w)
        rows.append({
            "window": w,
            "est": est,
            "mean": toy_sim.mean(est),
            "neg": sum(1 for e in est if e < 0.0) / len(est),
            "rho": toy_sim.rank_corr(est, truth),
        })
    return truth, rows


def scatter_limits(truth, rows):
    """Common axis limits for the two scatter panels."""
    ests = [rows[WINDOWS.index(w)]["est"] for w, _ in SHOWN]
    lo = min([min(truth)] + [min(e) for e in ests])
    hi = max([max(truth)] + [max(e) for e in ests])
    return lo, hi


def make_figure_mpl(sim, truth, rows, path):
    """Draw a 2 by 2 black and white figure of the sweep with matplotlib."""
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.0), dpi=120)
    ws = [r["window"] for r in rows]

    ax = axes[0, 0]
    ax.plot(ws, [r["mean"] for r in rows], "k-o", ms=4, label=LABEL_NAIVE)
    ax.axhline(toy_sim.mean(truth), color="k", ls="--", lw=1, label=LABEL_TRUE)
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel("holdback window W (days)")
    ax.set_ylabel("mean uplift over segments")
    ax.set_title("(a) Average estimate vs window")
    ax.legend(fontsize=6.5, loc="lower left")

    ax = axes[0, 1]
    ax.plot(ws, [r["rho"] for r in rows], "k-s", ms=4, label=LABEL_RHO)
    ax.plot(ws, [r["neg"] for r in rows], "k:^", ms=4, label=LABEL_NEG)
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel("holdback window W (days)")
    ax.set_ylabel("value")
    ax.set_title("(b) Segment ranking vs window")
    ax.legend(fontsize=6.5, loc="center right")

    aff_bin = toy_sim.cell_affinity_bin(sim)
    lo, hi = scatter_limits(truth, rows)
    for ax, (w, tag) in zip([axes[1, 0], axes[1, 1]], SHOWN):
        est = rows[WINDOWS.index(w)]["est"]
        ax.scatter(truth, est, c=aff_bin, cmap="gray_r", vmin=0, vmax=9,
                   s=14, edgecolors="k", linewidths=0.3)
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlim(lo - 0.02, hi + 0.02)
        ax.set_ylim(lo - 0.02, hi + 0.02)
        ax.set_xlabel("true uplift per segment")
        ax.set_ylabel("naive estimate, W = %d" % w)
        ax.set_title("%s Segments at W = %d (darker = higher affinity)" % (tag, w))

    fig.suptitle(SUPTITLE, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figure_builtin(sim, truth, rows, path):
    """Draw the same 2 by 2 figure with the standard-library PNG renderer."""
    cv = png_plot.Canvas(1600, 1100)
    cv.text(800, 14, SUPTITLE, 3, anchor="center")

    def box(col, row):
        cx = col * 800
        cy = 50 + row * 525
        return (cx + 120, cy + 50, cx + 770, cy + 440)

    def with_headroom(vals):
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        return (lo - 0.1 * span, hi + 0.55 * span)  # room for the legend on top

    ws = [r["window"] for r in rows]
    xlim = (0.0, 15.0)

    # (a) average estimate vs window
    means = [r["mean"] for r in rows]
    tm = toy_sim.mean(truth)
    ax = png_plot.Axes(cv, box(0, 0), xlim, with_headroom(means + [tm, 0.0]))
    ax.frame()
    ax.hline(0.0, v=150, width=1)
    ax.hline(tm, v=0, width=2, dash=(8, 5))
    ax.plot(ws, means, v=0, width=2, marker="o")
    ax.title("(a) Average estimate vs window")
    ax.xlabel("holdback window W (days)")
    ax.ylabel("mean uplift over segments")
    ax.legend([
        {"label": LABEL_NAIVE, "marker": "o"},
        {"label": LABEL_TRUE, "dash": (8, 5)},
    ], corner="upper right")

    # (b) segment ranking vs window
    rhos = [r["rho"] for r in rows]
    negs = [r["neg"] for r in rows]
    ax = png_plot.Axes(cv, box(1, 0), xlim, with_headroom(rhos + negs + [0.0]))
    ax.frame()
    ax.hline(0.0, v=150, width=1)
    ax.plot(ws, rhos, v=0, width=2, marker="s")
    ax.plot(ws, negs, v=0, width=2, dash=(2, 4), marker="^")
    ax.title("(b) Segment ranking vs window")
    ax.xlabel("holdback window W (days)")
    ax.ylabel("value")
    ax.legend([
        {"label": LABEL_RHO, "marker": "s"},
        {"label": LABEL_NEG, "marker": "^", "dash": (2, 4)},
    ], corner="upper right")

    # (c), (d) per-segment scatter, gray level = affinity decile (darker = higher)
    levels = [255 - int(round(255 * b / 9.0)) for b in toy_sim.cell_affinity_bin(sim)]
    lo, hi = scatter_limits(truth, rows)
    lim = (lo - 0.02, hi + 0.02)
    for col, (w, tag) in enumerate(SHOWN):
        est = rows[WINDOWS.index(w)]["est"]
        ax = png_plot.Axes(cv, box(col, 1), lim, lim)
        ax.frame()
        ax.plot([lo, hi], [lo, hi], v=0, width=1, dash=(8, 5))
        ax.scatter(truth, est, levels)
        ax.title("%s Segments at W = %d (darker = higher affinity)" % (tag, w))
        ax.xlabel("true uplift per segment")
        ax.ylabel("naive estimate, W = %d" % w)

    cv.save_png(path)


def main():
    """Run the toy simulation, print a summary, and write results."""
    os.makedirs(RESULTS, exist_ok=True)

    sim = toy_sim.simulate(n_pairs=300000, holdback_frac=0.2, seed=7)
    truth, rows = sweep(sim)
    truth_mean = toy_sim.mean(truth)

    print("Toy illustration on synthetic data. Not a reproduction of any published result.")
    print("pairs=%d  holdback share=%.2f  segments=%d"
          % (sim["n_pairs"], sim["holdback_frac"], toy_sim.N_CELLS))
    print("true mean uplift (both arms on a 1-day window): %.4f" % truth_mean)
    print(" W   naive_mean   share_negative   rank_corr")
    for r in rows:
        print("%2d   %+.4f      %.3f            %.3f"
              % (r["window"], r["mean"], r["neg"], r["rho"]))

    out = {
        "n_pairs": int(sim["n_pairs"]),
        "holdback_frac": float(sim["holdback_frac"]),
        "true_uplift_mean": round(truth_mean, 4),
    }
    for w in REPORT:
        r = rows[WINDOWS.index(w)]
        out["naive_mean_w%d" % w] = round(r["mean"], 4)
        out["neg_cells_w%d" % w] = round(r["neg"], 4)
        out["rank_corr_w%d" % w] = round(r["rho"], 4)

    json_path = os.path.join(RESULTS, "results.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)

    fig_path = os.path.join(RESULTS, "figure.png")
    if plt is not None:
        make_figure_mpl(sim, truth, rows, fig_path)
        renderer = "matplotlib"
    else:
        make_figure_builtin(sim, truth, rows, fig_path)
        renderer = "built-in PNG writer (matplotlib not installed)"
    print("wrote %s" % json_path)
    print("wrote %s using %s" % (fig_path, renderer))


if __name__ == "__main__":
    main()
