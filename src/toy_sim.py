"""Toy simulator: attribution window mismatch between treated and holdback arms.

This is a toy illustration on synthetic data. It is inspired by
Vlontzos et al., Incremental Recommendation via Causal Models
(arXiv:2608.26804). Every number here (rates, windows, the 10 by 10
segment grid, the 20 percent holdback) is a choice of this toy only.

Toy story for one (user, content) pair:
  * Organic listening. Each day the user streams the content on their own
    with a daily chance h0, which rises with affinity.
  * Recommendation. If shown, the recommendation itself causes a stream on
    day 1 with chance u, which rises with responsiveness and falls a little
    with affinity.
  * Treated pairs are scored over a 1-day window. Holdback pairs are scored
    over a W-day window of organic streams.

Ground truth in the toy is the uplift when both arms use the same 1-day
window, which is u * (1 - h0) for each pair. It is positive for every pair.

The simulation uses only the Python standard library (random, math), so the
numbers are identical whether or not numpy or matplotlib are installed.
"""

import math
import random

N_BINS = 10
N_CELLS = N_BINS * N_BINS
MAX_WINDOW = 14


def quantile_bins(values, n_bins):
    """Assign each value to one of n_bins equal-count bins (0 .. n_bins-1) by rank."""
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    idx = [0] * n
    for rank, i in enumerate(order):
        idx[i] = rank * n_bins // n
    return idx


def simulate(n_pairs=300000, holdback_frac=0.2, seed=7, max_window=MAX_WINDOW):
    """Generate synthetic (user, content) pairs and aggregate them per segment.

    One draw of the first organic stream day serves every holdback window W,
    so the sweep over W reuses the same synthetic population. Per segment we
    keep counts only, which is all the estimators below need.
    """
    rng = random.Random(seed)
    gauss = rng.gauss
    rand = rng.random
    exp = math.exp
    log = math.log
    log1p = math.log1p

    affinity = [gauss(0.0, 1.0) for _ in range(n_pairs)]
    respons = [gauss(0.0, 1.0) for _ in range(n_pairs)]
    aff_bin = quantile_bins(affinity, N_BINS)
    res_bin = quantile_bins(respons, N_BINS)

    cell_count = [0] * N_CELLS
    cell_truth_sum = [0.0] * N_CELLS
    cell_n_treated = [0] * N_CELLS
    cell_y_treated = [0] * N_CELLS
    cell_n_holdback = [0] * N_CELLS
    # cell_day[c][d] = holdback pairs in segment c whose first organic day is d (1..max_window).
    cell_day = [[0] * (max_window + 1) for _ in range(N_CELLS)]

    for i in range(n_pairs):
        a = affinity[i]
        r = respons[i]
        # Daily chance of an organic stream (toy choice).
        h0 = 1.0 / (1.0 + exp(3.0 - 1.5 * a))
        # Chance that the recommendation itself causes a day-1 stream (toy choice).
        u = 1.0 / (1.0 + exp(2.0 - r + 0.5 * a))

        # Three uniform draws per pair, always in the same order.
        is_treated = rand() >= holdback_frac  # randomised holdback
        # First day (1, 2, 3, ...) of organic streaming: geometric(h0) by inversion.
        day = 1 + int(log(1.0 - rand()) / log1p(-h0))
        rec_stream = rand() < u  # used for treated pairs only

        c = aff_bin[i] * N_BINS + res_bin[i]
        cell_count[c] += 1
        # Ground truth for each pair, with both arms on the same 1-day window.
        cell_truth_sum[c] += u * (1.0 - h0)
        if is_treated:
            cell_n_treated[c] += 1
            # Treated outcome over the short 1-day window: organic on day 1 or rec-driven.
            if day == 1 or rec_stream:
                cell_y_treated[c] += 1
        else:
            cell_n_holdback[c] += 1
            if day <= max_window:
                cell_day[c][day] += 1

    return {
        "n_pairs": n_pairs,
        "holdback_frac": holdback_frac,
        "max_window": max_window,
        "cell_count": cell_count,
        "cell_truth_sum": cell_truth_sum,
        "cell_n_treated": cell_n_treated,
        "cell_y_treated": cell_y_treated,
        "cell_n_holdback": cell_n_holdback,
        "cell_day": cell_day,
    }


def mean(xs):
    """Arithmetic mean of a non-empty list."""
    return sum(xs) / len(xs)


def true_cell_uplift(sim):
    """Average ground-truth uplift per segment (matched 1-day window)."""
    return [sim["cell_truth_sum"][c] / max(sim["cell_count"][c], 1) for c in range(N_CELLS)]


def naive_cell_uplift(sim, window):
    """Naive per-segment estimate: treated 1-day rate minus holdback W-day rate."""
    if not 1 <= window <= sim["max_window"]:
        raise ValueError("window must be between 1 and %d" % sim["max_window"])
    out = []
    for c in range(N_CELLS):
        p_treated = sim["cell_y_treated"][c] / max(sim["cell_n_treated"][c], 1)
        organic_in_window = sum(sim["cell_day"][c][1:window + 1])
        p_holdback = organic_in_window / max(sim["cell_n_holdback"][c], 1)
        out.append(p_treated - p_holdback)
    return out


def cell_affinity_bin(sim):
    """Affinity decile (0 = lowest, 9 = highest) of each segment."""
    return [c // N_BINS for c in range(N_CELLS)]


def _ranks(x):
    """Ranks starting at 0, with ties given their average rank."""
    order = sorted(range(len(x)), key=x.__getitem__)
    ranks = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def rank_corr(a, b):
    """Spearman rank correlation, computed as Pearson correlation of ranks."""
    ra = _ranks(a)
    rb = _ranks(b)
    ma = mean(ra)
    mb = mean(rb)
    sab = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    saa = sum((x - ma) ** 2 for x in ra)
    sbb = sum((y - mb) ** 2 for y in rb)
    if saa == 0.0 or sbb == 0.0:
        return 0.0  # undefined for constant input; does not occur in this toy
    return sab / math.sqrt(saa * sbb)
