# Attribution Window Mismatch in a Toy Holdback Simulator

A synthetic simulator that sweeps the holdback attribution window and shows how a naive treated-minus-holdback uplift estimate drifts and reorders user segments as the two arms' windows diverge.

Inspired by Vlontzos et al., Incremental Recommendation via Causal Models (arXiv:2608.26804). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/attribution-window-mismatch-toy-6804/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Synthetic (user, content) pairs (count) | 300000 |
| Share of pairs held back (fraction) | 0.2 |
| True mean uplift, both arms on 1-day window | 0.1527 |
| Naive mean uplift, holdback window 1 day | 0.156 |
| Share of segments estimated negative, 1 day | 0.0 |
| Rank correlation with truth, 1 day | 0.9845 |
| Naive mean uplift, holdback window 7 days | -0.1228 |
| Share of segments estimated negative, 7 days | 0.67 |
| Rank correlation with truth, 7 days | 0.7801 |
| Naive mean uplift, holdback window 14 days | -0.2664 |
| Share of segments estimated negative, 14 days | 0.77 |
| Rank correlation with truth, 14 days | 0.713 |

- With both arms scored over a 1-day window, the toy's true mean uplift was 0.1527. At W = 1 the naive estimate was 0.1560, and 0.000 of segments were estimated negative.
- As the holdback window grew, the naive mean uplift fell. It was 0.0850 at W = 2, turned negative at W = 5 (-0.0584) and reached -0.2664 at W = 14.
- The share of segments estimated negative rose from 0.320 at W = 2 to 0.770 at W = 14, even though every segment's true uplift is positive by construction.
- The Spearman rank correlation with the truth dropped from 0.985 at W = 1 to 0.713 at W = 14. The window mismatch reordered which segments looked incremental.

## Limits

- This is a toy illustration on synthetic data the code generates, from a single fixed seed. The exact numbers depend on the simulator's made-up assumptions about affinity and responsiveness.
- It uses none of the researcher's data and is not a test of their method. It does not reproduce or check any published result.
- The ground truth is defined inside the toy (both arms on a 1-day window), so real systems may behave differently.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
