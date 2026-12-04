# Undervisited Radar — Drift-Gate Ranker

Ranks undervisited Roblox games by their chance of breaking out (reaching
100,000 total visits within 30 days), for make.fun's "Undervisited Radar:
Rank the Next Roblox Breakout" bounty.

## How it works

1. **Week-kind first.** Platform drift — total daily visits on the last day
   over the first day — tells us what kind of week this is. Drift below
   1.08 means a zero-breakout week, so the answer is `[]`. Otherwise the
   kind sets the expected breakout count: quiet 2.33, normal 5.33,
   viral 15.0.
2. **Per-game ranker.** A 34-feature logistic regression (fitted on the 12
   practice snapshots, standardised, L2=1.0) scores every eligible game
   (visits < 25,000). It is blended, by percentile, with an age-fair
   worst-feature rank (young games are compared only with young games)
   and — on quiet weeks — a spike-robust projection: the median of the
   last 3 days times 30 over the visits still needed to reach 100k, so
   one-day-spike games score low and steady growers score high.
3. **Selection.** Probabilities are rescaled to sum to the expected
   breakout count, then the list length (0–10) maximising the expected
   score under the exact 1/log2(rank+1) scoring rule is chosen.

## Validation

- Dev: **13/13 cases, 100/100 points** (ex1 + 12 practice weeks).
- Leave-one-week-out: **12/12 weeks pass** (the honest number for unseen
  weeks — the logistic is refit without the held-out week each fold).

## Run

`python3 main.py` reads every `/input/*.in` and writes
`/output/<id>.out` as `{"ranked": [...]}`. Standard library only,
deterministic, no network.
