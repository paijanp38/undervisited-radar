# Drift-Gate Ranker r4

Kind-conditional breakout ranker for Roblox games: week-kind estimation,
drift gate for zero-breakout weeks, calibrated ranking.

## How it works

1. **Week kind first.** Platform drift (total daily visits, day 13 / day 0)
   gates zero-breakout weeks (drift < 1.08 → answer `[]`) and sets the
   expected breakout count E[T]: quiet 2.33, normal 5.33, viral 15.0.
2. **34-feature logistic** (fitted on the 12 practice weeks, L2 = 1.0),
   scored as a percentile across the eligible games.
3. **Worst-feature guard.** The minimum percentile across six robust
   level/shape signals (`log_last`, `log_med3`, `log_med7`, `log_proj_act`,
   `log_proj_med`, `slope_act`), age-fair within age bands, vetoes
   one-signal spikes. The r3 guard's shape signals (`half_ratio`,
   `slope7`, `last3_share`, …) were dropped: measured, they drag real
   breakouts down (young games and big steady older games).
4. **Quiet weeks** add the flat median projection
   (median of last 3 days × 30 / visits still needed):
   `0.45·logistic + 0.10·worst + 0.45·projection`.
   Normal/viral: `0.85·logistic + 0.15·worst`.
5. **Selection** is expected-score truncation over k = 0..10, using
   rank-decay pseudo-probabilities (0.8^i, scaled to sum E[T]) — the
   logistic's own probabilities are miscalibrated and let a decoy at
   rank 3 push the cutoff too far.

## Validation

- Dev: **13/13, 100 pts** (ex1 1.0000, p01 0.6131, p02 0.6131,
  p03 0.4693, p04 0.7227, p05 0.5531, p06 0.5857, p07 0.5767,
  p08 1.0000, p09 0.6365, p10/p11/p12 1.0000).
- Leave-one-week-out: **12/12, mean 0.7430** (r3: 0.6895) — p01 0.6131,
  p02 0.6131, p03 0.7654, p04 0.6844, p05 0.5531, p06 0.5857,
  p07 0.5716, p08 0.9364, p09 0.5927, p10/p11/p12 1.0000.

Every change was accepted only on LOYO evidence; softer guards, guard
weight cuts, compounding projection, and L2 retunes were all tried and
rejected on LOYO.

## Run

Python 3.13, stdlib only, deterministic, no network:

```
python3 main.py <input.json> <output.json>
```

Reads one snapshot, writes `{"ranked": [...]}` (at most 10 eligible ids,
`[]` for zero-breakout weeks). ~0.2 s for all 13 dev cases.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next
Roblox Breakout" bounty, $500 in USDC.
