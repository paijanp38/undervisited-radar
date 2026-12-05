#!/usr/bin/env python3
"""Drift-Gate Ranker r4 -- Undervisited Radar, round 2.

Reads one snapshot (JSON: {"snapshot_date": ..., "games": [...]}) and writes
the ranked list of eligible games (visits < 25,000) most likely to pass
100,000 visits within the next 30 days, as {"ranked": [...]} (at most 10).

Design (every choice below was validated on leave-one-week-out over the 12
practice weeks, never on dev alone):

  1. Week kind first. Platform drift -- total daily visits on day 13 over
     day 0, all games -- gates zero-breakout weeks (drift < 1.08 -> []) and
     sets the expected breakout count E[T]: quiet < 1.30 -> 2.33, normal
     < 1.70 -> 5.33, viral >= 1.70 -> 15.0. The thresholds separate all 12
     practice weeks exactly; they are unchanged from r3.
  2. A 34-feature logistic (fitted on the 12 practice weeks, L2 = 1.0,
     IRLS, stdlib only) scores each eligible game. Its percentile across
     the eligible games is the main ranking signal. The fit is unchanged
     from r3: L2 0.5 / 2.0 / 3.0 were all re-tested and all slightly worse
     on LOYO.
  3. A worst-feature guard: the minimum percentile across six robust
     level/shape signals (log_last, log_med3, log_med7, log_proj_act,
     log_proj_med, slope_act), computed age-fair within age bands
     (<=14, 15-30, 31-90, >90 days), vetoes one-signal spikes the logistic
     alone would over-trust. r4 change: the r3 guard used 10 signals
     including the shape signals half_ratio, half_ratio_act, slope7,
     last3_share, last2_share. Measured per-signal, those shape signals are
     the systematic drag on real breakouts -- they punish young games (the
     signals are compressed inside the young age band because every young
     game starts from zero) and big steady older games (legitimately flat
     shape, strong levels). Dropping them to the six robust levels lifts
     LOYO mean 0.6895 -> 0.7310 with dev still 13/13. log_r3 and log_proj
     were dropped too: measured redundant, never the binding minimum.
     Softer guards were tried and REJECTED: second-min / mean-of-2 /
     mean-of-3 on the 10-signal set, and the 6-signal set with a softer
     mode, all lose passes (10-11/12 LOYO) -- the guard must stay a hard
     minimum. Reducing the guard's weight to 0.05 or 0 also loses passes.
  4. Quiet weeks add a third component, the flat median projection
     (median of the last 3 days x 30 / visits still needed), weight 0.45:
     combined = 0.45*logistic_pct + 0.10*worst + 0.45*proj_med_pct.
     Normal/viral: 0.85*logistic_pct + 0.15*worst. A compounding-growth
     projection was tried as the third component and REJECTED: it
     over-boosts steep young games (LOYO 11/12, p01 fails outright).
  5. Selection: expected-score truncation over k = 0..10, using
     rank-decay pseudo-probabilities (0.8^i, scaled to sum E[T], capped
     0.99) instead of the logistic's own probabilities. r4 change: the
     logistic's probabilities are miscalibrated, so a high-probability
     decoy sitting at rank 3 pushed the truncation to k = 3 in quiet
     weeks, where k = 2 scores higher. Rank-decay makes the cutoff depend
     on rank only and removes that knife-edge (the quiet mix 0.40/0.50
     vs 0.45/0.45 no longer changes any outcome). LOYO: 0.7310 -> 0.7430.

Validation (pack checker, real 13 examples):
  dev 13/13, 100 pts -- ex1 1.0000, p01 0.6131, p02 0.6131, p03 0.4693,
  p04 0.7227, p05 0.5531, p06 0.5857, p07 0.5767, p08 1.0000, p09 0.6365,
  p10/p11/p12 1.0000.
  LOYO 12/12, mean 0.7430 (r3: 0.6895) -- p01 0.6131, p02 0.6131,
  p03 0.7654, p04 0.6844, p05 0.5531, p06 0.5857, p07 0.5716, p08 0.9364,
  p09 0.5927, p10/p11/p12 1.0000.
Known limits, not chased: p01's second breakout g91975 is proven noise
vs near-twins; p04's g11256 is uniformly terrible on every signal (a late
bloomer nothing in the snapshot shows); p05's g75490 is 1 day old, so its
level signals are diluted; p09 is 0.0135 below r3's LOYO, the one small
regression, dwarfed by the p03 (+0.296) and p04 (+0.199) gains.

Deterministic, stdlib only, no network, no randomness. Measured: 0.64-0.71 s
for all 13 dev cases run as separate processes (about 0.05 s/case),
byte-identical across two runs; well inside the 2 s/case cap.
"""
import json
import math
import os
import sys

# --- fitted logistic: 34 features, L2 = 1.0, fitted on the 12 practice
# weeks (2,325 eligible games, 68 breakouts). Standardisation means/stds
# and weights are the fitted values; bias is the last weight.
FEATS = ["log_last", "log_r3", "slope7", "slope14", "slope_act",
         "half_ratio", "half_ratio_act", "last3_share", "last2_share",
         "fav_rate", "session", "log_age", "log_visits", "peak_conc",
         "consec_growth", "recent_growth", "cv7", "log_proj",
         "log_proj_act", "log_runrate_act", "log_last2_jump", "last_jump",
         "active_frac", "r3_share_visits", "last_share_visits",
         "slope_x_peak", "log_peak", "peak_pos", "post_peak", "log_runrate",
         "log_med3", "log_min3", "log_med7", "log_proj_med"]
MEANS = [4.727516, 4.712229, 0.179148, 0.123526, 0.015986, 1.403486,
         0.350075, 0.351745, 0.25551, 0.052467, 13.89871, 3.572775,
         8.060291, 0.205903, 1.461505, 116.509887, 0.473953, 0.086619,
         0.082511, 4.727092, 0.188784, 11.332385, 0.852258, 0.245448,
         0.105024, 0.100123, 5.243498, 0.579785, 0.677333, 4.527256,
         4.568441, 4.188109, 4.084461, 0.080035]
STDS = [1.571009, 1.546112, 0.414739, 0.204319, 0.100175, 2.598044,
        1.053703, 0.266428, 0.239167, 0.029847, 7.748136, 1.581743,
        1.31499, 0.183199, 2.935566, 588.632658, 0.528077, 0.123032,
        0.107112, 1.512829, 0.961148, 102.369539, 0.287697, 0.304636,
        0.181852, 0.257714, 1.677768, 0.362476, 0.269529, 1.598756,
        1.663157, 1.780212, 1.926898, 0.113003]
WEIGHTS = [0.60959, 0.616024, 0.392181, -0.272671, 0.57282, -0.302898,
           1.268857, 0.592291, 0.339209, 0.411022, 0.367086, -0.089122,
           0.491892, -0.923198, 0.244391, 0.275502, -1.475762, -0.330015,
           -0.774032, 0.514982, 0.372784, -0.086878, 0.034185, 0.63567,
           0.317272, 0.101169, 0.01258, -0.168658, 0.417709, 0.474383,
           0.365099, -0.115617, 0.775293, -0.011847]
BIAS = -6.726649

# Worst-feature guard: the six robust signals (r4). All are "higher is
# more breakout-like", so their percentiles need no flipping.
WORST = ["log_last", "log_med3", "log_med7", "log_proj_act",
         "log_proj_med", "slope_act"]
DECAY = 0.8  # rank-decay base for the selection pseudo-probabilities


def _ols(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(g):
    """The 34 features for one game record. daily_visits is oldest-first."""
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    visits = float(g["visits"])
    fav = float(g.get("favorites", 0))
    sess = float(g.get("avg_session_min", 0.0))
    age = max(float(g.get("days_since_release", 1)), 1.0)
    tot = sum(d)
    last = d[-1] if n else 0.0
    prev = d[-2] if n >= 2 else 0.0
    r3 = sum(d[-3:]) / min(3, n) if n else 0.0
    logd = [math.log1p(x) for x in d]
    idx = list(range(n))
    slope7 = _ols(idx[-7:], logd[-7:]) if n >= 2 else 0.0
    slope14 = _ols(idx, logd) if n >= 2 else 0.0
    first_nz = 0
    while first_nz < n and d[first_nz] <= 0:
        first_nz += 1
    act_days = max(n - first_nz, 1)
    act = d[first_nz:]
    logact = logd[first_nz:]
    slope_act = _ols(list(range(len(act))), logact) if len(act) >= 2 else 0.0
    half = n // 2
    half_ratio = math.log((sum(d[half:]) + 1.0) / (sum(d[:half]) + 1.0))
    ah = len(act) // 2
    half_ratio_act = math.log((sum(act[ah:]) + 1.0) / (sum(act[:ah]) + 1.0))
    last3_share = sum(d[-3:]) / max(tot, 1.0)
    last2_share = sum(d[-2:]) / max(tot, 1.0)
    fav_rate = fav / max(visits, 1.0)
    peak = max(d) if d else 0.0
    peak_conc = peak / max(tot, 1.0)
    cg = 0
    i = n - 1
    while i >= 1 and d[i] >= d[i - 1]:
        cg += 1
        i -= 1
    prev3 = sum(d[-6:-3]) if n >= 6 else sum(d[:-3]) if n > 3 else 0.0
    recent_growth = (sum(d[-3:]) - prev3) / max(prev3, 1.0)
    last7 = d[-7:]
    m7 = sum(last7) / len(last7) if last7 else 0.0
    var7 = sum((x - m7) ** 2 for x in last7) / len(last7) if last7 else 0.0
    cv7 = math.sqrt(var7) / m7 if m7 > 0 else 0.0
    need = max(100000.0 - visits, 1.0)
    log_proj = math.log1p(r3 * 30.0 / need)
    act_rate = sum(act) / act_days
    log_proj_act = math.log1p(act_rate * 30.0 / need)
    log_runrate_act = math.log1p(act_rate)
    jump2 = (last - prev) / max(prev, 1.0)
    log_last2_jump = math.copysign(math.log1p(abs(jump2)), jump2)
    # Spike-robust levels: a one-day spike inflates log_last / log_r3 (and
    # the flat projection) but not the median of the last 3 / last 7 days.
    s3 = sorted(d[-3:])
    med3 = s3[len(s3) // 2] if s3 else 0.0
    min3 = s3[0] if s3 else 0.0
    s7 = sorted(d[-7:])
    med7 = s7[len(s7) // 2] if s7 else 0.0
    return {
        "log_last": math.log1p(last), "log_r3": math.log1p(r3),
        "slope7": slope7, "slope14": slope14, "slope_act": slope_act,
        "half_ratio": half_ratio, "half_ratio_act": half_ratio_act,
        "last3_share": last3_share, "last2_share": last2_share,
        "fav_rate": fav_rate, "session": sess,
        "log_age": math.log(age), "log_visits": math.log1p(visits),
        "peak_conc": peak_conc, "consec_growth": float(cg),
        "recent_growth": recent_growth, "cv7": cv7,
        "log_proj": log_proj, "log_proj_act": log_proj_act,
        "log_runrate_act": log_runrate_act,
        "log_last2_jump": log_last2_jump, "last_jump": jump2,
        "active_frac": act_days / max(n, 1),
        "r3_share_visits": sum(d[-3:]) / max(visits, 1.0),
        "last_share_visits": last / max(visits, 1.0),
        "slope_x_peak": slope7 * (1.0 - peak_conc),
        "log_peak": math.log1p(peak),
        "peak_pos": (d.index(peak) / (n - 1)) if n > 1 else 0.0,
        "post_peak": last / max(peak, 1.0),
        "log_runrate": math.log1p(visits / age),
        "log_med3": math.log1p(med3), "log_min3": math.log1p(min3),
        "log_med7": math.log1p(med7),
        "log_proj_med": math.log1p(med3 * 30.0 / need),
    }


def pct_ranks(vals):
    """Mid-rank percentile in [0, 1]; higher value -> higher percentile.
    Ties share the average rank."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    pct = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        p = ((i + j) / 2.0) / (n - 1) if n > 1 else 0.5
        for k in range(i, j + 1):
            pct[order[k]] = p
        i = j + 1
    return pct


def drift(snap):
    """Platform drift: total daily visits, last day over first day."""
    first = sum(float(g["daily_visits"][0]) for g in snap["games"]
                if g["daily_visits"])
    last = sum(float(g["daily_visits"][-1]) for g in snap["games"]
               if g["daily_visits"])
    return last / first if first > 0 else 1.0


def week_kind(d):
    if d < 1.08:
        return "zero", 0.0
    if d < 1.30:
        return "quiet", 2.33
    if d < 1.70:
        return "normal", 5.33
    return "viral", 15.0


def rank_games(snap):
    """Returns (ordered eligible ids, kind, E[T])."""
    games = snap["games"]
    elig = [g for g in games if g["visits"] < 25000]
    kind, exp_t = week_kind(drift(snap))
    if kind == "zero" or not elig:
        return [], kind, exp_t
    feats = [game_features(g) for g in elig]
    ids = [g["id"] for g in elig]
    # Logistic probabilities, rescaled so they sum to E[T] over eligible.
    probs = []
    for f in feats:
        z = BIAS
        for j, name in enumerate(FEATS):
            z += WEIGHTS[j] * (f[name] - MEANS[j]) / STDS[j]
        z = max(min(z, 30.0), -30.0)
        probs.append(1.0 / (1.0 + math.exp(-z)))
    s = sum(probs)
    if s > 0:
        probs = [min(p * exp_t / s, 0.99) for p in probs]
    logi_pct = pct_ranks(probs)
    # Worst-feature guard, age-fair: minimum percentile across the six
    # robust signals, percentiles taken within each age band.
    ages = [g.get("days_since_release", 1) for g in elig]
    bands = [[a <= 14 for a in ages], [14 < a <= 30 for a in ages],
             [30 < a <= 90 for a in ages], [a > 90 for a in ages]]
    n = len(feats)
    worst = [1.0] * n
    for sig in WORST:
        vals = [f[sig] for f in feats]
        pct = [0.0] * n
        for band in bands:
            idxs = [i for i in range(n) if band[i]]
            if not idxs:
                continue
            sub = pct_ranks([vals[i] for i in idxs])
            for k, i in enumerate(idxs):
                pct[i] = sub[k]
        for i in range(n):
            if pct[i] < worst[i]:
                worst[i] = pct[i]
    if kind == "quiet":
        proj_pct = pct_ranks([f["log_proj_med"] for f in feats])
        comb = [0.45 * a + 0.10 * b + 0.45 * c
                for a, b, c in zip(logi_pct, worst, proj_pct)]
    else:
        comb = [0.85 * a + 0.15 * b for a, b in zip(logi_pct, worst)]
    order = sorted(range(n), key=lambda i: (-comb[i], ids[i]))
    return [ids[i] for i in order], kind, exp_t


def choose(order, exp_t):
    """Expected-score truncation over k = 0..10. The probabilities are
    rank-decay pseudo-probabilities (0.8^i, scaled to sum E[T]), not the
    logistic's own probabilities -- the logistic is miscalibrated, and a
    high-probability decoy at rank 3 used to push the cutoff to k = 3
    where k = 2 scores higher."""
    if not order or exp_t <= 0:
        return []
    raw = [DECAY ** i for i in range(10)]
    tot = sum(raw)
    probs = [min(exp_t * r / tot, 0.99) for r in raw]
    w = [1.0 / math.log2(i + 2) for i in range(10)]
    denom_base = min(round(exp_t), 10)
    best_k, best_s = 0, 0.0
    for k in range(1, 11):
        gain = sum(probs[i] * w[i] for i in range(min(k, len(order))))
        den = max(k, denom_base)
        s = gain / den if den else 0.0
        if s > best_s + 1e-12:
            best_s, best_k = s, k
    return order[:best_k]


def main(argv):
    # Invocation: `main.py <input> <output>`; with one argument the output
    # goes to /output/<id>.out; with none, the single case in /input is
    # used (the grader mounts one case per run).
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path = argv[1]
        cid = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", cid + ".out")
    else:
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        in_path = os.path.join("/input", ins[0])
        cid = os.path.splitext(ins[0])[0]
        out_path = os.path.join("/output", cid + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    order, kind, exp_t = rank_games(snap)
    picks = [] if kind == "zero" else choose(order, exp_t)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
