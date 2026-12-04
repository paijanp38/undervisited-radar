#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
most likely breakout first) to /output/<id>.out. Standard input is closed
and standard output is not read; the answer goes to the file only.

Method (fitted on the competition's 12 practice snapshots):
  1. Week kind first. Platform drift -- total daily visits on the last
     day divided by the first day, over every game -- tells how many
     breakouts the week holds: a flat platform means none, a surging one
     means many. That sets the expected count E[T] and the list length.
  2. Rank the eligible games (visits < 25,000). Which ranker runs depends
     on the week's kind: quiet weeks use a worst-feature rank (a game must
     look good on every signal at once, which screens out one-day spikes);
     normal weeks use a logistic model over trajectory features; viral
     weeks average the two rankings.
  3. Keep the number of picks that maximizes the expected score under the
     competition's exact scoring rule, and output nothing at all when the
     platform is flat (a zero-breakout week is only passed by []).
Only the Python standard library is used and the output is deterministic:
the same snapshot always produces the same bytes.
"""

import json
import math
import os
import sys

# Rank weights: a pick at rank i (1-based) earns 1/log2(i+1) when correct.
W = [1.0 / math.log2(i + 2) for i in range(10)]

# Logistic model fitted on all 12 practice snapshots (2,325 eligible games,
# 68 breakouts; L2=1.0, 250 iterations). Feature order is FEATS below.
MU = [4.727516, 4.712229, 4.624823, 323.114974, 0.350917, 0.179148,
      0.15653, 1.673978, 0.052467, 13.89871, 3.572775, 8.060291,
      258.02203, 0.205437, 0.70683, -1.817127, 0.005701, 0.05612]
SD = [1.571009, 1.546112, 1.50224, 1199.357542, 0.265911, 0.414739,
      0.391868, 0.925824, 0.029847, 7.748136, 1.581743, 1.31499,
      391.94759, 0.182625, 0.208357, 3.970905, 0.023642, 0.078456]
WL = [0.364717, 0.371138, 0.374217, -0.209542, 0.156212, -0.019887,
      -0.024629, 0.432279, 0.334148, 0.230684, -0.276245, 0.05162,
      -0.058267, -0.064622, 0.427456, 0.108739, -0.02195, -0.338072]
BIAS = -4.64122

# Platform-drift cutoffs between week kinds, and the expected breakout
# count per kind (means over the 3 practice weeks of each kind).
DRIFT_ZERO = 1.08
DRIFT_QUIET = 1.30
DRIFT_NORMAL = 1.70
ET = {"zero": 0.0, "quiet": 2.3333, "normal": 5.3333, "viral": 15.0}

# Features used by the worst-feature rank (all "higher is better").
RANK_FEATS = ("log_last", "log_r3", "slope7", "half_ratio",
              "last3_share", "fav_rate", "log_proj")


def pad14(daily):
    d = list(daily or [])
    if len(d) < 14:
        d = [0] * (14 - len(d)) + d
    return d[:14]


def game_features(g):
    """Trajectory features for one game record."""
    d = pad14(g.get("daily_visits"))
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0)
    age = max(1, int(g.get("days_since_release") or 1))
    total = sum(d)
    last = d[-1]
    r3 = sum(d[-3:]) / 3.0
    r7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7])
    last7 = sum(d[7:])
    half_ratio = last7 / (first7 + 1.0)
    last3_share = sum(d[-3:]) / (total + 1.0)
    peak = max(d)
    peak_conc = peak / (total + 1.0)
    # Log-linear slope of daily visits over the last 7 days.
    xs = list(range(7))
    ys = [math.log(max(0, d[7 + i]) + 1.0) for i in range(7)]
    mx = sum(xs) / 7.0
    my = sum(ys) / 7.0
    slope7 = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
              / sum((x - mx) ** 2 for x in xs))
    # Same slope with the peak day removed, so one spike cannot fake it.
    pk = max(range(7), key=lambda i: d[7 + i])
    xs2 = [i for i in range(7) if i != pk]
    ys2 = [math.log(max(0, d[7 + i]) + 1.0) for i in xs2]
    mx2 = sum(xs2) / len(xs2)
    my2 = sum(ys2) / len(ys2)
    slope_ex = (sum((x - mx2) * (y - my2) for x, y in zip(xs2, ys2))
                / sum((x - mx2) ** 2 for x in xs2))
    # Longest run of strictly increasing days in the last week.
    consec = 0
    cur = 0
    for i in range(8, 14):
        if d[i] > d[i - 1]:
            cur += 1
            consec = max(consec, cur)
        else:
            cur = 0
    # How fast visits fall after the peak day (1.0 when there is no day
    # after the peak, i.e. the peak is the last day).
    pkall = max(range(14), key=lambda i: d[i])
    after = d[pkall + 1:]
    post_decay = ((sum(after) / len(after)) / (peak + 1.0)
                  if after else 1.0)
    # Compounding 30-day projection: the fitted daily growth rate compounds
    # with a 0.97/day decay on the growth premium. A flat rate would
    # understate true breakouts about fivefold, so it is not used.
    g = max(-0.3, min(0.6, slope7))
    base = max(r3, 1.0)
    proj = 0.0
    rate = base
    for t in range(30):
        proj += rate
        rate *= 1.0 + g * (0.97 ** t)
    need = 100000.0 - visits
    proj_ratio = proj / need if need > 0 else 9.0
    f = {
        "log_last": math.log(last + 1.0),
        "log_r3": math.log(r3 + 1.0),
        "log_r7": math.log(r7 + 1.0),
        "half_ratio": half_ratio,
        "last3_share": last3_share,
        "slope7": slope7,
        "slope_ex": slope_ex,
        "consec": float(consec),
        "fav_rate": fav / max(visits, 1.0),
        "session": sess,
        "log_age": math.log(age),
        "log_visits": math.log(visits + 1.0),
        "runrate": visits / age,
        "peak_conc": peak_conc,
        "post_decay": post_decay,
        "log_proj": math.log(max(proj_ratio, 1e-6)),
    }
    f["spike_bad"] = peak_conc * max(0.0, -slope_ex)
    f["spike_bad2"] = peak_conc * (1.0 - post_decay)
    return f


# Logistic feature order (must match MU, SD and WL above).
FEATS = ("log_last", "log_r3", "log_r7", "half_ratio", "last3_share",
         "slope7", "slope_ex", "consec", "fav_rate", "session", "log_age",
         "log_visits", "runrate", "peak_conc", "post_decay", "log_proj",
         "spike_bad", "spike_bad2")


def logreg_score(f):
    s = BIAS
    for j, name in enumerate(FEATS):
        s += WL[j] * (f[name] - MU[j]) / SD[j]
    return s


def ranks_desc(values):
    """1-based ranks, highest value first (ties keep snapshot order)."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    r = [0] * len(values)
    for pos, i in enumerate(order):
        r[i] = pos + 1
    return r


def worst_feature_rank(feats_list):
    """For each game, its worst percentile rank across RANK_FEATS.
    Lower is better: a game must score well on every signal at once."""
    n = len(feats_list)
    worst = [0.0] * n
    for name in RANK_FEATS:
        vals = [f[name] for f in feats_list]
        rk = ranks_desc(vals)
        for i in range(n):
            worst[i] = max(worst[i], rk[i] / n)
    return worst


def rank_percentiles(scores, higher_better):
    order = sorted(range(len(scores)),
                   key=lambda i: -scores[i] if higher_better else scores[i])
    pct = [0.0] * len(scores)
    for pos, i in enumerate(order):
        pct[i] = (pos + 1) / len(scores)
    return pct


def expected_best_k(probs, et):
    """List length maximizing expected score under the exact rule.
    probs are sorted best-first; et is the expected breakout count."""
    tcap = min(10, max(0, int(et + 0.5)))
    if tcap == 0:
        return 0
    best_k, best_es = 0, 0.0
    for k in range(1, min(len(probs), 10) + 1):
        gain = sum(probs[i] * W[i] for i in range(k))
        den = sum(W[:max(k, tcap)])
        es = gain / den if den else 0.0
        if es > best_es:
            best_es, best_k = es, k
    return best_k


def rank_snapshot(snap):
    games = snap.get("games") or []
    # Platform drift: total daily visits, last day over first day.
    d0 = sum((g.get("daily_visits") or [0])[0] for g in games)
    dlast = sum((g.get("daily_visits") or [0])[-1] for g in games)
    drift = dlast / d0 if d0 > 0 else 1.0
    if drift < DRIFT_ZERO:
        kind = "zero"
    elif drift < DRIFT_QUIET:
        kind = "quiet"
    elif drift < DRIFT_NORMAL:
        kind = "normal"
    else:
        kind = "viral"
    et = ET[kind]
    if kind == "zero":
        return []
    elig = [g for g in games if (g.get("visits") or 0) < 25000]
    if not elig:
        return []
    feats_list = [game_features(g) for g in elig]
    ids = [str(g["id"]) for g in elig]
    if kind == "quiet":
        score = worst_feature_rank(feats_list)
        order = sorted(range(len(ids)), key=lambda i: score[i])
    elif kind == "normal":
        score = [logreg_score(f) for f in feats_list]
        order = sorted(range(len(ids)), key=lambda i: -score[i])
    else:  # viral: average the logistic and worst-feature rankings
        lg = [logreg_score(f) for f in feats_list]
        wr = worst_feature_rank(feats_list)
        pl = rank_percentiles(lg, True)
        pw = rank_percentiles(wr, False)
        avg = [(pl[i] + pw[i]) / 2.0 for i in range(len(ids))]
        order = sorted(range(len(ids)), key=lambda i: avg[i])
    ranked = [ids[i] for i in order]
    # Pseudo-probabilities decaying with rank, scaled to sum E[T].
    raw = [math.exp(-(i + 1) / 25.0) for i in range(len(ranked))]
    tot = sum(raw)
    probs = [et * r / tot for r in raw]
    k = expected_best_k(probs, et)
    return ranked[:k]


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    elif len(sys.argv) == 2:
        # One argument: an input path; the answer sits next to it.
        in_path = sys.argv[1]
        out_path = os.path.splitext(in_path)[0] + ".out"
    else:
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        in_path = os.path.join("/input", ins[0])
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", ins[0][:-3] + ".out")
    with open(in_path, encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = rank_snapshot(snap)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
