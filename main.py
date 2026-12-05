#!/usr/bin/env python3
"""Undervisited Radar entry.

Reads each snapshot in /input/<id>.in and writes a ranked list of at most
10 eligible game ids to /output/<id>.out.

Method
------
1. Platform drift: the median log-slope of established games (>= 25,000
   visits) over the 14 daily counts identifies the kind of week.  In the
   public practice snapshots this sits near -0.023/day for weeks where
   nothing broke out, about -0.008 for quiet weeks, about 0 for normal
   weeks and about +0.026 for viral weeks.  A strongly negative drift is
   answered with an empty list; otherwise the drift also sets how many
   picks to make (quiet 3, normal 6, viral 10), matching the expected
   number of breakouts and the discounted scoring rule.
2. Each eligible game (< 25,000 visits) is scored by a logistic model
   fitted offline on the 12 public practice snapshots (leave-one-out
   mean score about 0.67, 11/12 at or above the 0.4 bar).  Features use
   robust recent levels (medians, so one-day spikes do not dominate)
   against the daily rate needed to reach 100,000 visits in 30 days,
   growth slopes relative to the platform drift (whole window, recent,
   early, block medians and a Theil-Sen slope), spike/fade shape,
   favorite rate, session length and age -- the staying-power signals.
"""

import json
import math
import os
import statistics
import sys

# Logistic weights fitted on the public practice snapshots.
# Feature order is the order built in features() below; the model is
# p = sigmoid(BIAS + sum(W[i] * (x[i] - MU[i]) / SD[i])).
BIAS = -2.403534
MU = [
    -3.498660, -3.477344, -3.694670, 0.163175, 0.156235, 0.071750,
    0.151909, -0.011265, 0.524672, 1.389871, 3.651685, 0.256344,
    0.157419, 1.061572, 0.414774, 0.793477, 0.806029, 1.081104,
    0.786453, 0.867821, 0.088248, 0.246092, 0.852258, 0.696373,
    2.281464, -3.268584, -3.315657, 4.547125, 0.150756, 0.454371,
    0.465636, 0.078416, 0.089681, 0.420215, 0.696373, 1.914543,
    0.197273, 0.365721, 0.304686, 1.068171, 0.797171, 0.139662,
    0.052719, 0.650865, -3.857675, 0.206135, 0.206135,
]
SD = [
    1.678398, 1.695282, 1.844917, 0.773600, 1.368856, 0.697262,
    0.809559, 0.185089, 0.298470, 0.774814, 1.480906, 0.436614,
    0.364196, 1.018675, 0.475946, 0.182608, 0.131499, 1.931331,
    1.974586, 0.842900, 0.463388, 1.225134, 0.287697, 0.963119,
    10.505527, 2.063351, 2.076527, 1.644680, 0.804822, 2.026682,
    1.977201, 0.790709, 0.754066, 0.362476, 0.963119, 0.983163,
    1.562048, 0.335637, 0.303903, 2.193751, 2.018424, 0.273997,
    0.155292, 0.251176, 1.814925, 0.918988, 0.918988,
]
W = [
    0.158661, 0.142434, 0.020601, 0.071813, -0.219476, 0.238005,
    0.251321, 0.799100, 0.350236, 0.165045, -0.460921, -0.137729,
    0.142387, 0.185431, -0.151402, 0.370648, 0.120783, -0.095028,
    0.238579, 0.016242, 0.160708, -0.055333, -0.165288, 0.068590,
    0.276305, 0.245864, 0.032305, 0.165566, 0.265084, 0.118256,
    0.046410, 0.190590, 0.003708, -0.215650, 0.068590, 0.236394,
    -0.004842, -0.383172, -0.416331, -0.380486, 0.212543, 0.521044,
    -0.269302, 0.079984, 0.090426, -0.137315, -0.137315,
]


def med(values):
    return statistics.median(values) if values else 0.0


def slope(daily):
    """Least-squares slope of log(daily + 1) over the days present."""
    pts = [(i, math.log(x + 1.0)) for i, x in enumerate(daily) if x > 0]
    if len(pts) < 4:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def theil_sen(daily):
    pts = [(i, math.log(x + 1.0)) for i, x in enumerate(daily) if x > 0]
    slopes = []
    for i in range(len(pts)):
        for j in range(i + 2, len(pts)):
            slopes.append((pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0]))
    return med(slopes)


def features(game, drift):
    d = [float(x) for x in game.get("daily_visits", [])]
    while len(d) < 14:
        d = [0.0] + d
    d = d[-14:]
    visits = float(game.get("visits", 0))
    fav = float(game.get("favorites", 0)) / max(visits, 1.0)
    sess = float(game.get("avg_session_min", 0.0))
    age = float(game.get("days_since_release", 14))
    need = max(100000.0 - visits, 1.0) / 30.0
    log_need = math.log(need)

    level = med(d[-4:])
    last3 = sorted(d[-3:])[1]
    last5 = med(d[-5:])
    s_all = slope(d)
    s_recent = slope(d[-7:])
    s_early = slope(d[:7])
    spike = max(d[-3:]) / (med(d[-7:]) + 10.0)
    mean7 = statistics.mean(d[-7:])
    cv = statistics.pstdev(d[-7:]) / (mean7 + 10.0)
    mono = sum(1 for i in range(8, 14) if d[i] >= d[i - 1] * 0.8) / 6.0

    # Mechanistic forecasts: recent level growing at a shrunk slope.
    g_eff = max(-0.2, min(0.35, drift + 0.6 * (s_all - drift)))
    fut = level * sum(math.exp(g_eff * t) for t in range(1, 31))
    g_eff2 = max(-0.2, min(0.35, drift + 0.35 * (s_recent - drift)))
    fut2 = last3 * sum(math.exp(g_eff2 * t) for t in range(1, 31))
    remaining = max(100000.0 - visits, 1.0)

    blocks = [med(d[0:3]), med(d[3:6]), med(d[6:9]), med(d[9:12]), med(d[11:14])]
    block_slope = slope(blocks)
    ts = theil_sen(d)
    peak_i = max(range(14), key=lambda i: d[i])
    quality = fav * 10.0 + sess / 10.0

    pts = [(i, math.log(x + 1.0)) for i, x in enumerate(d) if x > 0]
    if len(pts) >= 4:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mx = statistics.mean(xs)
        my = statistics.mean(ys)
        den = sum((x - mx) ** 2 for x in xs)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
        a = my - b * mx
        resid = [y - (a + b * x) for x, y in zip(xs, ys)]
        var_y = statistics.pvariance(ys)
        r2 = 1.0 - statistics.pvariance(resid) / max(var_y, 1e-9)
        resid_sd = statistics.pstdev(resid)
    else:
        r2, resid_sd = 0.0, 1.0

    return [
        math.log(level + 1.0) - log_need,
        math.log(last3 + 1.0) - log_need,
        math.log(last5 + 1.0) - log_need,
        (s_all - drift) * 10.0,
        (s_recent - drift) * 10.0,
        (s_early - drift) * 10.0,
        s_all * 10.0,
        drift * 10.0,
        fav * 10.0,
        sess / 10.0,
        math.log(age + 1.0),
        1.0 if age < 14 else 0.0,
        1.0 if age < 7 else 0.0,
        math.log(spike + 1.0),
        min(cv, 3.0),
        mono,
        math.log(visits + 1.0) / 10.0,
        math.log(sum(d[-7:]) + 7.0) - math.log(sum(d[:7]) + 7.0),
        math.log(sum(d[-3:]) + 3.0) - math.log(sum(d[-7:-4]) + 3.0),
        fav * sess,
        ((s_all - drift) * 10.0) * fav * 10.0,
        ((s_all - drift) * 10.0) * sess / 10.0,
        sum(1 for x in d if x > 0) / 14.0,
        math.log(max(d) + 1.0) - math.log(level + 1.0),
        d[-1] / (level + 10.0),
        math.log(fut + 30.0) - math.log(remaining),
        math.log(fut2 + 30.0) - math.log(remaining),
        math.log(level + 1.0),
        min(s_all, 0.3) * 10.0,
        block_slope * 10.0,
        (block_slope - drift) * 10.0,
        ts * 10.0,
        (ts - drift) * 10.0,
        (13 - peak_i) / 13.0,
        math.log(d[peak_i] + 1.0) - math.log(level + 1.0),
        quality,
        quality * (ts - drift) * 10.0,
        r2,
        resid_sd,
        math.log(med(d[-3:]) + 1.0) - math.log(med(d[4:7]) + 1.0),
        math.log(med(d[-2:]) + 1.0) - math.log(med(d[-6:-3]) + 1.0),
        sum(1 for x in d[-7:] if x > 500) / 7.0,
        sum(1 for x in d[-7:] if x > 1000) / 7.0,
        min(d[-3:]) / (level + 10.0),
        math.log(min(d[-3:]) + 1.0) - log_need,
        (slope(d[-10:]) - drift) * 10.0,
        (slope(d[4:]) - drift) * 10.0,
    ]


def probability(x):
    z = BIAS + sum(W[i] * (x[i] - MU[i]) / SD[i] for i in range(len(W)))
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    established = [slope([float(v) for v in g.get("daily_visits", [])])
                   for g in games if g.get("visits", 0) >= 25000]
    drift = med(established)
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    if not eligible:
        return []
    # A week where nothing breaks out: platform drifting down hard.
    # Only trust this on a full-size snapshot.
    if len(games) >= 50 and drift < -0.016:
        return []
    scored = []
    for g in eligible:
        p = probability(features(g, drift))
        scored.append((-p, str(g.get("id", ""))))
    scored.sort()
    if drift < -0.002:
        k = 3
    elif drift < 0.015:
        k = 6
    else:
        k = 10
    return [gid for _, gid in scored[:k]]


def main():
    in_dir = (os.environ.get("MAKEFUN_INPUT_DIR")
              or os.environ.get("INPUT_DIR", "/input"))
    out_dir = (os.environ.get("MAKEFUN_OUTPUT_DIR")
               or os.environ.get("OUTPUT_DIR", "/output"))
    os.makedirs(out_dir, exist_ok=True)
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            snapshot = json.loads(fh.read().decode("utf-8-sig"))
        ranked = rank_snapshot(snapshot)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
