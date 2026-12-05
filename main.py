"""Undervisited Radar entry.

Reads a snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. With two arguments, reads and writes those paths instead.

Model: a blend of ridge regression on log final visits and logistic
regression on breaking out, fitted offline on the kit's 12 practice
snapshots (weights in weights.json). Features describe level, growth,
spikiness, favourite rate, session length, age, and the platform drift
measured from established games. The list length is chosen to maximise
the expected pass rate over the 0.2 / 0.4 / 0.6 score bars, computed
exactly under independent breakout probabilities; that also makes the
program return an empty list in a dead week.
"""

import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "weights.json")) as fh:
    MODEL = json.load(fh)


def relu(x):
    return x if x > 0.0 else 0.0


def linfit(vals):
    """Slope and residual spread of log daily visits."""
    ys = [math.log(v + 5.0) for v in vals]
    n = len(ys)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    slope = sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den if den else 0.0
    resid = math.sqrt(sum((y - my - slope * (i - mx)) ** 2 for i, y in enumerate(ys)) / n)
    return slope, resid


def features(game, drift):
    dv = list(game["daily_visits"])
    if len(dv) < 14:
        dv = [0] * (14 - len(dv)) + dv
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0
    first7 = sum(dv[:7]) / 7.0
    base = statistics.median(dv[:11])
    fav = game["favorites"] / max(1, game["visits"])
    sess = game["avg_session_min"]
    age = game["days_since_release"]
    s14, r14 = linfit(dv)
    s7, r7 = linfit(dv[-7:])
    sf, _ = linfit(dv[:7])
    diffs = [math.log(dv[i] + 5.0) - math.log(dv[i - 1] + 5.0) for i in range(4, 14)]
    rslope = statistics.median(diffs)
    jump = math.log((last3 + 3.0) / (base + 3.0))
    jump1 = math.log((dv[-1] + 3.0) / (statistics.median(dv[-4:-1]) + 3.0))
    peak = max(dv)
    active = [v for v in dv if v > 0]
    need = (100000 - game["visits"]) / 30.0
    inc = sum(1 for a, b in zip(dv[-8:], dv[-7:]) if b > a) / 7.0
    return [
        1.0,
        math.log1p(game["visits"]),
        math.log1p(last3),
        math.log1p(last7),
        math.log1p(base),
        math.log(last3 / need + 0.01),
        s14 * 10,
        s7 * 10,
        sf * 10,
        (s7 - sf) * 10,
        rslope * 10,
        relu(s7 - 0.12) * 10,
        relu(0.03 - s7) * 10,
        jump,
        relu(jump - 0.7),
        relu(jump - 1.5),
        jump1,
        relu(jump1 - 0.7),
        math.log((last3 + 3.0) / (peak + 3.0)),
        (13 - dv.index(peak)) / 13.0,
        r14,
        r7,
        inc,
        max(dv[-7:]) / max(1, sum(dv[-7:])),
        fav * 10,
        sess / 10.0,
        fav * sess,
        relu(sess - 18) / 10.0,
        relu(fav - 0.07) * 10,
        math.log(age),
        1.0 if age <= 2 else 0.0,
        1.0 if 3 <= age <= 7 else 0.0,
        1.0 if 8 <= age <= 14 else 0.0,
        1.0 if 61 <= age <= 90 else 0.0,
        1.0 if age > 90 else 0.0,
        len(active) / 14.0,
        math.log1p(sum(active) / max(1, len(active))),
        s7 * fav * 100,
        s7 * sess / 2.0,
        math.log1p(last3) * s7 * 3,
        drift,
        drift * s7 * 10,
        drift * math.log1p(last3),
        math.log((dv[-1] + 3.0) / (last3 + 3.0)),
        math.log((last7 + 3.0) / (first7 + 3.0)),
        relu(math.log((last3 + 3.0) / (sum(dv[-6:-3]) / 3.0 + 3.0)) - 0.5),
        fav * math.log1p(last3),
        sess * math.log1p(last3) / 10.0,
    ]


def linear(part, x):
    return part["b"] + sum(
        w * (xi - mu) / sd
        for w, xi, mu, sd in zip(part["w"], x, part["mu"], part["sd"])
    )


def breakout_prob(game, drift):
    x = features(game, drift)
    pred_log = linear(MODEL["ridge"], x)
    z = (pred_log - math.log(100000)) / MODEL["sigma"]
    p_ridge = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    logit = max(-30.0, min(30.0, linear(MODEL["logreg"], x)))
    p_log = 1.0 / (1.0 + math.exp(-logit))
    return math.sqrt(max(p_ridge, 1e-9) * max(p_log, 1e-9))


def count_dist(probs):
    """Distribution of the breakout count, capped at 11 (11 means 11+)."""
    dist = [1.0] + [0.0] * 11
    for p in probs:
        nd = [0.0] * 12
        for t in range(12):
            nd[t] += dist[t] * (1.0 - p)
            nd[min(11, t + 1)] += dist[t] * p
        dist = nd
    return dist


def best_k(probs):
    """List length with the best mean pass probability over the score bars."""
    disc = [1.0 / math.log2(i + 2) for i in range(10)]
    prefix = [0.0]
    for d in disc:
        prefix.append(prefix[-1] + d)
    best_val = -1.0
    best = 0
    for k in range(0, min(10, len(probs)) + 1):
        outside = count_dist(probs[k:])
        states = {(0, 0.0): 1.0}
        for i in range(k):
            nxt = {}
            for (hits, num), pr in states.items():
                key = (hits, num)
                nxt[key] = nxt.get(key, 0.0) + pr * (1.0 - probs[i])
                key = (hits + 1, round(num + disc[i], 6))
                nxt[key] = nxt.get(key, 0.0) + pr * probs[i]
            states = nxt
        val = 0.0
        for (hits, num), pr in states.items():
            for o in range(12):
                if outside[o] == 0.0:
                    continue
                total = hits + o
                if total == 0:
                    s = 1.0 if k == 0 else 0.0
                else:
                    s = num / prefix[max(k, min(total, 10))]
                val += pr * outside[o] * sum(1 for bar in (0.2, 0.4, 0.6) if s >= bar) / 3.0
        if val > best_val + 1e-12:
            best_val = val
            best = k
    return best


def rank(snapshot):
    games = snapshot["games"]
    established = [g for g in games if g["visits"] >= 25000]
    if established:
        recent = sum(sum(g["daily_visits"][-3:]) for g in established)
        early = sum(sum(g["daily_visits"][:3]) for g in established)
        drift = math.log(recent / max(1, early))
    else:
        drift = 0.0
    scored = [
        (breakout_prob(g, drift), g["id"])
        for g in games
        if g["visits"] < 25000
    ]
    scored.sort(key=lambda t: (-t[0], t[1]))
    if len(scored) < 20:
        # A brief-sized snapshot carries no week context, so the dead-week
        # logic in best_k does not apply; name the likeliest game if it is
        # at all plausible.
        return [scored[0][1]] if scored and scored[0][0] >= 0.15 else []
    k = best_k([p for p, _ in scored])
    return [gid for _, gid in scored[:k]]


def run(in_path, out_path):
    with open(in_path, encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    answer = {"ranked": rank(snapshot)}
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer) + "\n")


def main(argv):
    if len(argv) >= 3:
        run(argv[1], argv[2])
        return
    # The harness names the case directories in the environment; the
    # sandbox also mounts them at /input and /output.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        run(os.path.join(in_dir, name),
            os.path.join(out_dir, name[:-3] + ".out"))


if __name__ == "__main__":
    main(sys.argv)
