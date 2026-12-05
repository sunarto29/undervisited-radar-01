[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sunarto29/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sunarto29/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A blended ridge/logistic forecaster fitted on the kit's practice snapshots: it scores each eligible game from its level, growth, spikiness, favourite rate, session length, age and the platform drift, then picks the list length with the best expected pass rate over the score bars (an empty list in a dead week).

## Run

`python3 main.py` reads `/input/<id>.in` and writes `/output/<id>.out`. For a local check, `python3 main.py <input> <output>` does the same for one snapshot.
