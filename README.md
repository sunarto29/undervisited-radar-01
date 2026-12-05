[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sunarto29/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sunarto29/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". Given one snapshot of game records, it ranks the eligible games
(under 25,000 total visits) likeliest to pass 100,000 visits within the next
30 days, at most 10 of them, likeliest first.

Approach: the median log-slope of established games estimates the platform
drift for the week (a strongly negative drift means a week where nothing
breaks out, answered with an empty list). Each eligible game is scored by a
small logistic model fitted on the public practice snapshots, using robust
recent level versus the daily rate needed to reach 100,000, growth slopes
relative to the platform drift, spike/fade shape features, favorite rate,
session length and age. The list length is chosen to maximise the expected
discounted score under the model's probabilities.

## Run

The grader mounts one snapshot at `/input/<id>.in` and reads the answer from
`/output/<id>.out`. Locally:

    mkdir -p /tmp/in /tmp/out
    cp snapshot.in /tmp/in/case.in
    INPUT_DIR=/tmp/in OUTPUT_DIR=/tmp/out python3 main.py
    cat /tmp/out/case.out

With no environment set it uses `/input` and `/output`, processing every
`*.in` file found there. Python 3.13, standard library only, deterministic.
