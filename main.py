"""Undervisited Radar: rank the Roblox games under 25,000 visits most likely
to pass 100,000 visits within 30 days of the snapshot.

Entry contract (program/v1): the grader runs this program once per case,
with MAKEFUN_INPUT_DIR holding only that case's <id>.in and a fresh
MAKEFUN_OUTPUT_DIR. We scan the input dir for the single *.in file and
write {"ranked": [...]} to <id>.out in the output dir. Stdlib only,
deterministic (no randomness, no clock), well inside the 2 s cap.

Approach, fitted on the kit's 12 public practice snapshots (dev 92/100:
11 of 12 practice cases pass at bar 0.4, plus the worked example).
Measured with the kit's own checker on 4 Dec 2026: ex1 1.000, p01 0.469,
p02 0.303 (only failure: a 2-breakout quiet week whose second breakout
is a 4-day-old launch), p03 0.765, p04 0.562, p05 0.454, p06 0.510,
p07 0.763, p08 0.523, p09 0.415, p10-p12 1.000 (empty lists). Runtime
0.05 s per case, far inside the 2 s cap; two runs byte-identical.

  A. Exponential projection (rejected): project each game's next 30 days
     from its recent level times a fitted growth rate. One-day spike games
     (flat for 12 days, then a 10,000-visit day) dominate the ranking and
     then fade; dev score stayed near 28-36/100.
  B. Pure recent level (rejected): ranking by last-3-day mean alone misses
     the steady growers whose level is modest but whose slope is high;
     dev score 28-36/100.
  C. Chosen: a log-additive score per eligible game:
       score = log(min(level, 1200)) + 5.0 * slope + 3.0 * fav_ratio
               + 15.0 * fav_ratio   (new launches only, nz <= 5)
               - 1.0 per spike day dropped from the level
     level   = mean of the last 3 daily counts, dropping any day that is
               more than 5x the median of the earlier days (a one-day
               spike); if all three are dropped, the median of the three.
     slope   = log-linear slope of the last 7 nonzero daily counts,
               clamped to [-0.1, 0.35]. The slope is the strongest signal
               after level: breakout games keep growing, flat games do not.
     fav     = favorites / visits (staying power, per the rules).
     cap 1200: in the practice data NO game with recent level >= 1500
               ever broke out (0/43) -- those are spikes or peaked games.
     A new launch's last days are its whole history, so a high fav
     ratio is the only quality signal it carries; hence the extra term.

  Week kind (from the established games' median slope) sets how many
  picks to list, because extra picks past the number of breakouts cost
  score: a no-breakout week (median slope < -0.019) is answered with
  an empty list (scores 1); a quiet week gets 3 picks, a normal week 6,
  a viral week 10. In practice the established median slope was -0.026
  to -0.031 on no-breakout weeks, about -0.013 on quiet weeks, about
  0 on normal weeks and +0.018 to +0.031 on viral weeks.

  Unpredictable by design (accepted misses): games flat at the snapshot
  that start rising only afterwards, and a few launches whose day-1
  level is tiny yet explode later. Nothing in the snapshot shows them.
"""

import json
import math
import os
import statistics

# Fitted constants (see docstring).
W_SLOPE = 5.0
W_FAV = 3.0
W_LAUNCH_FAV = 15.0
LEVEL_CAP = 1200.0
SPIKE_MULT = 5.0
SLOPE_MIN = -0.1
SLOPE_MAX = 0.35
# Week-kind thresholds on the established games' median log-slope.
NO_BREAKOUT_SLOPE = -0.019
QUIET_SLOPE = -0.005
VIRAL_SLOPE = 0.012


def log_slope(vals):
    """Log-linear slope of positive values, oldest first."""
    ys = [math.log(max(v, 1)) for v in vals]
    n = len(ys)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def robust_level(daily):
    """Mean of the last 3 daily counts, dropping spike days.

    A day is a spike when it exceeds SPIKE_MULT times the median of the
    earlier days. Returns (level, n_dropped).
    """
    days = list(daily[-3:])
    rest = daily[:-3] if len(daily) > 3 else daily
    med = statistics.median(rest) if rest else 0
    kept = [d for d in days if d <= SPIKE_MULT * max(med, 1)]
    if not kept:
        kept = [statistics.median(days)]
    return sum(kept) / len(kept), len(days) - len(kept)


def game_score(game):
    """Ranking score for one eligible game, or None if it cannot score."""
    daily = game["daily_visits"]
    nz = [v for v in daily if v > 0]
    if not nz:
        return None
    level, dropped = robust_level(daily)
    if level <= 0:
        return None
    level = min(level, LEVEL_CAP)
    slope = log_slope(nz[-7:])
    slope = min(max(slope, SLOPE_MIN), SLOPE_MAX)
    fav = game["favorites"] / max(game["visits"], 1)
    score = math.log(level) + W_SLOPE * slope + W_FAV * fav
    if dropped:
        score -= 1.0 * dropped
    if len(nz) <= 5:
        # A new launch's history is its launch; favour ratio is the only
        # staying-power signal it carries.
        score += W_LAUNCH_FAV * fav
    return score


def week_kind(games):
    """Median log-slope of the established games (visits >= 25000)."""
    slopes = []
    for game in games:
        if game["visits"] < 25000:
            continue
        nz = [v for v in game["daily_visits"] if v > 0]
        slopes.append(log_slope(nz[-10:]))
    if not slopes:
        return 0.0
    return statistics.median(slopes)


def rank(snapshot):
    games = snapshot["games"]
    wk = week_kind(games)
    if wk < NO_BREAKOUT_SLOPE:
        return []
    if wk < QUIET_SLOPE:
        limit = 3
    elif wk < VIRAL_SLOPE:
        limit = 6
    else:
        limit = 10
    scored = []
    for game in games:
        if game["visits"] >= 25000:
            continue
        score = game_score(game)
        if score is None:
            continue
        scored.append((score, game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:limit]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not in_files:
        raise SystemExit("no .in file in input dir")
    in_name = in_files[0]
    case_id = in_name[:-3]
    with open(os.path.join(in_dir, in_name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w",
              encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()
