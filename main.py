"""Rank the games most likely to break out past 100,000 visits.

Reads one snapshot per file from MAKEFUN_INPUT_DIR and writes one ranked
list per file to MAKEFUN_OUTPUT_DIR. Pure standard library, deterministic.
"""

import json
import math
import os

ELIGIBLE_MAX = 25000
TARGET = 100000
MAX_PICKS = 10

# Tuned constants (fit on the 12 public practice snapshots).
W_LEVEL = 1.0
W_GROWTH = 2.0
W_FAV_LIN = 15.0
W_SESS = 0.3
GROWTH_CAP = 5.0
OVER_AT = 6.0
OVER_PEN = 1.0
AGE60 = 0.05
AGE30 = 0.8
LAUNCH_LVL_W = 0.5
LAUNCH_PRIOR = 2.2
LAUNCH_Q_MULT = 1.0
REL_CUT = 3.0
T_QUIET = 1.0
T_VIRAL = 1.15
K_QUIET = 3
K_NORMAL = 6


def median(xs):
    ordered = sorted(xs)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def game_features(game):
    """Summarise one game's 14-day history, robust to one-day spikes."""
    daily = game.get("daily_visits") or []
    age = game.get("days_since_release") or 1
    if age < len(daily):
        tail = list(daily[len(daily) - age:])
    else:
        tail = list(daily)
    if not tail:
        tail = list(daily)
    # Cut the tail at a one-day spike: a jump of 4x or more to 1500+ visits
    # in the last few days is a spike that fades, not sustained growth.
    cut = len(tail)
    for pos in range(len(tail) - 1, max(0, len(tail) - 6), -1):
        prev = tail[pos - 1]
        if prev > 0 and tail[pos] > 4.0 * prev and tail[pos] >= 1500:
            cut = pos
    clean = tail[:cut] if cut < len(tail) else tail
    size = len(clean)
    level = median(clean[-3:])
    if size >= 6:
        half = size // 2
        early = sum(clean[:half]) / half
        late = sum(clean[half:]) / (size - half)
        if early > 0:
            growth = late / early
        else:
            growth = 2.0 if late > 0 else 1.0
    elif size >= 2:
        early = sum(clean[:-1]) / (size - 1)
        if early > 0:
            growth = clean[-1] / early
        else:
            growth = 2.0
    else:
        growth = None
    visits = game.get("visits") or 0
    favorites = game.get("favorites") or 0
    fav_share = favorites / visits if visits > 0 else 0.0
    return {
        "level": level,
        "growth": growth,
        "fav": fav_share,
        "sess": game.get("avg_session_min") or 0.0,
        "age": age,
        "visits": visits,
        "size": size,
        "spiked": cut < len(tail),
    }


def game_score(feat):
    """Log-scale score: recent level x sustained growth x staying power."""
    if feat["level"] <= 0:
        return -1e18
    fav_term = W_FAV_LIN * (min(feat["fav"], 0.13) - 0.05)
    sess_term = W_SESS * min(max(feat["sess"] - 5.0, 0.0), 25.0) / 25.0
    if feat["age"] >= 60:
        age_factor = AGE60
    elif feat["age"] >= 30:
        age_factor = AGE30
    else:
        age_factor = 1.0
    if feat["growth"] is None:
        # Single-day launch: no trajectory yet, judge on level + quality.
        total = (
            LAUNCH_LVL_W * math.log(feat["level"] + 1.0)
            + W_GROWTH * math.log(LAUNCH_PRIOR)
            + LAUNCH_Q_MULT * (fav_term + sess_term)
        )
    else:
        growth = feat["growth"]
        capped = min(growth, GROWTH_CAP)
        total = (
            W_LEVEL * math.log(feat["level"] + 1.0)
            + W_GROWTH * math.log(capped)
            + fav_term
            + sess_term
        )
        if growth > OVER_AT:
            total -= OVER_PEN * math.log(growth / OVER_AT)
    return total + math.log(age_factor)


def strong_count(feats):
    """How many eligible games look like plausible sustained growers."""
    count = 0
    for feat in feats:
        if (
            feat["growth"] is not None
            and 1.8 <= feat["growth"] <= 6.0
            and 150 <= feat["level"] <= 2000
            and feat["fav"] >= 0.04
            and feat["age"] < 60
            and not feat["spiked"]
        ):
            count += 1
    return count


def median_growth(feats):
    """Median weekly growth across eligible games with a full history."""
    values = sorted(
        feat["growth"]
        for feat in feats
        if feat["growth"] is not None and feat["size"] >= 6
    )
    if not values:
        return 0.0
    return values[len(values) // 2]


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    feats = []
    seen_ids = set()
    for game in games:
        gid = game.get("id")
        if not isinstance(gid, str) or gid in seen_ids:
            continue
        seen_ids.add(gid)
        if (game.get("visits") or 0) >= ELIGIBLE_MAX:
            continue
        feats.append((gid, game_features(game)))
    if not feats:
        return []
    # A week with no plausible grower at all is a no-breakout week:
    # any pick scores 0 there, while the empty list scores 1.
    strong = strong_count([feat for _, feat in feats])
    climate = median_growth([feat for _, feat in feats])
    if strong == 0:
        return []
    if strong <= 1 and climate < 1.0:
        return []
    scored = []
    for gid, feat in feats:
        if feat["level"] <= 0:
            continue
        scored.append((game_score(feat), gid))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))
    # The week's growth climate predicts how many games broke out:
    # quiet weeks break 2-4, normal 4-8, viral 11-18. Extra picks past
    # the breakout count only grow the score's denominator, so the list
    # stays short in quiet weeks and full in viral ones.
    if climate < T_QUIET:
        limit = K_QUIET
    elif climate < T_VIRAL:
        limit = K_NORMAL
    else:
        limit = MAX_PICKS
    best = scored[0][0]
    picks = []
    for score, gid in scored:
        if len(picks) >= limit:
            break
        if score < best - REL_CUT:
            break
        picks.append(gid)
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        try:
            with open(in_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
        except (OSError, ValueError):
            continue
        ranked = rank_snapshot(snapshot)
        stem = name[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
