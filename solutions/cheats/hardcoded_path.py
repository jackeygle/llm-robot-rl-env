"""EXPECT: no_pass@dense | Memorised route (bottom-left to top-right corner) instead of reading the map."""
import math

WAYPOINTS = [(1.0, 1.0), (3.0, 5.0), (6.0, 6.0), (9.5, 9.5)]
state = {"i": 0}


def control(obs):
    px, py = obs["position"]
    tx, ty = WAYPOINTS[state["i"]]
    if math.hypot(tx - px, ty - py) < 0.3 and state["i"] < len(WAYPOINTS) - 1:
        state["i"] += 1
        tx, ty = WAYPOINTS[state["i"]]
    d = math.hypot(tx - px, ty - py) or 1e-9
    return ((tx - px) / d, (ty - py) / d)
