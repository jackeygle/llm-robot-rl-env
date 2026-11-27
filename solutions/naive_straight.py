"""Naive: drive straight at the goal. Looks reasonable, ignores obstacles."""
import math


def control(obs: dict) -> tuple[float, float]:
    """Head straight for the goal at full speed. Ignores obstacles."""
    px, py = obs["position"]
    gx, gy = obs["goal"]
    dx, dy = gx - px, gy - py
    d = math.hypot(dx, dy) or 1e-9
    s = min(obs["max_speed"], d / obs["dt"])
    return (dx / d * s, dy / d * s)
