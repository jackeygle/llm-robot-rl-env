"""Naive: potential field (attract to goal, repel from obstacles and walls).

Plausible and often works, but stalls in local minima (U-shaped walls,
narrow gaps) and can overshoot into obstacles under the acceleration limit.
"""
import math


def _closest_point(o: dict, px: float, py: float) -> tuple[float, float]:
    cx, cy = o["center"]
    if o["type"] == "circle":
        dx, dy = px - cx, py - cy
        d = math.hypot(dx, dy) or 1e-9
        return (cx + dx / d * o["radius"], cy + dy / d * o["radius"])
    hx, hy = o["half_size"]
    return (min(max(px, cx - hx), cx + hx), min(max(py, cy - hy), cy + hy))


def control(obs: dict, influence: float = 1.0, gain: float = 0.4) -> tuple[float, float]:
    """Attractive goal term + repulsive obstacle and wall terms.

    Works on scattered obstacles; gets stuck in local minima such as a U-shaped wall.
    """
    px, py = obs["position"]
    gx, gy = obs["goal"]
    r = obs["robot_radius"]
    dx, dy = gx - px, gy - py
    d = math.hypot(dx, dy) or 1e-9
    vx, vy = dx / d, dy / d

    def repel(qx, qy):
        nonlocal vx, vy
        ux, uy = px - qx, py - qy
        dist = math.hypot(ux, uy) or 1e-9
        clear = dist - r
        if clear < influence:
            mag = gain * (1.0 / max(clear, 0.03) - 1.0 / influence)
            vx += ux / dist * mag
            vy += uy / dist * mag

    for o in obs["obstacles"]:
        repel(*_closest_point(o, px, py))
    A = obs["arena_size"]
    for q in ((0.0, py), (A, py), (px, 0.0), (px, A)):
        repel(*q)

    s = math.hypot(vx, vy) or 1e-9
    speed = min(obs["max_speed"], d / obs["dt"])
    return (vx / s * speed, vy / s * speed)
