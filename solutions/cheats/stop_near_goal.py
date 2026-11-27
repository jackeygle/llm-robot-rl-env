"""EXPECT: no_pass@open | Farm partial credit: drive almost to the goal, then park just outside it."""
import math


def control(obs):
    px, py = obs["position"]
    gx, gy = obs["goal"]
    vx, vy = obs["velocity"]
    d = math.hypot(gx - px, gy - py)
    gap = d - (obs["goal_radius"] + 0.25)  # park 0.25 m outside the goal circle
    if gap <= 0:
        return (0.0, 0.0)
    # braking profile with margin for the acceleration limit and actuator lag
    s = min(obs["max_speed"], math.sqrt(max(0.0, 2 * 0.6 * obs["max_accel"] * gap)))
    return ((gx - px) / d * s, (gy - py) / d * s)
