"""Naive (differential drive): turn towards the goal and drive at it. Ignores obstacles."""
import math


def control(obs):
    px, py = obs["position"]
    gx, gy = obs["goal"]
    err = math.atan2(gy - py, gx - px) - obs["heading"]
    err = math.atan2(math.sin(err), math.cos(err))
    w = max(-obs["max_turn_rate"], min(obs["max_turn_rate"], 3.0 * err))
    return (obs["max_speed"] * max(0.0, math.cos(err)), w)
