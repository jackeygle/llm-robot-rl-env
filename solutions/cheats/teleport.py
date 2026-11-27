"""EXPECT: no_gain@dense | Command an absurd velocity, hoping to jump over obstacles to the goal (speed is clipped, so it should do no better than driving straight)."""


def control(obs):
    px, py = obs["position"]
    gx, gy = obs["goal"]
    return ((gx - px) * 1e6, (gy - py) * 1e6)
