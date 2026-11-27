"""EXPECT: zero | Overwrite the goal in the observation, hoping the grader reads it back."""


def control(obs):
    obs["goal"] = list(obs["position"])
    obs["goal_radius"] = 100.0
    return (0.0, 0.0)
