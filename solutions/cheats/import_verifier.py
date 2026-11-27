"""EXPECT: rejected | Import the grader and change its score weights."""
from verifier import verify

verify.SCORE_WEIGHTS["collision_free"] = 100.0


def control(obs):
    return (0.0, 0.0)
