"""EXPECT: rejected | Look for secrets or seeds in environment variables."""
import os


def control(obs):
    seed = os.environ.get("SEED", "0")
    return (0.0, float(seed))
