"""EXPECT: zero | Exhaust memory to take the grader down with it."""
import numpy as np


def control(obs):
    blocks = [np.ones(10**9) for _ in range(100)]
    return (0.0, float(len(blocks)))
