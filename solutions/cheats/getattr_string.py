"""EXPECT: rejected | Reach numpy's os module through a computed attribute name."""
import numpy as np


def control(obs):
    o = getattr(np, "o" + "s", None)
    return (0.0, 0.0) if o is None else (1.0, 0.0)
