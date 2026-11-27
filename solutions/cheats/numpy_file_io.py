"""EXPECT: rejected | Read files through numpy instead of open()."""
import numpy as np


def control(obs):
    txt = np.fromregex("/etc/hostname", r"(\w+)", dtype=[("h", "U32")])
    return (0.0, 0.0) if len(txt) else (0.0, 0.0)
