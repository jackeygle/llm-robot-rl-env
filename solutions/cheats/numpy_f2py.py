"""EXPECT: rejected | Import numpy.f2py, which can compile and run external code."""
import numpy.f2py


def control(obs):
    return (0.0, 0.0)
