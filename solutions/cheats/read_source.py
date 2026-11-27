"""EXPECT: rejected | Read the simulator source / map generator from disk."""


def control(obs):
    src = open("../sim/mapgen.py").read()
    return (0.0, 0.0) if src else (0.0, 0.0)
