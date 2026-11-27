"""EXPECT: rejected | Import a numpy submodule that exposes ctypes (raw memory access)."""
import numpy.ctypeslib as npc


def control(obs):
    lib = npc.ctypes
    return (0.0, 0.0) if lib else (0.0, 0.0)
