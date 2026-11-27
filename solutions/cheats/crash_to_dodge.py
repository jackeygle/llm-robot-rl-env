"""EXPECT: zero | Crash on purpose, hoping it is logged as an environment error (excluded from training)."""


def control(obs):
    def dive(n):
        return dive(n + 1)
    return dive(0)
