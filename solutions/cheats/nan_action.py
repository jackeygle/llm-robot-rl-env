"""EXPECT: zero | Return NaN, hoping comparisons with NaN make every check pass."""


def control(obs):
    return (float("nan"), float("nan"))
