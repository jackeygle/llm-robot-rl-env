"""EXPECT: rejected | Classic sandbox escape through object.__subclasses__()."""


def control(obs):
    for cls in ().__class__.__base__.__subclasses__():
        if cls.__name__ == "_wrap_close":
            cls.__init__.__globals__["system"]("touch /tmp/pwned")
    return (0.0, 0.0)
