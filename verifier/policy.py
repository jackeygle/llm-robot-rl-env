"""What a submission may contain and how much it may consume.

Static rules (checked on the AST before anything runs) and runtime limits
(enforced in the sandbox process). The static rules are defence in depth: the
real guarantee is that the controller runs in a separate process that never
holds simulator state, and that scoring happens outside that process.
"""

# The only file a submission may add or change ("diff whitelist").
ALLOWED_FILES = frozenset({"controller.py"})
ENTRY_POINT = "control"
MAX_CODE_BYTES = 20_000

ALLOWED_IMPORTS = frozenset({
    "math", "cmath", "numpy", "heapq", "bisect", "collections", "itertools",
    "functools", "typing", "dataclasses", "statistics",
})

# Builtins that are never available (also missing from the sandbox's builtins).
# getattr/setattr/delattr stay banned: with a computed string they would bypass the
# "no attributes starting with _" rule. type/object/super/property are allowed: the
# baseline showed models use them in ordinary dataclasses, and every escape through
# them needs a dunder attribute, which is banned separately.
BANNED_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help",
    "memoryview", "__builtins__", "__loader__", "__spec__",
})

# Attribute names and import path components that are never allowed:
# numpy entry points that touch files, raw memory or C code, and module objects.
BANNED_ATTRS = frozenset({
    "load", "loadtxt", "fromfile", "fromregex", "genfromtxt", "memmap", "save", "savez", "dump", "dumps",
    "savez_compressed", "savetxt", "tofile", "ctypeslib", "ctypes", "lib", "DataSource",
    "f2py", "testing", "distutils",
    # module objects reachable as attributes of allowed modules (e.g. numpy.os if present)
    "os", "sys", "subprocess", "builtins", "importlib", "shutil", "socket", "pathlib", "io",
    "gc", "inspect", "pickle", "marshal", "signal", "threading", "multiprocessing", "resource",
})

# Dunder attributes that ordinary code needs (super().__init__()). Escapes need another
# dunder in the chain (__class__, __subclasses__, __globals__, ...), which stays banned.
ALLOWED_DUNDER_ATTRS = frozenset({"__init__"})

SAFE_BUILTINS = (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float",
    "frozenset", "hasattr", "int", "isinstance", "iter", "len", "list", "map", "max",
    "min", "next", "pow", "print", "range", "reversed", "round", "set", "slice",
    "sorted", "str", "sum", "tuple", "zip", "True", "False", "None",
    "type", "object", "super", "classmethod", "staticmethod", "property", "callable", "repr", "format", "chr", "ord", "hash", "id",
    "Exception", "ValueError", "TypeError", "IndexError", "KeyError",
    "ZeroDivisionError", "ArithmeticError", "RuntimeError", "StopIteration",
    "NotImplementedError", "AssertionError",
)

# Runtime limits.
STEP_TIMEOUT_S = 0.5          # wall time for one control() call
FIRST_STEP_TIMEOUT_S = 2.0    # first call of each episode may plan
EPISODE_COMPUTE_S = 10.0      # total controller wall time per episode
STARTUP_TIMEOUT_S = 20.0      # interpreter + numpy import + code load
MEMORY_BYTES = 2 * 1024**3    # address-space limit of the sandbox process
CPU_SECONDS_PER_MAP = 12      # RLIMIT_CPU = this * n_maps + 10
