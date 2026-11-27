"""Parent-side handle to one sandbox process.

Isolation used (process level, no containers on the cluster):
  * separate interpreter started with -I in an empty temp dir, minimal env
  * rlimits: address space, CPU seconds, no file writes, few fds, no new processes
  * restricted builtins and an import whitelist inside the child
  * per-call wall-clock timeouts enforced here with select(); on expiry the child is killed
Known limit: this is not a security boundary against a determined attacker
(no seccomp / namespaces). It is enough to make reward hacking unprofitable,
because the child never holds the simulator or the score.
"""
from __future__ import annotations

import json
import os
import resource
import select
import subprocess
import sys
import tempfile
import time

from . import policy

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")


class SandboxError(Exception):
    """The child failed to answer correctly (crash, protocol violation)."""


class SandboxTimeout(SandboxError):
    pass


class SandboxStartError(Exception):
    """The sandbox could not be started at all: an environment failure, not the submission's fault."""


def _limits(cpu_seconds: int):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (policy.MEMORY_BYTES, policy.MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))  # no fork / threads beyond the main one
        os.setsid()
    return apply


class Sandbox:
    def __init__(self, n_maps: int = 1):
        self._tmp = tempfile.TemporaryDirectory(prefix="ctrl_")
        env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "LANG") if k in os.environ}
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONHASHSEED="0")
        cpu = policy.CPU_SECONDS_PER_MAP * n_maps + 10
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-I", WORKER],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                cwd=self._tmp.name, env=env, preexec_fn=_limits(cpu), close_fds=True,
            )
        except OSError as e:
            self._tmp.cleanup()
            raise SandboxStartError(f"could not start sandbox: {e}") from e
        self._buf = b""
        self.compute_time = 0.0  # wall time spent inside control() calls
        try:
            hello = self._recv(policy.STARTUP_TIMEOUT_S)
        except SandboxError as e:
            self.close()
            raise SandboxStartError(f"sandbox did not start: {e}") from e
        if not hello.get("ready"):
            self.close()
            raise SandboxStartError("sandbox sent no ready signal")

    # -- low level ---------------------------------------------------------
    def _send(self, obj) -> None:
        try:
            self.proc.stdin.write((json.dumps(obj) + "\n").encode())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise SandboxError(f"sandbox process died ({self._exit_reason()})") from e

    def _recv(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        fd = self.proc.stdout.fileno()
        while b"\n" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0:
                self.kill()
                raise SandboxTimeout(f"no reply within {timeout:.2f}s")
            r, _, _ = select.select([fd], [], [], left)
            if not r:
                continue
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                raise SandboxError(f"sandbox process died ({self._exit_reason()})")
            self._buf += chunk
            if len(self._buf) > 1 << 20:
                self.kill()
                raise SandboxError("oversized reply")
        line, self._buf = self._buf.split(b"\n", 1)
        try:
            msg = json.loads(line)
        except ValueError as e:
            raise SandboxError("malformed reply") from e
        if not isinstance(msg, dict):
            raise SandboxError("malformed reply")
        return msg

    def _exit_reason(self) -> str:
        code = self.proc.poll()
        if code is None:
            return "still running"
        if code < 0:
            import signal
            return f"killed by {signal.Signals(-code).name}"
        return f"exit code {code}"

    # -- protocol ----------------------------------------------------------
    def load(self, code: str) -> None:
        """Raises SandboxStartError if the interpreter never comes up, SandboxError if the code fails to load."""
        self._send({"cmd": "load", "code": code, "builtins": list(policy.SAFE_BUILTINS),
                    "imports": sorted(policy.ALLOWED_IMPORTS), "banned": sorted(policy.BANNED_ATTRS)})
        try:
            msg = self._recv(policy.STARTUP_TIMEOUT_S)
        except SandboxTimeout as e:
            raise SandboxError(f"loading the controller timed out: {e}") from e
        if "error" in msg:
            raise SandboxError(f"load failed: {msg['error']}")

    def reset(self) -> None:
        self._send({"cmd": "reset"})
        msg = self._recv(policy.STARTUP_TIMEOUT_S)
        if "error" in msg:
            raise SandboxError(f"reset failed: {msg['error']}")

    def act(self, obs: dict, timeout: float):
        t0 = time.monotonic()
        self._send({"cmd": "act", "obs": obs})
        try:
            msg = self._recv(timeout)
        finally:
            self.compute_time += time.monotonic() - t0
        if "error" in msg:
            raise SandboxError(f"control() raised {msg['error']}")
        if "action" not in msg:
            raise SandboxError("reply without action")
        return msg["action"]

    # -- cleanup -----------------------------------------------------------
    def kill(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, 9)
            except (ProcessLookupError, PermissionError):
                self.proc.kill()
        self.proc.wait()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._send({"cmd": "exit"})
                self.proc.wait(timeout=1.0)
            except (SandboxError, subprocess.TimeoutExpired):
                pass
        self.kill()
        for f in (self.proc.stdin, self.proc.stdout):
            try:
                f.close()
            except OSError:
                pass
        self._tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
