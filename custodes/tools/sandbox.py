"""Run one command in a bubblewrap sandbox (v0.1.8 mechanism 2, step 6.1; decision 3: bubblewrap 0.9.0).

What the command gets:
* new user, network, IPC and PID namespaces (`--unshare-user --unshare-net --unshare-ipc --unshare-pid`),
  `--die-with-parent`, `--new-session`; the network namespace has only an isolated loopback, so every outside
  address is unreachable at the kernel;
* the whole file system read-only (`--ro-bind / /`), with fresh /dev, /proc, /tmp and /run (the last hides
  the user's sockets: ssh agent, D-Bus, the WSL interop socket); the secrets of the home folder hidden
  (HIDDEN_HOME, and $CUSTODES_SIGNING_KEY's file); the checkout bound read-only again on top;
* writable: only the declared folders inside the checkout (`--allow`, e.g. lean/.lake) and one scratch folder
  outside it ($TMPDIR inside the sandbox);
* a memory cap: the sandbox runs inside `systemd-run --user --scope -p MemoryMax=...`.

Two checks after the command, each its own layer:
* tree hash (python/custodes_cert/treehash.py): `entries(root, exclude=allowed)` before and after; any
  difference fails with "sandbox escape: tree changed outside allowed paths: <paths>". This catches a write
  that got past the read-only binds (for example through a hard link into an allowed folder that some earlier,
  unsandboxed step left behind).
* network: the IP, TCP, UDP and ICMP output counters of the sandbox's own network namespace, read by the
  sandbox's init shell after the command. Any outgoing attempt (also one the command caught and ignored) fails
  with "sandbox: network unavailable". The counters reach the wrapper over a pipe the command does not inherit;
  a producer could still forge them, but the network itself is unavailable at the kernel, so a forged count
  only hides a failed attempt, never a successful one.

Exit codes: the command's own code when both checks pass; 3 when a check fails (the message says which);
2 when the sandbox could not be set up (bwrap or systemd-run missing, bad arguments).

Profiles (`--profile`): `build` allows lean/.lake (the proof build); `producer` also allows lean/Custodes (the
proof sources a producer writes). Gates, registry, challenges, steps.toml and the keys stay read-only for both.

Usage: python3 tools/sandbox.py [--root DIR] [--cwd REL] [--profile build|producer] [--allow REL]...
                                [--mem 16G] [--scratch DIR] [--timeout S] -- COMMAND [ARG...]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

CUSTODES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import treehash  # noqa: E402

ESCAPE = "sandbox escape: tree changed outside allowed paths"
NETWORK = "sandbox: network unavailable"
PROFILES: dict[str, tuple[str, ...]] = {
    "build": ("lean/.lake",),
    "producer": ("lean/.lake", "lean/Custodes"),
}
# Secrets under $HOME the sandboxed command must not read: signing keys, git and GitHub tokens, agent state.
HIDDEN_HOME = (".ssh", ".gnupg", ".config/custodes", ".config/gh", ".git-credentials", ".netrc", ".claude",
               ".claude.json", ".docker", ".aws", ".pypirc")
DROP_ENV = ("CUSTODES_SIGNING_KEY", "SSH_AUTH_SOCK", "GPG_AGENT_INFO", "WSL_INTEROP", "DBUS_SESSION_BUS_ADDRESS",
            "GH_TOKEN", "GITHUB_TOKEN")
# Output counters of the namespace's /proc/net/snmp and /proc/net/snmp6: any non-zero one is an attempt to
# send something (a connect with no route counts in OutNoRoutes before any packet exists).
NET_COUNTERS = ("Ip.OutRequests", "Ip.OutNoRoutes", "Tcp.ActiveOpens", "Udp.OutDatagrams", "UdpLite.OutDatagrams",
                "Icmp.OutMsgs", "Ip6OutRequests", "Ip6OutNoRoutes", "Udp6OutDatagrams", "UdpLite6OutDatagrams",
                "Icmp6OutMsgs")
# The init shell inside the sandbox: runs the command with fd 3 closed, then writes the namespace's counters
# to fd 3 (a pipe to the wrapper) and exits with the command's code.
# $2 is the pipe's descriptor number (an integer chosen by this module), moved to 3 first. bash, not sh: dash
# accepts only single-digit descriptors in redirections.
INIT = ('cd "$1"; fd=$2; shift 2; eval "exec 3>&$fd $fd>&-"; "$@" 3>&-; rc=$?; '
        'cat /proc/net/snmp /proc/net/snmp6 >&3 2>/dev/null; exit $rc')


class SandboxError(RuntimeError):
    """The sandbox could not be set up (exit code 2)."""


@dataclass
class SandboxResult:
    returncode: int                     # the command's exit code (negative: killed by that signal)
    escaped: list[str] = field(default_factory=list[str])     # paths changed outside the allowed folders
    net: dict[str, int] = field(default_factory=dict[str, int])  # non-zero output counters
    net_read: bool = True               # False: the counters never arrived (the init shell was killed)

    @property
    def violations(self) -> list[str]:
        out: list[str] = []
        if self.escaped:
            out.append(f"{ESCAPE}: {', '.join(self.escaped)}")
        if self.net:
            out.append(f"{NETWORK} (attempted: {', '.join(f'{k}={v}' for k, v in sorted(self.net.items()))})")
        elif not self.net_read:
            out.append(f"{NETWORK} (the sandbox's network counters were not reported; cannot rule out an attempt)")
        return out

    @property
    def exit_code(self) -> int:
        if self.violations:
            return 3
        return self.returncode if self.returncode >= 0 else 128 - self.returncode


def parse_counters(text: str) -> dict[str, int]:
    """{counter: value} from the concatenated /proc/net/snmp (header line, value line per protocol) and
    /proc/net/snmp6 (one `name value` per line)."""
    out: dict[str, int] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if parts and parts[0].endswith(":") and i + 1 < len(lines) and lines[i + 1].split()[:1] == [parts[0]]:
            proto = parts[0][:-1]
            for name, val in zip(parts[1:], lines[i + 1].split()[1:]):
                if val.lstrip("-").isdigit():
                    out[f"{proto}.{name}"] = int(val)
            i += 2
            continue
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            out[parts[0]] = int(parts[1])
        i += 1
    return out


def check_allowed(root: Path, allow: tuple[str, ...]) -> list[Path]:
    """Absolute allowed folders, each strictly inside `root`; created if missing (they are build outputs)."""
    out: list[Path] = []
    for a in allow:
        rel = PurePosixPath(a.rstrip("/"))
        if not rel.parts or ".." in rel.parts or rel.is_absolute():
            raise SandboxError(f"allowed path must be a folder inside the checkout, got {a!r}")
        p = root / rel
        if p.is_symlink():
            raise SandboxError(f"allowed path {a} is a symbolic link; it could point outside the checkout")
        p.mkdir(parents=True, exist_ok=True)
        if not p.resolve().is_relative_to(root):
            raise SandboxError(f"allowed path {a} resolves outside the checkout")
        out.append(p)
    return out


def bwrap_argv(root: Path, writable: list[Path], scratch: Path, cwd: Path) -> list[str]:
    home = Path.home()
    argv = ["bwrap", "--unshare-user", "--unshare-net", "--unshare-ipc", "--unshare-pid", "--die-with-parent",
            "--new-session", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    if Path("/run").is_dir() and not Path("/run").is_symlink():
        argv += ["--tmpfs", "/run"]
    hidden = [home / h for h in HIDDEN_HOME]
    key = os.environ.get("CUSTODES_SIGNING_KEY")
    if key:
        hidden.append(Path(key).expanduser())
    for h in hidden:
        if h.is_symlink() or not h.exists():
            continue
        argv += ["--tmpfs", str(h)] if h.is_dir() else ["--ro-bind", "/dev/null", str(h)]
    argv += ["--ro-bind", str(root), str(root)]
    for w in writable:
        argv += ["--bind", str(w), str(w)]
    argv += ["--bind", str(scratch), str(scratch), "--setenv", "TMPDIR", str(scratch),
             "--setenv", "CUSTODES_SANDBOX", "1", "--chdir", str(cwd)]
    return argv


def run_sandboxed(root: Path, cmd: list[str], allow: tuple[str, ...] = (), *, cwd: str = ".", mem: str = "16G",
                  scratch: Path | None = None, timeout: float | None = None) -> SandboxResult:
    """Run `cmd` sandboxed with `root` read-only except `allow` (folders relative to root) and a scratch folder;
    then compare the tree outside `allow` and read the network counters. Output goes to this process's
    stdout and stderr."""
    if not cmd:
        raise SandboxError("no command given")
    for exe in ("bwrap", "systemd-run", "bash"):
        if shutil.which(exe) is None:
            raise SandboxError(f"{exe} is not installed; the sandbox cannot run")
    root = root.resolve()
    writable = check_allowed(root, allow)
    wd = (root / cwd).resolve()
    if not wd.is_relative_to(root):
        raise SandboxError(f"--cwd {cwd} is outside the checkout")
    before = treehash.entries(root, exclude=allow)
    own_scratch = scratch is None
    sdir = Path(tempfile.mkdtemp(prefix="custodes-sandbox-")) if scratch is None else scratch.resolve()
    if sdir.is_relative_to(root):
        raise SandboxError(f"scratch folder {sdir} is inside the checkout")
    sdir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
    rfd, wfd = os.pipe()
    argv = (["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={mem}", "--"]
            + bwrap_argv(root, writable, sdir, wd) + ["--", "bash", "-c", INIT, "sandbox-init", str(wd), str(wfd), *cmd])
    try:
        proc = subprocess.Popen(argv, env=env, pass_fds=(wfd,), stdin=subprocess.DEVNULL)
        os.close(wfd)
        wfd = -1
        with os.fdopen(rfd, "r", encoding="utf-8", errors="replace") as fh:
            rfd = -1
            counters_text = fh.read()      # EOF when every holder of the write end (the init shell) is gone
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
    finally:
        for fd in (rfd, wfd):
            if fd >= 0:
                os.close(fd)
        if own_scratch:
            shutil.rmtree(sdir, ignore_errors=True)
    after = treehash.entries(root, exclude=allow)
    counters = parse_counters(counters_text)
    res = SandboxResult(rc, escaped=treehash.diff(before, after),
                        net={k: counters[k] for k in NET_COUNTERS if counters.get(k, 0) > 0},
                        net_read=bool(counters))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("--root", default=str(CUSTODES), help="the checkout (a git work tree); default: this one")
    ap.add_argument("--cwd", default=".", help="working folder, relative to the root")
    ap.add_argument("--profile", choices=sorted(PROFILES), help="named set of allowed folders")
    ap.add_argument("--allow", action="append", default=[], help="writable folder relative to the root")
    ap.add_argument("--mem", default="16G", help="MemoryMax of the systemd scope")
    ap.add_argument("--scratch", help="scratch folder outside the checkout (default: a fresh temporary one)")
    ap.add_argument("--timeout", type=float, help="seconds before the sandbox is killed")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- COMMAND [ARG...]")
    a = ap.parse_args(argv)
    cmd: list[str] = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    allow = tuple(dict.fromkeys((*PROFILES.get(a.profile or "", ()), *a.allow)))
    try:
        res = run_sandboxed(Path(a.root), cmd, allow, cwd=a.cwd, mem=a.mem,
                            scratch=Path(a.scratch) if a.scratch else None, timeout=a.timeout)
    except (SandboxError, treehash.TreeHashError, OSError) as e:
        print(f"sandbox: cannot run: {e}", file=sys.stderr)
        return 2
    for v in res.violations:
        print(v, file=sys.stderr)
    return res.exit_code


if __name__ == "__main__":
    sys.exit(main())
