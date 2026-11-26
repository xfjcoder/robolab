"""Detached runs with a status file each. A run lives in <root>/.lab/<name>/:

    spec.json     what to run (command, cwd, env, log path, watch rules, git commit)
    status.json   state (starting/running/scoring/done/failed/stopped/lost), pids, times, exit code, reason
    scores.jsonl  one line per scored checkpoint (written by the watcher)
    stop          created by `lab stop`; the supervisor sees it and stops the run

A supervisor process (robolab.supervise) owns each run: it starts the command in its own process group, waits
on it by PID, runs the watcher, and writes the exit code. Nothing ever searches processes by name.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LAB = ".lab"
LIVE = ("starting", "running", "stopping", "scoring")


def index_path():
    return Path(os.environ.get("ROBOLAB_INDEX", Path.home() / ".local/state/robolab/index"))


def find_root(start=None):
    """The nearest directory, from `start` (default cwd) upward, that holds a .lab; else `start` itself."""
    here = Path(start or os.getcwd()).resolve()
    for d in (here, *here.parents):
        if (d / LAB).is_dir():
            return d
    return here


def lab_dir(root=None):
    return (Path(root).resolve() if root else find_root()) / LAB


def run_dir(name, root=None):
    return lab_dir(root) / name


def write_json(path, d):
    """Atomic write: readers never see half a file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                                              # a zombie counts as dead
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def status(name, root=None):
    """The run's status, with state 'lost' if it claims to be live but its supervisor is gone."""
    d = run_dir(name, root)
    st = read_json(d / "status.json")
    if st is None:
        return None
    if st.get("state") == "starting" and not st.get("supervisor") and time.time() - st.get("created", 0) < 30:
        return st                                     # the supervisor has not written its PID yet
    if st.get("state") in LIVE and not alive(st.get("supervisor")):
        st = dict(st, state="lost", reason="supervisor died without writing an exit status")
    return st


def git_info(cwd):
    def git(*a):
        r = subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    commit = git("rev-parse", "--short", "HEAD")
    return dict(commit=commit, dirty=bool(git("status", "--porcelain"))) if commit else None


def launch(name, cmd, root=None, log=None, env=None, watch=None, nice=0, replace=False):
    """Start `cmd` (an argv list) detached under a supervisor. Returns the status once the command has a PID."""
    root = Path(root or os.getcwd()).resolve()
    d = run_dir(name, root)
    old = status(name, root)
    if old and old["state"] in LIVE:
        raise RuntimeError(f"run {name} is still {old['state']} (pid {old.get('pid')})")
    if old and not replace:
        raise RuntimeError(f"run {name} exists ({old['state']}); pass replace=True / --replace to overwrite")
    d.mkdir(parents=True, exist_ok=True)
    for f in ("status.json", "scores.jsonl", "stop", "supervisor.log"):
        (d / f).unlink(missing_ok=True)
    log = Path(log) if log else d / "out.log"
    if not log.is_absolute():
        log = root / log
    log.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(name=name, cmd=list(cmd), cwd=str(root), log=str(log), env=env or {}, watch=watch, nice=nice,
                git=git_info(root), created=time.time())
    write_json(d / "spec.json", spec)
    write_json(d / "status.json", dict(state="starting", created=spec["created"]))
    idx = index_path()
    idx.parent.mkdir(parents=True, exist_ok=True)
    with open(idx, "a") as f:                         # every run on this machine, for `lab status --global`
        f.write(str(d) + "\n")
    with open(d / "supervisor.log", "ab") as err:
        sup = subprocess.Popen([sys.executable, "-m", "robolab.supervise", str(d)], cwd=root, start_new_session=True,
                               stdin=subprocess.DEVNULL, stdout=err, stderr=err)
    st = {}
    for _ in range(100):                              # up to 10 s for the command to get a PID
        st = read_json(d / "status.json")
        if st.get("pid") or st.get("state") not in LIVE:
            break
        time.sleep(0.1)
    return st


def request_stop(name, root=None, reason="user"):
    d = run_dir(name, root)
    if not d.exists():
        raise FileNotFoundError(f"no run {name}")
    (d / "stop").write_text(reason)


def global_runs():
    """[(project root, name)] of every run ever launched on this machine that still exists, newest last."""
    idx = index_path()
    if not idx.exists():
        return []
    seen, out = set(), []
    for line in reversed(idx.read_text().splitlines()):
        d = Path(line)
        if line and line not in seen and (d / "spec.json").exists():
            seen.add(line)
            out.append((d.parent.parent, d.name))
    return out[::-1]


def list_runs(root=None):
    base = lab_dir(root)
    if not base.exists():
        return []
    return sorted(p.name for p in base.iterdir() if (p / "spec.json").exists())


def wait(names, root=None, any_=False, poll=5.0, timeout=None):
    """Block until all (or any) of the runs are no longer live. Returns {name: status}."""
    t0 = time.time()
    while True:
        S = {n: status(n, root) for n in names}
        missing = [n for n, s in S.items() if s is None]
        if missing:
            raise FileNotFoundError(f"no run(s): {', '.join(missing)}")
        done = [s["state"] not in LIVE for s in S.values()]
        if (any_ and any(done)) or all(done):
            return S
        if timeout and time.time() - t0 > timeout:
            return S
        time.sleep(poll)
