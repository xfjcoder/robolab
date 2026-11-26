"""The supervisor of one run (started by runs.launch, never by hand): python -m robolab.supervise <run dir>."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .runs import read_json, write_json
from .watch import Watcher

POLL = float(os.environ.get("ROBOLAB_POLL", 2.0))


def kill_group(p, grace=20.0):
    """SIGTERM the command's whole process group (it may have worker processes), SIGKILL after `grace` s."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    t0 = time.time()
    while p.poll() is None and time.time() - t0 < grace:
        time.sleep(0.2)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()


def main(d):
    d = Path(d)
    spec = read_json(d / "spec.json")
    st = read_json(d / "status.json", {})
    env = dict(os.environ, **spec.get("env", {}))
    venv = os.path.dirname(sys.executable)            # `python3` in commands means this interpreter's venv
    env["PATH"] = venv + os.pathsep + env.get("PATH", "")
    nice = spec.get("nice", 0)
    with open(spec["log"], "ab") as log:
        p = subprocess.Popen(spec["cmd"], cwd=spec["cwd"], env=env, stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, start_new_session=True,
                             preexec_fn=(lambda: os.nice(nice)) if nice else None)
    start = time.time()
    st.update(state="running", pid=p.pid, supervisor=os.getpid(), start=start)
    write_json(d / "status.json", st)
    reason = None

    def on_term(*_):                                  # `kill <supervisor>` stops the run cleanly too
        (d / "stop").write_text("supervisor terminated")
    signal.signal(signal.SIGTERM, on_term)

    W = Watcher(spec["watch"], d, spec["cwd"], spec["log"], env) if spec.get("watch") else None
    while p.poll() is None:
        time.sleep(POLL)
        if (d / "stop").exists():
            reason = "stopped: " + ((d / "stop").read_text().strip() or "user")
        elif W:
            r = W.tick(start)
            if r:
                reason = r
        if reason:
            st.update(state="stopping", reason=reason)
            write_json(d / "status.json", st)
            kill_group(p)
            break
        if W and W.best():
            st["best"] = W.best()
            write_json(d / "status.json", st)
    rc = p.wait()
    if W and spec["watch"].get("score") and not reason:
        st.update(state="scoring")                    # checkpoints written at the very end
        write_json(d / "status.json", st)
        W.tick(start, force=True)
        st["best"] = W.best()
    state = "stopped" if reason else ("done" if rc == 0 else "failed")
    st.update(state=state, exit_code=rc, end=time.time(), hours=round((time.time() - start) / 3600, 3))
    if reason:
        st["reason"] = reason
    write_json(d / "status.json", st)


if __name__ == "__main__":
    main(sys.argv[1])
