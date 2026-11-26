"""Pilot sweeps: short runs over a grid, at most `par` at a time, each a normal watched run, ranked at the end.

The sweep itself is a run (`lab status` shows it); its children are named <sweep>.<key>=<value>.<key>=<value>.
The command template is formatted with each grid key and {name} (the child's run name).

    python -m robolab.sweep <spec.json>     (started by `lab sweep`, not by hand)
"""
import itertools
import json
import os
import re
import signal
import sys
import time

from .runs import LIVE, launch, request_stop, status


def expand(grid):
    """{"lr": ["1e-3", "3e-4"], "ent": ["0"]} -> [{"lr": "1e-3", "ent": "0"}, ...] in grid order."""
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def child_name(sweep, params):
    tag = ".".join(f"{k}={v}" for k, v in params.items())
    return re.sub(r"[^\w.=+-]", "_", f"{sweep}.{tag}")


def children(spec):
    out = []
    for p in expand(spec["grid"]):
        name = child_name(spec["name"], p)
        out.append((name, [a.format(name=name, **p) for a in spec["cmd"]], p))
    return out


def child_watch(spec, name, params):
    """The watch config with {name} and the grid keys filled in ({ckpt} and {step} are left for scoring)."""
    w = dict(spec.get("watch") or {})
    for k in ("ckpt", "score"):
        if k in w:
            for key, val in dict(params, name=name).items():
                w[k] = w[k].replace("{" + key + "}", val)
    return w or None


def rank(spec, root=None):
    """[(name, params, status)] best first (runs without a score last)."""
    higher = (spec.get("watch") or {}).get("higher", True)
    rows = [(n, p, status(n, root) or {}) for n, _, p in children(spec)]

    def key(row):
        b = row[2].get("best")
        return (0, -b["score"] if higher else b["score"]) if b else (1, 0)
    return sorted(rows, key=key)


def main(path):
    spec = json.load(open(path))
    root = spec["root"]
    todo = children(spec)
    launched, stopping = [], False

    def on_term(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, on_term)

    while True:
        live = [n for n in launched if (status(n, root) or {}).get("state") in LIVE]
        if stopping:
            for n in live:
                request_stop(n, root, "sweep stopped")
            if not live:
                break
        elif todo and len(live) < spec["par"]:
            name, cmd, p = todo.pop(0)
            log = f"{spec['log_dir']}/{name}.out" if spec.get("log_dir") else None
            launch(name, cmd, root=root, log=log, env=spec.get("env"), watch=child_watch(spec, name, p),
                   replace=True)
            launched.append(name)
            print(f"{time.strftime('%H:%M:%S')} launched {name}", flush=True)
            continue
        elif not todo and not live:
            break
        time.sleep(float(os.environ.get("ROBOLAB_POLL", 5.0)))
    print("ranking:", flush=True)
    for n, p, st in rank(spec, root):
        b = st.get("best")
        print(f"  {n:50s} {st.get('state', '?'):8s} best {b['score']:g} @ {b['step']}" if b else
              f"  {n:50s} {st.get('state', '?'):8s} no score  {st.get('reason', '')}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
