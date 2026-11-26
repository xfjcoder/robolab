"""lab: run, watch, sweep and inspect experiments. Run from the project root (runs are kept in ./.lab).

    lab run fig8_32 --log logs/fig8_32.out --env MUJOCO_GL=egl \\
        --ckpt 'runs/fig8_32/checkpoints/*.zip' --score 'python3 score.py {ckpt}' --no-progress 4 --stall-min 30 \\
        -- python3 train.py --run-name fig8_32
    lab status                      all runs: state, age, best score, last log line
    lab wait fig8_32                block until it ends (in the background, this is the notification)
    lab tail fig8_32 -n 30          log without EGL teardown noise
    lab scores fig8_32              every scored checkpoint
    lab stop fig8_32
    lab sweep pilot --grid lr=1e-3,3e-4 --grid ent=0,0.01 --par 4 -- python3 train.py --lr {lr} --ent {ent} --run-name {name}
    lab rate 93 120 [80 120]        CI of a success rate, or of the difference of two
    lab n 0.75 0.85                 episodes per policy to tell two success rates apart
    lab agents install              copy the helper agents (scout, verifier, reviewer) into ./.claude/agents
"""
import argparse
import json
import os
import sys
import time

from . import logs, runs, stats, sweep as sweep_mod


def add_watch_args(ap):
    g = ap.add_argument_group("watch (score checkpoints, stop on rules)")
    g.add_argument("--ckpt", help="checkpoint glob, relative to the project root")
    g.add_argument("--score", help="shell command with {ckpt} {step}; prints 'SCORE: x' or JSON with 'score'")
    g.add_argument("--lower", action="store_true", help="lower scores are better")
    g.add_argument("--every", type=float, default=60, help="seconds between checkpoint looks")
    g.add_argument("--score-timeout", type=float, default=3600)
    g.add_argument("--no-progress", type=int, help="stop after N scored checkpoints without a new best")
    g.add_argument("--min-delta", type=float, default=0.0)
    g.add_argument("--collapse", type=float, help="stop if the last --collapse-n scores are worse than best by this fraction")
    g.add_argument("--collapse-n", type=int, default=2)
    g.add_argument("--require", action="append", default=[], metavar="STEP:SCORE",
                   help="by checkpoint STEP the best must be >= SCORE (repeatable)")
    g.add_argument("--stall-min", type=float, help="stop if the log is unchanged this many minutes")
    g.add_argument("--max-hours", type=float)


def watch_cfg(a):
    cfg = dict(ckpt=a.ckpt, score=a.score, higher=not a.lower, every=a.every, timeout=a.score_timeout,
               no_progress=a.no_progress, min_delta=a.min_delta, collapse=a.collapse, collapse_n=a.collapse_n,
               require=[[float(x) for x in r.split(":")] for r in a.require], stall_min=a.stall_min,
               max_hours=a.max_hours)
    if cfg["score"] and not cfg["ckpt"]:
        sys.exit("--score needs --ckpt")
    used = any(cfg[k] for k in ("score", "stall_min", "max_hours"))
    return {k: v for k, v in cfg.items() if v not in (None, [])} if used else None


def env_of(pairs):
    out = {}
    for p in pairs:
        k, _, v = p.partition("=")
        out[k] = v
    return out


def age(st):
    t0 = st.get("start") or st.get("created")
    if not t0:
        return ""
    s = (st.get("end") or time.time()) - t0
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def line(name, st, spec):
    b = st.get("best")
    best = f"best {b['score']:g} @ {b['step']}" if b else ""
    why = st.get("reason", "")
    last = logs.tail(spec["log"], 1) if spec else []
    s = f"{name:42s} {st['state']:8s} {age(st):>8s}  {best:24s} {why}"
    if st["state"] in runs.LIVE and last:
        s += f"\n{'':42s} | {last[0][:110]}"
    return s


def cmd_status(a):
    if a.glob:
        found = [(root, n) for root, n in runs.global_runs()]
    else:
        root = runs.find_root()
        found = [(root, n) for n in runs.list_runs(root)]
    if a.names:
        found = [(r, n) for r, n in found if any(n == x or n.startswith(x) for x in a.names)]
    rows = []
    for root, n in found:
        st = runs.status(n, root)
        spec = runs.read_json(runs.run_dir(n, root) / "spec.json")
        if st and (a.all or a.names or st["state"] in runs.LIVE or time.time() - (st.get("end") or 0) < 86400):
            rows.append((f"{root.name}/{n}" if a.glob else n, st, spec))
    if a.json:
        print(json.dumps({n: dict(st, log=spec["log"], cmd=spec["cmd"]) for n, st, spec in rows}, indent=1))
        return
    if not rows:
        print("no runs" + ("" if a.all else " in the last day (--all for older)"))
    for n, st, spec in rows:
        print(line(n, st, spec))


def cmd_run(a):
    if not a.cmd:
        sys.exit("give the command after --")
    root = os.getcwd()                                # a run's commands run where it was launched
    st = runs.launch(a.name, a.cmd, root=root, log=a.log, env=env_of(a.env), watch=watch_cfg(a), nice=a.nice,
                     replace=a.replace)
    print(f"{a.name}: {st.get('state')} pid {st.get('pid')}  log "
          f"{runs.read_json(runs.run_dir(a.name, root) / 'spec.json')['log']}")


def cmd_wait(a):
    S = runs.wait(a.names, any_=a.any, poll=a.poll, timeout=a.timeout)
    bad = False
    for n, st in S.items():
        spec = runs.read_json(runs.run_dir(n) / "spec.json")
        print(line(n, st, spec))
        if a.tail:
            for l in logs.tail(spec["log"], a.tail):
                print("   ", l)
        bad |= st["state"] != "done"
    sys.exit(1 if bad else 0)


def cmd_stop(a):
    for n in a.names:
        runs.request_stop(n, reason=a.reason)
        print(f"{n}: stop requested")


def cmd_tail(a):
    spec = runs.read_json(runs.run_dir(a.name) / "spec.json")
    if spec is None:
        sys.exit(f"no run {a.name}")
    print("\n".join(logs.tail(spec["log"], a.n, a.raw)))


def cmd_scores(a):
    f = runs.run_dir(a.name) / "scores.jsonl"
    if not f.exists():
        sys.exit("no scores yet")
    for l in f.read_text().splitlines():
        r = json.loads(l)
        extra = {k: v for k, v in r.items() if k not in ("ckpt", "step", "score", "seconds", "time")}
        print(f"step {r['step']!s:>12}  score {r['score']!s:>10}  ({r['seconds']} s)  {json.dumps(extra) if extra else ''}")


def cmd_sweep(a):
    grid = {}
    for g in a.grid:
        k, _, vals = g.partition("=")
        grid[k] = vals.split(",")
    root = os.getcwd()
    spec = dict(name=a.name, grid=grid, cmd=a.cmd, par=a.par, watch=watch_cfg(a), env=env_of(a.env), root=root,
                log_dir=a.log_dir)
    d = runs.run_dir(a.name, root)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "sweep.json"
    runs.write_json(path, spec)
    for n, cmd, _ in sweep_mod.children(spec):
        print(f"  {n}: {' '.join(cmd)}")
    if a.dry:
        return
    st = runs.launch(a.name, [sys.executable, "-m", "robolab.sweep", str(path)], root=root, log=a.log,
                     replace=a.replace)
    runs.write_json(path, spec)                       # launch() clears the run dir's status files, not this
    print(f"sweep {a.name}: {len(sweep_mod.children(spec))} runs, {a.par} at a time ({st.get('state')})")


def cmd_rate(a):
    v = a.values
    if len(v) == 2:
        lo, hi = stats.wilson(*v)
        print(f"{v[0]}/{v[1]} = {v[0] / v[1]:.1%}, 95% CI {lo:.1%} - {hi:.1%}")
    elif len(v) == 4:
        d, lo, hi = stats.two_prop(*v)
        print(f"{v[0]}/{v[1]} vs {v[2]}/{v[3]}: difference {d:+.1%}, 95% CI {lo:+.1%} to {hi:+.1%}"
              + ("  (could be zero)" if lo <= 0 <= hi else ""))
    else:
        sys.exit("lab rate K N [K2 N2]")


def cmd_n(a):
    print(f"{stats.n_for_rates(a.p1, a.p2, a.power)} episodes per policy to tell {a.p1:.0%} from {a.p2:.0%} "
          f"(5% test, power {a.power:.0%})")


AGENTS_DIR = os.path.join(os.path.dirname(__file__), "agents")


def agent_files():
    return sorted(f for f in os.listdir(AGENTS_DIR) if f.endswith(".md"))


def cmd_agents(a):
    if a.action == "list":
        for f in agent_files():
            desc = next((l.split(":", 1)[1].strip() for l in open(os.path.join(AGENTS_DIR, f))
                         if l.startswith("description:")), "")
            print(f"{f[:-3]:10s} {desc[:110]}")
        return
    dest = os.path.join(a.project, ".claude", "agents")
    os.makedirs(dest, exist_ok=True)
    for f in agent_files():
        src, dst = os.path.join(AGENTS_DIR, f), os.path.join(dest, f)
        if os.path.exists(dst) and not a.force and open(dst).read() != open(src).read():
            print(f"kept   {dst} (differs; --force to overwrite)")
            continue
        with open(src) as i, open(dst, "w") as o:
            o.write(i.read())
        print(f"wrote  {dst}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd_name", required=True)

    p = sub.add_parser("run", help="start a detached, supervised run")
    p.add_argument("name")
    p.add_argument("--log", help="log path (default .lab/<name>/out.log)")
    p.add_argument("--env", action="append", default=[], metavar="K=V")
    p.add_argument("--nice", type=int, default=0)
    p.add_argument("--replace", action="store_true", help="overwrite a finished run of the same name")
    add_watch_args(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("sweep", help="grid of short runs, --par at a time")
    p.add_argument("name")
    p.add_argument("--grid", action="append", default=[], metavar="KEY=V1,V2", required=True)
    p.add_argument("--par", type=int, default=4)
    p.add_argument("--log", help="the sweep's own log")
    p.add_argument("--log-dir", help="children's logs go to <dir>/<child>.out")
    p.add_argument("--env", action="append", default=[], metavar="K=V")
    p.add_argument("--replace", action="store_true")
    p.add_argument("--dry", action="store_true", help="print the runs, start nothing")
    add_watch_args(p)
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("status", help="runs live or ended in the last day")
    p.add_argument("names", nargs="*", help="names or prefixes")
    p.add_argument("--all", action="store_true")
    p.add_argument("--global", dest="glob", action="store_true", help="runs of every project on this machine")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("wait", help="block until runs end; exit 0 only if all are done")
    p.add_argument("names", nargs="+")
    p.add_argument("--any", action="store_true")
    p.add_argument("--poll", type=float, default=10)
    p.add_argument("--timeout", type=float)
    p.add_argument("--tail", type=int, default=5, help="log lines to print at the end")
    p.set_defaults(fn=cmd_wait)

    p = sub.add_parser("stop")
    p.add_argument("names", nargs="+")
    p.add_argument("--reason", default="user")
    p.set_defaults(fn=cmd_stop)

    p = sub.add_parser("tail")
    p.add_argument("name")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--raw", action="store_true")
    p.set_defaults(fn=cmd_tail)

    p = sub.add_parser("scores")
    p.add_argument("name")
    p.set_defaults(fn=cmd_scores)

    p = sub.add_parser("rate", help="CI of a success rate or of a difference of two")
    p.add_argument("values", nargs="+", type=int)
    p.set_defaults(fn=cmd_rate)

    p = sub.add_parser("n", help="episodes needed to tell two success rates apart")
    p.add_argument("p1", type=float)
    p.add_argument("p2", type=float)
    p.add_argument("--power", type=float, default=0.8, choices=[0.8, 0.9, 0.95])
    p.set_defaults(fn=cmd_n)

    p = sub.add_parser("agents", help="helper agent definitions: list, or install into a project's .claude/agents")
    p.add_argument("action", choices=["list", "install"])
    p.add_argument("--project", default=".", help="project root (default: here)")
    p.add_argument("--force", action="store_true", help="overwrite locally edited copies")
    p.set_defaults(fn=cmd_agents)

    argv = sys.argv[1:] if argv is None else list(argv)
    cmd = []
    if "--" in argv:                                  # everything after -- is the command, untouched
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    a.cmd = cmd
    try:
        a.fn(a)
    except (FileNotFoundError, RuntimeError) as e:
        sys.exit(f"lab: {e}")


if __name__ == "__main__":
    main()
