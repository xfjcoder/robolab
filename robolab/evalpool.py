"""Evaluate a policy over many seeds in parallel, keep per-episode results, compare policies on the same seeds.

    def episode(seed, ckpt):              # top level, so worker processes can import it
        ...
        return dict(kept=True, laps=2.4)

    R = evaluate(episode, range(50000, 50120), args=("runs/x/ckpt.zip",))
    save_jsonl(R, "logs/x_eval.jsonl")
    print(summarise(R, rates=["kept"], means=["laps"]))
    print(compare(R, R_other, "laps", "new", "old"))
"""
import json
import os
from multiprocessing import get_context

from . import stats


def _call(job):
    fn, seed, args, kwargs = job
    r = fn(seed, *args, **kwargs)
    return dict(r, seed=seed)


def evaluate(fn, seeds, procs=None, args=(), kwargs=None, start="fork"):
    """fn(seed, *args, **kwargs) -> dict, for each seed, on `procs` workers (default: all cores but one).
    Each worker runs one episode at a time; results come back in seed order with the seed added."""
    seeds = list(seeds)
    procs = procs or max(1, (os.cpu_count() or 2) - 1)
    jobs = [(fn, s, tuple(args), kwargs or {}) for s in seeds]
    if procs == 1:
        return [_call(j) for j in jobs]
    with get_context(start).Pool(min(procs, len(jobs)), maxtasksperchild=None) as P:
        return P.map(_call, jobs, chunksize=1)


def save_jsonl(results, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def by_seed(results, key):
    return {r["seed"]: float(r[key]) for r in results}


def compare(a, b, key, name_a="a", name_b="b"):
    """Same-seed comparison of two result lists on one key (booleans count as 0/1)."""
    return stats.fmt_paired(stats.paired(by_seed(a, key), by_seed(b, key)), name_a, name_b)


summarise = stats.summarise
