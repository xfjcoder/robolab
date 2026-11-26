"""Checkpoint scoring and stop rules, run by the supervisor while training goes on.

watch config (all optional except what a rule needs):
    ckpt        glob for checkpoints, relative to the run's cwd, e.g. "runs/x/checkpoints/*.zip"
    score       shell command scoring one checkpoint, with {ckpt} and {step}; it must print a line
                "SCORE: <number>" or a JSON object with a "score" key (other JSON keys are kept as extras)
    higher      True if a higher score is better (default True)
    every       seconds between looks for new checkpoints (default 60)
    timeout     seconds allowed per scoring command (default 3600)
    no_progress stop after this many scored checkpoints in a row without a new best (by min_delta)
    min_delta   how much better than the best a score must be to count as progress (default 0)
    collapse    stop when the last collapse_n scores are all worse than best by this fraction of |best|
    collapse_n  default 2
    require     [[step, score], ...]: once a checkpoint reaches `step`, the best so far must be at least `score`
    stall_min   stop when the log has not changed for this many minutes
    max_hours   stop after this many hours
"""
import glob
import json
import re
import subprocess
import time
from pathlib import Path

SCORE_RE = re.compile(r"SCORE[:=]\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def step_of(path):
    """Training step from a checkpoint name: 'ppo_103999740_steps.zip' -> 103999740 (the last number in it)."""
    nums = re.findall(r"\d+", Path(path).stem)
    return int(nums[-1]) if nums else None


def parse_score(text):
    """-> (score or None, extras dict). Takes the last line that carries a score."""
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                d = None
            if isinstance(d, dict) and "score" in d:
                return float(d.pop("score")), d
        m = SCORE_RE.search(line)
        if m:
            return float(m.group(1)), {}
    return None, {}


def check_rules(cfg, scored):
    """scored: [{"step", "score"}...] in step order (failed scorings have score None). -> stop reason or None."""
    S = [s for s in scored if s.get("score") is not None]
    if not S:
        return None
    sign = 1.0 if cfg.get("higher", True) else -1.0
    v = [sign * s["score"] for s in S]
    delta = cfg.get("min_delta", 0.0)
    best_i = 0
    for i in range(1, len(v)):
        if v[i] > v[best_i] + delta:
            best_i = i
    best = S[best_i]
    if cfg.get("no_progress") and len(v) - 1 - best_i >= cfg["no_progress"]:
        return (f"no_progress: best {best['score']:g} at step {best['step']}, "
                f"{len(v) - 1 - best_i} checkpoints since without a new best")
    if cfg.get("collapse") is not None:
        n = cfg.get("collapse_n", 2)
        bar = v[best_i] - cfg["collapse"] * abs(v[best_i])
        tail = v[best_i + 1:][-n:]
        if len(tail) >= n and all(x < bar for x in tail):
            return (f"collapse: last {n} scores {[S[-k]['score'] for k in range(n, 0, -1)]} vs best "
                    f"{best['score']:g} at step {best['step']}")
    for step, need in cfg.get("require", []):
        reached = [i for i, s in enumerate(S) if s["step"] is not None and s["step"] >= step]
        if reached and max(v[:reached[0] + 1]) < sign * need:
            return f"too_slow: best {sign * max(v[:reached[0] + 1]):g} by step {S[reached[0]]['step']}, needed {need:g} by {step}"
    return None


class Watcher:
    def __init__(self, cfg, run_dir, cwd, log, env=None):
        self.cfg, self.dir, self.cwd, self.log, self.env = cfg, Path(run_dir), cwd, Path(log), env
        self.file = self.dir / "scores.jsonl"
        self.scored = [json.loads(l) for l in self.file.read_text().splitlines()] if self.file.exists() else []
        self.last_look = 0.0

    def pending(self):
        if not self.cfg.get("ckpt"):
            return []
        done = {s["ckpt"] for s in self.scored}
        C = [c for c in glob.glob(str(Path(self.cwd) / self.cfg["ckpt"])) if c not in done]
        return sorted(C, key=lambda c: (step_of(c) if step_of(c) is not None else -1, Path(c).stat().st_mtime))

    def score(self, ck):
        cmd = self.cfg["score"].format(ckpt=ck, step=step_of(ck))
        t0 = time.time()
        try:
            r = subprocess.run(cmd, shell=True, cwd=self.cwd, env=self.env, capture_output=True, text=True,
                               timeout=self.cfg.get("timeout", 3600))
            score, extra = parse_score(r.stdout)
            err = None if score is not None else f"exit {r.returncode}, no score: {(r.stdout + r.stderr)[-300:]}"
        except subprocess.TimeoutExpired:
            score, extra, err = None, {}, "timeout"
        rec = dict(ckpt=ck, step=step_of(ck), score=score, seconds=round(time.time() - t0, 1), time=time.time(), **extra)
        if err:
            rec["error"] = err
        self.scored.append(rec)
        with open(self.file, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def tick(self, start, force=False):
        """Called every few seconds by the supervisor. -> stop reason or None."""
        cfg = self.cfg
        if cfg.get("max_hours") and time.time() - start > 3600 * cfg["max_hours"]:
            return f"max_hours: {cfg['max_hours']} h"
        if cfg.get("stall_min"):
            last = self.log.stat().st_mtime if self.log.exists() else start
            if time.time() - max(last, start) > 60 * cfg["stall_min"]:
                return f"stall: log unchanged for {cfg['stall_min']} min"
        if not cfg.get("score") or (not force and time.time() - self.last_look < cfg.get("every", 60)):
            return None
        self.last_look = time.time()
        for ck in self.pending():
            self.score(ck)
            reason = check_rules(cfg, self.scored)
            if reason:
                return reason
        return None

    def best(self):
        S = [s for s in self.scored if s.get("score") is not None]
        if not S:
            return None
        return (max if self.cfg.get("higher", True) else min)(S, key=lambda s: s["score"])
