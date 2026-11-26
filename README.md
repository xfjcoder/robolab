# robolab

Run, watch, sweep and evaluate simulation experiments on one machine (CPU, MuJoCo, SB3 or anything else).
It exists because most of the time lost across the earlier projects (go1_rl_walk, slam_sim, wam,
barrett_wam, panda_vision_grasp, allegro_hand, shadow_hand) went to runs nobody noticed had failed, stalled
or plateaued, and to comparisons decided inside the noise.

```
pip install -e ~/robo/robolab        # gives the `lab` command
```

## What it does

| piece | what for |
|---|---|
| `lab run` | a detached run under a supervisor: own process group, waited on by PID (never by name), exit code, git commit, log |
| watcher (`--ckpt --score ...`) | scores every checkpoint as it appears; **stops the run** on no progress, collapse, too slow, a stalled log, or a time limit |
| `lab sweep` | short pilot runs over a grid, `--par` at a time, each watched, ranked at the end |
| `lab status / wait / tail / scores / stop` | machine-readable state (`--json`), `wait` exits 0 only if every run finished cleanly, `tail` drops EGL teardown noise but never a real traceback |
| `robolab.stats`, `lab rate`, `lab n` | confidence intervals, same-seed comparisons, episodes needed to tell two policies apart |
| `robolab.evalpool` | parallel per-episode evaluation with results kept per seed (jsonl) |
| `robolab.media` | GIFs (no `optimize=True`), shrunk copies for READMEs, montages, `show()` via xdg-open |

Runs live in `<project>/.lab/<name>/` (add `.lab/` to `.gitignore`); `lab` finds the nearest `.lab` upward like
git does, and `lab status --global` lists runs of every project on the machine.

## Recipes

**A watched training run.** The score command gets `{ckpt}` and `{step}` and prints `SCORE: x` (or a JSON line
with `"score"`; other keys are stored too).

```
lab run fig8_32 --log logs/fig8_32.out --env MUJOCO_GL=egl --env PYTHONPATH=. \
    --ckpt 'runs/fig8_32/checkpoints/*.zip' \
    --score 'python3 score_fig8.py {ckpt} --n 30' \
    --no-progress 4 --collapse 0.4 --require 8000000:1.0 --stall-min 30 --max-hours 12 \
    -- python3 train.py --run-name fig8_32
lab wait fig8_32          # run this in the background: it returns when the run ends, for any reason
```

Stop rules (all optional):
- `--no-progress N`: N scored checkpoints in a row without a new best (`--min-delta` to ignore tiny gains).
- `--collapse F`: the last `--collapse-n` scores are all worse than the best by the fraction F of |best|.
- `--require STEP:SCORE`: by STEP the best must have reached SCORE (repeatable; "no tightening in 8M steps").
- `--stall-min M`: the log has not changed for M minutes.
- `--max-hours H`.

**A pilot sweep** before any long run: many short runs, keep the winner.

```
lab sweep pilot --grid lr=3e-4,1e-4 --grid ent=0,0.005 --par 3 --log-dir logs \
    --ckpt 'runs/{name}/checkpoints/*.zip' --score 'python3 score.py {ckpt}' --no-progress 3 \
    -- python3 train.py --lr {lr} --ent {ent} --timesteps 2000000 --run-name {name}
lab status pilot          # children are pilot.lr=3e-4.ent=0 ...; the sweep's log ends with a ranking
```

**Evaluating and comparing.** Keep per-episode results, compare on the same seeds, read the interval:

```python
from robolab import evalpool

def episode(seed, ckpt):          # top level, so worker processes can import it
    ...
    return dict(kept=kept, laps=laps)

A = evalpool.evaluate(episode, range(50000, 50120), args=("new.zip",))
B = evalpool.evaluate(episode, range(50000, 50120), args=("old.zip",))
print(evalpool.summarise(A, rates=["kept"], means=["laps"]))
print(evalpool.compare(A, B, "laps", "new", "old"))
```

```
$ lab rate 93 120 80 120
93/120 vs 80/120: difference +10.8%, 95% CI -0.5% to +21.8%  (could be zero)
$ lab n 0.75 0.85
250 episodes per policy to tell 75% from 85% (5% test, power 80%)
```

## Working rules this is built for

1. Estimate compute before starting: steps needed x seconds per step. Over ~4 h per experiment, change the
   method, the task, or the hardware first.
2. Pilot sweeps (short, parallel, watched) before any long run; long runs always have stop rules.
3. Every comparison on the same seeds, with a confidence interval; size the evaluation with `lab n`.
4. A stage has a time budget; three negative levers in a row means stop or change approach.

## Helper agents and process notes

- `lab agents list / install`: three narrow helper agents for Claude Code: `scout` (read-only research),
  `verifier` (re-checks a claimed result on fresh seeds with limited cores) and `reviewer` (read-only code
  review for result-breaking bugs). One main session owns the project; helpers never compete with its runs.
  See [docs/agents.md](docs/agents.md).
- [docs/dynamic_skill_process.md](docs/dynamic_skill_process.md): how the arm pose and the throw/catch
  tuning were chosen for arm + hand juggling (LP feasibility gate, pose families, SLSQP start, CEM in full
  simulation, closing the cycle, randomised robustness, diagnosis). Reusable for other fast arm skills.

## Tests

`python3 -m pytest -q` (about 20 s; real detached supervisors on a fake training script).
