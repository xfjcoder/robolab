# Helper agents

One main session owns the project: the plan, the code, the runs and the CPU. Helpers are narrow, short-lived
and cheap, and they never compete with the runs for cores. Parallel "project agents" (one per stage or per
idea) are deliberately not part of the scheme: on one 16-thread machine they slow each other's simulations,
duplicate context, and leave nobody responsible for the result.

```
lab agents list                          # what is available
lab agents install                       # copy them into ./.claude/agents (run in the project root)
lab agents install --project ~/robo/x    # or into another project; --force overwrites local edits
```

The definitions live in `robolab/agents/*.md` (Claude Code subagent format: frontmatter with name,
description, tools, model; the body is the agent's instructions). Edit them there and re-install.

| helper | when | can | cannot |
|---|---|---|---|
| `scout` | before a stage or a method choice: assets and their limits, prior work, API facts, numbers derivable from specs | read files, search the web | edit, run anything |
| `verifier` | before reporting or committing a pass, a too-clean number, or a comparison that picks a direction | re-run the evaluation on **fresh seeds** (90000+), at most 4 cores, through `lab run` / `lab wait` | edit project code or tuned parameters |
| `reviewer` | before a milestone commit that touched a controller, planner, detector, reward or evaluation | read the diff and code, git read-only commands | edit, run simulations |

## When to use one (and when not)

- **Use** when the question is bounded and the answer can be checked: "which UR arms in mujoco_menagerie
  carry 4 kg and what are their joint speed limits", "does the Stage 1 pass hold on 120 fresh seeds",
  "review the catch detector change".
- **Don't** for work that needs the project's accumulated context (designing the next controller, tuning),
  or that would start heavy compute while the main session's runs are going. Do those in the main session.
- **At most one helper running at a time** while a tuning or evaluation run is active; a verifier waits
  for the machine (`lab status`) rather than squeezing in.
- The helper's report is input, not truth: the main session reads it, checks anything surprising, and
  reports to the user in its own words.

## How each fits the working rules

- Scout: rule 1 (estimate before starting). Its numbers go into the stage's feasibility gate.
- Verifier: rule 3 (same seeds, intervals) from the outside: it uses seeds the result was never tuned or
  reported on, and checks the criterion as written (median vs mean, every run counted, limits on measured
  motion).
- Reviewer: catches the bugs that made earlier results wrong (false success detectors, privileged state in
  a "measured" pipeline, segments evaluated past their end, live-data planning).
