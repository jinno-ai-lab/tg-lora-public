# Worker Guidance (DOT)

## Entry points

- Read `SYSTEM_CONSTITUTION.md`, `PURPOSE.md`, `docs/GOAL.md`, `MILESTONES.md`, and `AGENTS.md` before selecting work. `docs/GOAL.md` is the canonical research goal; `PURPOSE.md` summarizes milestone state.
- `AGENTS.md` is the AI work entry point. `AUTOMATION.md` records the existing trigger and kill switch. `LOOP.md` owns the bounded ordinary-development cycle. Do not add a driver or change its enabled/paused state as part of a task.
- Current next work is the single `Milestone Work` linked from `docs/GOAL.md` under `## Next Action`; use its `Task` and `Acceptance` in `docs/MILESTONES.md`.
- Shared standard: `tas-repository-standard:registry/standards.yaml`; application procedure: `tas-repository-standard:skills/repository-standard-maintenance/SKILL.md`.

## Work and verification

- Preserve the TG-LoRA purpose and its distinction between proxy evidence and target-scale results. Check the current source and recorded evidence before claiming a milestone complete.
- Before §4 or MS-008 axis work, run `make loop-halt-check`; follow its `verdict rc=77` (SKIP), `verdict rc=0` (PROCEED), and nonzero (BROKEN) contract in `AGENTS.md` and `PURPOSE.md`.
- Use the repository's existing commands when relevant: `make test` for the LOOP test gate, `make lint` for lint changes, and targeted GPU-free gates from `make gates-ci` where the task requires them. Do not launch model training or data downloads unless the selected Work explicitly requires and authorizes them.
- This public mirror intentionally lacks the private `src.data` pipeline. Keep private-data measurement in its owning repository and do not infer target-scale results from proxy fixtures.
- Do not alter `AUTOMATION.md`, workflows, or kill-switch state unless the assigned Work requires it. Keep each run to one bounded improvement, commit only its changed files, and leave push/PR handling to the assigned publication path.
