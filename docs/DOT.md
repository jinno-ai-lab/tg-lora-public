# DOT — TG-LoRA Worker Instructions

## Scope & Entry Points

- **Long-term plan & short-term order**: [docs/GOAL_LONG_TERM.md](GOAL_LONG_TERM.md) / [ORDER.md](../ORDER.md#tg-lora-pf-am)
- **Purpose & Goal**: [docs/GOAL.md](GOAL.md) (distilled in [SYSTEM_CONSTITUTION.md](../SYSTEM_CONSTITUTION.md))
- **Milestones & Status**: [docs/MILESTONES.md](MILESTONES.md)
- **Agent Rules**: [AGENTS.md](../AGENTS.md)
- **Loop Procedure**: [LOOP.md](../LOOP.md)

## Current Readiness

- **State**: `waiting-for-goal`; [REPO_METADATA.json](../REPO_METADATA.json) records the blocked state and the public blob of [loop_axis_state.json](../loop_axis_state.json).
- **Plan ID**: [TG-LORA-PF-AM](../ORDER.md#tg-lora-pf-am); **Current Work ID**: none. No repository-owned axis Work is ready.
- Resume only after a trigger listed in [docs/MILESTONES.md](MILESTONES.md#external-dependencies--operator-decisions-required) is witnessed. Re-run `make loop-halt-check`; proceed with a ready Work only when it reports `verdict rc=0`.

## Worker Scope While Blocked

This file is the worker guidance for [Plan ID TG-LORA-PF-AM](../ORDER.md#tg-lora-pf-am). The current assignment has no Work ID: preserve the external wait conditions, do not start Dot or implementation, and do not create a placeholder Work. Once a trigger is evidenced, update only its affected plan node and dependent Work, then follow the readiness gate above. The owner of each external dependency remains identified in [MILESTONES.md](MILESTONES.md#external-dependencies--operator-decisions-required).

## Pre-Flight Checks (Mandatory)

Before any axis work, run:

```bash
make loop-halt-check
```

- `verdict rc=77` (SKIP): Do not produce any axis work.
- `verdict rc=0` (PROCEED): Proceed with the assigned Work.
- Non-zero `make` exit: Pre-flight is broken; report and stop.

## Verification Commands

- **CI / Lint / Gates**: `make ci` (ruff + spine anchor + gates-ci + pytest)
- **Unit Tests**: `make test`
- **Lint**: `make lint`
- **Status Check**: `make check-status`

## Safety Boundaries & Handoff

- Do not push directly to the default branch or force-push.
- Do not add `data/`, `runs/`, `reports/`, or customer data to git.
- Publish changes via a non-draft PR through the configured TAS route (`tas/auto/...`) and hand off to the existing TAS merge scope.
