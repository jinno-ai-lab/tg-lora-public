# TG-LoRA Milestones

### Work TG-LORA-NEXT-01
Status: ready
Task: Use the published evidence to decide the next scope for this public mirror. Confirm whether product work is executable here without the private `src.data` pipeline; if not, prepare an owner decision on where the remaining target-scale measurement belongs and what evidence would accept it. Do not start a §4 research run or change the landed §4 decision.
Acceptance: This entry cites canonical purpose and goal evidence, states the public-mirror limitation, gives bounded options and a recommendation, and names the exact owner decision required. After the owner decides, record that evidence and create the concrete follow-up Work as `Status: ready` in this file while moving the single `docs/GOAL.md` Next Action pointer to it in the same revision.

### Decision context

- `PURPOSE.md`, `## 次の一手`, records the 2026-07-29 §4 decision as landed (`SHIP`) and identifies private `src.data` absolute-loss measurement as the remaining open item, unavailable from this public mirror.
- `docs/GOAL.md`, `## 4. 実行計画`, defines the target-scale Progressive Freezing evidence goal; `SYSTEM_CONSTITUTION.md` names `docs/GOAL.md` as its canonical source.
- `AGENTS.md` identifies this checkout as a public snapshot and says its private `src.data` differs and is intentionally unavailable here.

### Owner decision required

- Option A: assign the remaining target-scale absolute-loss measurement to the private repository that owns `src.data`, with its authorized operator, available data, resource limit, and measurable acceptance recorded there.
- Option B: keep target-scale measurement deferred for this public mirror and authorize a separately evidenced public-repository outcome before opening further product work.
- Recommendation: Option A best follows the existing purpose while keeping private data and its execution in the owning repository. Choose Option B if that repository or its authorized resources are unavailable.
- Exact decision: select A or B, identify the responsible repository/owner, and state the evidence that will close the selected path. Do not report the target-scale goal complete from proxy evidence.
