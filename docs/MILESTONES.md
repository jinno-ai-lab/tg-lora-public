# Milestones — TG-LoRA

計画参照: [長期計画](GOAL_LONG_TERM.md) / [短期 Order](../ORDER.md#tg-lora-pf-am)。

## Plan ID と Work ID

|Plan ID|計画ノード|Work IDs|
|---|---|---|
|TG-LORA-PF-AM|[Progressive Freezing + Activation Matching](../ORDER.md#tg-lora-pf-am)|none — 外部依存のみでready Workなし|

## Current Status

- **Active Goal**: none
- **Plan ID**: [TG-LORA-PF-AM](../ORDER.md#tg-lora-pf-am)
- **State**: `awaiting_ratification` (readiness: `waiting-for-goal`; blocked on external decisions)
- **Ready Work**: none; do not assign a Work ID while all remaining conditions are external.
- **§4 Verdict**: `SHIP landed` (`section4_landed_decision.json`, 2026-07-29)
- **Cat-A Tasks**: Exhausted (MS-PF2 4/4, MS-PF3 2/2, MS-PF4 1/1 completed)

## External Dependencies / Operator Decisions Required

1. `new 9B deposit`: an operator-side run adds a matching `tests/fixtures/freeze_validloss_ci_9b*.json` fixture beyond the recorded baseline count of 10; the current tracked count is 10. This enables passive harvest and replay.
2. `closeout approval`: operator-authored and approved closeout evidence appears at `reports/close-the-loop/close_the_loop_funnel_go_nogo_*.{json,md}`.
3. `new milestone axis`: the operator sets `operator_signals.new_ms_axis_opened` to an axis ID in `loop_axis_state.json`.
4. Measure production-baseline absolute loss in the private repository; this public mirror cannot perform that measurement.

Until an external trigger is witnessed, readiness remains `waiting-for-goal`, `awaiting_ratification` remains active, and no axis Work is ready. Do not create a successor Work just to recheck the same unchanged blocker. `make loop-halt-check` is the execution gate; `verdict rc=77` means SKIP and only `verdict rc=0` permits axis work.
