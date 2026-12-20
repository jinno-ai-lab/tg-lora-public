# TG-LoRA — 短期 Order

長期計画: [docs/GOAL_LONG_TERM.md](docs/GOAL_LONG_TERM.md)。研究目的と成功条件: [docs/GOAL.md](docs/GOAL.md)。待機根拠とmilestone状態: [docs/MILESTONES.md](docs/MILESTONES.md#external-dependencies--operator-decisions-required)。

## TG-LORA-PF-AM

- Plan ID: `TG-LORA-PF-AM`（既存IDを継続）
- 許可済み事業参照: none — Task Packet に提供なし。リポジトリの既存目的から続ける。
- 成果: 外部判断・証拠待ちを維持し、解除された依存だけを同一Plan IDの下で再計画する。
- 状態: blocked / `waiting-for-goal`。ready Work はなく、通常の研究実装は開始しない。
- 根拠: `loop_axis_state.json` は `awaiting_ratification`。基準revision `3384459d0ddc32aa074cf2bd964db256a810077a` では 9B deposit は baseline 10件、operator closeout は未着、`new_ms_axis_opened` は未設定。現在の pre-flight は `verdict rc=77` / SKIP。

## 順序と解除条件

解除条件と担当境界は [MILESTONES.md](docs/MILESTONES.md#external-dependencies--operator-decisions-required) を正本とする。9B deposit、operator closeout承認、新しいmilestone axisのいずれかを新証拠で確認した場合に限り、そのtriggerに対応する計画ノードと依存Workを見直す。private repo の production-baseline absolute-loss 計測はこの公開repoの作業として代行しない。

axis work の前に `make loop-halt-check` を実行する。`verdict rc=77` はproduceせず待機、`verdict rc=0` は具体的なready Workがある場合だけ着手、make自体の非zeroはpre-flight故障として停止・報告する。triggerを見ただけでready Workや受入条件を捏造しない。
