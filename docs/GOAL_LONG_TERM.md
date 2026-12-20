# TG-LoRA — 長期研究計画

計画確認日: 2026-12-21。基準: `3384459d0ddc32aa074cf2bd964db256a810077a`。
文書の役割: 本書は到達状態と計画見直し条件を示す。研究目的・技術仕様の正本は [docs/GOAL.md](GOAL.md)、短期順序は [ORDER.md](../ORDER.md)、Work の受入根拠は [MILESTONES.md](MILESTONES.md)。

## 目的と固定条件

- 目的: 少データ・多エポックの LoRA fine-tuning で Progressive Freezing により full backprop 相当の品質を保ち、backward 計算の総量を減らす。現行研究路線は Progressive Freezing + Activation Matching。
- 最終成果と判定範囲: `docs/GOAL.md` §4 の定義に従い、validation loss の劣化を事前に定めた許容幅内に保ち、backward FLOPs をランダム順フリーズ対照より有意に削減する。両方を満たした場合だけ成功とする。
- 保護条件: 未測定の結果を成功と扱わない。帰無基準、独立した評価、full-backprop 対照を保つ。対象repoの目的・外部権限・実行状態を推測で広げない。
- 責務境界: この公開repoは実装・公開可能な計画と証拠を所有する。operator-owned 9B run、closeout承認、新しい研究軸の開設、および private repo の production-baseline 計測は外部依存として扱う。

## 計画IDと許可済み事業参照

|Plan ID|Business ID|Goal ID@Revision|Business Activity ID|Task/Receipt Ref|対象範囲|計画ノード|
|---|---|---|---|---|---|---|
|TG-LORA-PF-AM|none — Task Packet に許可済み事業参照なし|none|none|none|TG-LoRA研究計画・公開repoのreadiness文書|Progressive Freezing + Activation Matching の研究目的と外部待機条件|

Plan ID `TG-LORA-PF-AM` は既存IDを再利用する。文言、commit、Work状態で変更しない。事業参照がないため、リポジトリの既存目的を起点とする。計画を再評価するのは、ownerが目的・制約を変えた場合、外部triggerまたは受入証拠が変わった場合、計画範囲内の新証拠が現在の前提を崩した場合、共通契約が変わった場合、またはPlan ID/リンクの不整合を検出した場合に限る。

## 現在地と証拠

|経路・責務|正本|観測状態|残る原因|
|---|---|---|---|
|研究目的・成功条件|[docs/GOAL.md](GOAL.md) §0 / §4 / §7|現行路線は Progressive Freezing + Activation Matching。成功条件は品質保持と対照超過のbackward削減の両立。|詳細な実験条件と過去の結果は GOAL に保持する。|
|§4 / MS-008 axis gate|[loop_axis_state.json](../loop_axis_state.json)、[docs/MILESTONES.md](MILESTONES.md#external-dependencies--operator-decisions-required)|`awaiting_ratification`。基準時点では外部triggerなし。`make loop-halt-check` は SKIP / `verdict rc=77`。|operator-owned trigger が確認されるまで軸作業を開始できない。|
|現在の作業準備|[ORDER.md](../ORDER.md#tg-lora-pf-am)、[docs/GOAL.md](GOAL.md)、[docs/DOT.md](DOT.md)|`waiting-for-goal`。ready Work と Current Work ID はない。|9B deposit、closeout承認、新軸の開設、private production-baseline 計測。|

## 維持する判断と次の段階

|段階|成果|証拠・状態|進む条件|
|---|---|---|---|
|§4 verdict|operator-landed の `SHIP` 判断を履歴として維持する。|`docs/MILESTONES.md` と `loop_axis_state.json` に記録された TIES / 品質保持の verdict。|既存の判断を再評価する新証拠が現れる場合だけ、該当する計画ノードを見直す。|
|ratification待ち|外部判断とrepo内ゲートの境界を守る。|現在は `awaiting_ratification`、未発火trigger、ready Workなし。|MILESTONES に列挙されたtriggerのいずれかを実物で確認し、`make loop-halt-check` が `verdict rc=0` を返す。|
|後続の研究・closeout|triggerが解除した範囲だけを進める。|次のaxisやcloseout成果は未作成。|trigger固有の成果・受入条件が確定してから、既存Plan IDの依存範囲だけを更新する。|

計画基準revisionの対象範囲に差分がなく、Plan ID・受入証拠・リンクが有効なら、この計画と依存Workを再利用する。待機中にWorkを作らず、Dot起動や実装へ進まない。
