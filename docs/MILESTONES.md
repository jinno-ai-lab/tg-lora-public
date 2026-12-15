# TG-LoRA — マイルストーンと小作業

計画基準: 2026-12-15 / 52392c3（dot-milestone-loop 適用による docs-only 計画整備）。
長期方針: [docs/GOAL.md](GOAL.md) §0（目的）・§4（実行計画）。実装・受入の正本: [docs/GOAL.md](GOAL.md) §4・§6、[docs/eval_plan_and_status.md](eval_plan_and_status.md)。
専任ワーカー指示書: [docs/DOT.md](DOT.md)。
状態はこの基準時点の観測であり、実行時に main/PR/run から再確認する。

## 構造と実行する範囲

- 検証実行の入口: `scripts/run_freeze_validloss_ci_9b.py`（§4 verdict producer、src.data 非依存）+ `make loop-halt-check`（`scripts/loop_halt_guard.py` + `loop_axis_state.json` が待機状態の正本）。
- citable 証拠: `tests/fixtures/freeze_validloss_ci_9b*.json`（baseline 10 件。両 full-budget §4 verdict は TIES で harvest 済み）。
- 本リポは public ミラーであり、private 正本（`src.data` 本番パイプライン等）の内容・ID は複製しない。

## Plan ID と Work ID

|Plan ID|計画ノード|Work IDs|
|---|---|---|
|plan-s4-verdict|[docs/GOAL.md §4](GOAL.md#4-実行計画execution-plan) — Progressive Freezing 検証（対照・帰無基準・会計）|work-s4-passive-harvest|
|plan-s4-closeout|同 §4 の ratification（MS-008 closeout と次軸の起動待ち）|work-s4-closeout-mirror, work-ms009-axis-open|
|plan-cat-c-baseline|[docs/GOAL.md §0](GOAL.md#0-目的purpose) 最終ゴールの本番条件検証（PRODUCTION baseline との絶対損失比較）|work-cat-c-production-baseline|

事業参照（business_id / goal_id@revision / business_activity_id）: 今回の Task Packet で提供・許可されていないため `none`。ORDER.md は不設置（事業作業のための ORDER 新設条件を満たさない）。上流との紐付けは private 側の task/run metadata が保持する。

## マイルストーン

|ID|利用者が得る能力・成果|対象WP|完了ゲート|標準作業枠|
|---|---|---|---|---|
|ms-s4-ratified|§4 Progressive Freezing の検証結論（TIES・品質保持 SURPASSES）が ratify され研究として確定する|work-s4-closeout-mirror|operator による closeout 承認 + ミラー側 spec/doc cross-link|30分|
|ms-next-axis|次の測定可能な研究軸（例: MS-009 prefix-cache）が開始可能になる|work-ms009-axis-open|operator による軸 open（`loop_axis_state.json` の `operator_signals.new_ms_axis_opened` 設定）|30分|
|ms-cat-c|本番データでの絶対損失比較（Cat-C）が citable になる|work-cat-c-production-baseline|PRODUCTION baseline との比較レポート + 帰無基準併記の有意性判定|30分（ミラー側の受動回収）|

依存: 2026-12-15 時点で全 Work が外部トリガ待ち（waiting）。独立して並行に進められる実行作業はない。合計 4 枠 × 約30分は標準枠の単純和であり、暦時間の保証ではない。

## 作業カード

### Work work-s4-passive-harvest

Status: waiting
Task: operator 側 9B run により新規 deposit（`tests/fixtures/freeze_validloss_ci_9b*.json` が baseline 10 件を超える）が出たときだけ、受動 harvest と citable-replay gate を実行する。
Acceptance: 新 deposit が `tests/test_replay_freeze_validloss_ci*.py` の replay gate を PASS し、`docs/eval_plan_and_status.md` の該当 status と `loop_axis_state.json` の baseline count が実際の観測に更新されていること。

- **主旨**: §4 検証の追加証拠を、再発火（churn）ではなく受動回収で取り込む。
- **Plan Ref**: plan-s4-verdict
- **依存・着手条件**: `loop_axis_state.json` の trigger `9b_leg_fired` のみ。halt guard（`make loop-halt-check`）が SKIP を返す限り着手禁止。
- **条件付き不要の判定**: 新 deposit が既存の full-budget verdict と同じ結論を変えない場合、status 更新のみで done（再分析・再適合はしない）。

### Work work-s4-closeout-mirror

Status: waiting
Task: operator が closeout を draft+approve し `reports/close-the-loop/close_the_loop_funnel_go_nogo_*.{json,md}` が出現したとき、spec/doc の cross-link ミラー整理を行う。
Acceptance: closeout 正本へのリンク切れがなく、対応する spec・docs の参照が `scripts/check_spine_anchors.py` を PASS すること。

- **主旨**: ratification（選択肢 a）のミラー側の受動整理。
- **Plan Ref**: plan-s4-closeout
- **依存・着手条件**: trigger `closeout_approved` のみ。closeout 文書の新規作成（5th halt-doc 相当）は禁止。
- **条件付き不要の判定**: operator が選択肢 c（saturated → halt 継続）を選んだ場合、この Work は not_needed。

### Work work-ms009-axis-open

Status: waiting
Task: operator が新測定軸（例: MS-009 prefix-cache）を open した後、その軸の最初の TASK を実行する。
Acceptance: `loop_axis_state.json` の `operator_signals.new_ms_axis_opened` が axis id に設定され、当該軸の最初の作業成果が受入条件つきで PR として handoff されていること。

- **主旨**: 次軸（選択肢 b）の開始条件が整った後の最初の一歩。
- **Plan Ref**: plan-s4-closeout
- **依存・着手条件**: trigger `new_ms_axis_opened` のみ。軸の単独 open（feedback が警告する churn）は禁止。
- **条件付き不要の判定**: operator が別の軸・方針を指示した場合、この Work は not_needed（新指示が正本）。

### Work work-cat-c-production-baseline

Status: waiting
Task: private `src.data` が公開ミラーで利用可能になった後、絶対損失 vs PRODUCTION baseline 比較（Cat-C）を実行する。
Acceptance: PRODUCTION baseline との valid_loss 比較が帰無基準・ブートストラップ CI 併記（GOAL §4 統計の歯止め・§7 鉄則準拠）で判定され、citable なレポートとして commit されていること。

- **主旨**: 最終ゴール（§0）の本番条件検証。§4 verdict（A/B 比較）は既に完了しており、これは絶対損失側の残件。
- **Plan Ref**: plan-cat-c-baseline
- **依存・着手条件**: private `src.data` の提供（外部依存。着手可能になるまで estimation すら現在値に転記しない）。
- **待ち・失敗・再開**: 待機根拠は `REPO_METADATA.json` の `short_term`（source = `loop_axis_state.json`）。提供され次第、`--data-file` rail（e135736 実績）で着手する。

## 完了と再計画

- 全 Work が外部依存に局所化されている間は Active Goal を `none`（waiting）とし、GOAL の Work リンクを置かない。同じ判断依頼を繰り返さない。
- トリガが witness されたら: 該当 Work を ready にし、GOAL の `## Next Action` から `Milestone Work: [work-id](MILESTONES.md#work-<id>)` 形式で1件だけリンクする（同一公開 commit 上で TAS validator が通ること）。
- runtime 進捗・raw 証拠はこの文書に日誌として追記せず、既存の run レポート・fixtures・`docs/llm-wiki/log.md` に置く。
- 現在の実行波の終了条件: 上記 4 Work の受入完了、または owner による目的変更。
