# Milestones

## 現在の状態

- MS-008: status=awaiting_ratification。`loop_axis_state.json` の operator trigger が観測され、`make loop-halt-check` が `verdict rc=0` を返すまで axis work を開始しない。
- §4 の絶対 loss 比較: private `src.data` pipeline がこの公開mirrorにないため blocked。依存元が利用可能になった後、production baseline と比較できる証拠を取得する。

## 完了済みの根拠

§4 verdict は operator-landed。残る作業は上記の外部依存のみで、現時点に実行可能な ready Work はない。canonical status と再開条件は [GOAL](GOAL.md) に記録する。
