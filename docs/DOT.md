# Worker guidance

## リファクタリング手順

1. 作業開始時は [AGENTS.md](../AGENTS.md)、[GOAL](GOAL.md)、[Milestones](MILESTONES.md)、[LOOP.md](../LOOP.md) を読み、目的・受入・停止条件を確認する。論文作業では [paper hub](paper/README.md) からcanonical sourceへ進む。
2. §4/MS-008の未達軸に着手する前に `make loop-halt-check` を実行する。`verdict rc=77` はSKIP（produce nothing）、`verdict rc=0` はPROCEED。`make`自体の非ゼロ終了はBROKENとして停止する。SKIP中に軸実験や新しいmilestoneを作らない。
3. 現在の再開条件は [GOAL](GOAL.md) と [Milestones](MILESTONES.md) が正本。operator triggerの成立またはprivate `src.data` の提供を推測しない。PURPOSEの凍結済み履歴・次の一手は書き換えず、完了済み研究を再実行しない。
4. 再開後はGOAL/MILESTONESに指定された具体的Workだけを行い、既存Makefile targetと対象テストを使う。文書のみの変更では製品suiteを実行しない。実験を行う場合は同じ条件の既存記録を再利用し、結果をcanonicalなstatus/artifactへ反映する。
5. 変更は小さく、関係するリンクと直接の受入条件を確認する。`src/data/` はprivate pipelineで、このpublic mirrorには格納しない。
6. 完了したrepo変更は設定済みTAS publish routeへ渡す。非draft PRを既存TAS merge scopeにhandoffし、worker自身はmergeしない。
