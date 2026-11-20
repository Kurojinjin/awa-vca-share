# 検証済みの版の保存（2026-11-11）

改訂計画（docs/structure_search_128_revision_plan.md）の実装の前に、コード・テスト・文書・設定 82 ファイルを `code_snapshot.tar.gz` に固めた。hash は `sha256.csv`。

- この版で、テスト 155 件が複製環境で合格し、停止・再開・二重起動の確認（`132616_resume_check_compare`）が通った。
- data/source/ と results/ は含めない。git のコミットはしていない。
- 戻すとき：`tar xzf code_snapshot.tar.gz -C <空のフォルダ>` で取り出して比べる（直接上書きしない）。
