# 2026-11-13 の実行結果

## 同じ検証の組（移行前の形の索引。2026-11-17 に追記）

同じ名前の実行が複数ある検証。どれを使うかは、下の「実行の一覧」の状態の注記で確かめる（注記が無い組は、時刻の最も遅いものが最後の実行）。

| 検証 | 実行の数 | 実行フォルダ（時刻順） |
|---|---|---|
| v_nested_synthetic_check | 3 | [182447](182447_v_nested_synthetic_check/)、[191125](191125_v_nested_synthetic_check/)、[193018](193018_v_nested_synthetic_check/) |

## 実行の一覧

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 00:02:39 | [000239_v_search_rescore](000239_v_search_rescore/) | 上位候補の行列 seed 依存の診断（results/2026-11-12/155550_v_search） | 完了 |
| 00:02:52 | [000252_rescore_structure_tables](000252_rescore_structure_tables/) | 再採点の構造差・予測 0 との差・上位候補群の表（results/2026-11-13/000239_v_search_rescore） | 完了 |
| 00:25:10 | [002510_v_final_eval_check](002510_v_final_eval_check/) | 10⁻⁷ の追加評価の事前の確認（10⁻⁷ は読まない。results/2026-11-12/155550_v_search） | 完了 |
| 00:36:09 | [003609_v_final_eval_freeze](003609_v_final_eval_freeze/) | 10⁻⁷ の追加評価の前の凍結（計画・コード・候補・条件・テスト・環境の sha256。10⁻⁷ は開かない） | 完了 |
| 02:01:44 | [020144_v_final_eval](020144_v_final_eval/) | V の探索の代表候補の 10⁻⁷ での追加評価（results/2026-11-12/155550_v_search） | 完了 |
| 16:20:56 | [162056_v_structure_report](162056_v_structure_report/) | V の構造比較のレポート（再現波形・選択済みのパラメータ。既存の結果から。選び直し・評価の変更なし） | 完了 |
| 18:24:47 | [182447_v_nested_synthetic_check](182447_v_nested_synthetic_check/) | 入れ子の比較の合成データでの通しの確認（実データ・10⁻⁷ を使わない） | 完了 |
| 18:33:49 | [183349_v_nested_timing](183349_v_nested_timing/) | 入れ子の比較の短い時間の測定（Sobol 8 点・TPE 4 評価、wide、外側の評価なし） | 完了 |
| 19:11:25 | [191125_v_nested_synthetic_check](191125_v_nested_synthetic_check/) | 入れ子の比較の合成データでの通しの確認（実データ・10⁻⁷ を使わない） | 削除（利用者の指示、2026-12-03。途中の版。元の状態：中断（前のセッションの終了で途中停止。結果は使わない）） |
| 19:30:18 | [193018_v_nested_synthetic_check](193018_v_nested_synthetic_check/) | 入れ子の比較の合成データでの通しの確認（実データ・10⁻⁷ を使わない） | 完了 |
| 19:39:17 | [193917_v_nested_freeze](193917_v_nested_freeze/) | 入れ子の比較の本実行の前の凍結（計画・コード・テスト・設定・時間の測定・環境の sha256。探索・外側の評価はしない） | 完了 |
| 19:51:08 | [195108_v_nested_compare](195108_v_nested_compare/) | 入れ子の LOCO での V の比較の探索（規模 main） | 完了 |
