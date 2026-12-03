# 2026-11-10 の実行結果

## 同じ検証の組（移行前の形の索引。2026-11-17 に追記）

同じ名前の実行が複数ある検証。どれを使うかは、下の「実行の一覧」の状態の注記で確かめる（注記が無い組は、時刻の最も遅いものが最後の実行）。

| 検証 | 実行の数 | 実行フォルダ（時刻順） |
|---|---|---|
| ca_weight_smoke | 2 | [160052](160052_ca_weight_smoke/)、[160117](160117_ca_weight_smoke/) |
| fig5_n2_audit | 2 | [233835](233835_fig5_n2_audit/)、[233956](233956_fig5_n2_audit/) |

## 実行の一覧

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 03:01:23 | [030123_ca_pathway_smoke](030123_ca_pathway_smoke/) | Ca 経路の比較（T100 探索 [1]、seed 添字 [0, 1]、B1 補助 True） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了） |
| 03:07:35 | [030735_ca_pathway_pretest](030735_ca_pathway_pretest/) | Ca 経路比較の本実行前：短い確認との hash の一致、単体テスト | 完了 |
| 03:07:40 | [030740_ca_pathway_compare](030740_ca_pathway_compare/) | Ca 経路の比較（T100 探索 [1, 2, 3]、seed 添字 [0, 1, 2, 3, 4]、B1 補助 True） | 完了 |
| 16:00:52 | [160052_ca_weight_smoke](160052_ca_weight_smoke/) | Ca の濃度の重みの比較（T100 探索 [1]、seed 添字 [0, 1]、B1 補助 True、q = 1 の推定し直し True） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：失敗） |
| 16:01:17 | [160117_ca_weight_smoke](160117_ca_weight_smoke/) | Ca の濃度の重みの比較（T100 探索 [1]、seed 添字 [0, 1]、B1 補助 True、q = 1 の推定し直し True） | 削除（利用者の指示、2026-12-03。smoke・失敗。元の状態：完了） |
| 16:20:20 | [162020_ca_weight_pretest](162020_ca_weight_pretest/) | Ca の重みの比較の本実行前：環境の記録、短い確認との hash の一致、単体テスト | 完了 |
| 16:20:34 | [162034_ca_weight_compare](162034_ca_weight_compare/) | Ca の濃度の重みの比較（T100 探索 [1, 2, 3]、seed 添字 [0, 1, 2, 3, 4]、B1 補助 True、q = 1 の推定し直し False） | 完了 |
|  | （同じフォルダに追記） | 解釈の点検：`weight_interpretation_check.py` の check_*.csv と REPORT 9 節を追加。修正前の報告は REPORT_before_interpretation_check.md | 完了 |
| 23:38:35 | [233835_fig5_n2_audit](233835_fig5_n2_audit/) | Fig5AB の N2 の元時系列の監査（読むだけ） | 削除（利用者の指示、2026-12-03。途中の版。元の状態：完了。233956 に置き換え（「個体か平均か」の項目を足す前の版）） |
| 23:39:56 | [233956_fig5_n2_audit](233956_fig5_n2_audit/) | Fig5AB の N2 の元時系列の監査（読むだけ） | 完了 |
