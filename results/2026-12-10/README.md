# 2026-12-10 の実行結果

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 00:12:03 | [search_coverage_check/](search_coverage_check/)（最後の実行 001203） | 探し方の確認：開始点 64（Fig5AB 案 B、判定の 16 fold × seed 5 × 5 モデル、元 results/2026-12-09/representative_rule_sensitivity/104858） | 完了 |
| 22:48:41 | [search_reference_check/](search_reference_check/)（最後の実行 224841） | 探し方の確認（別系統の参照）：A3（Sobol 64）と DE、1 モデル × ['fig5_b'] × split_set [2, 3, 4, 5] × outer fold [1, 2, 3, 4] | 完了 |
| 13:52:12 | [search_sufficiency_summary/](search_sufficiency_summary/)（最後の実行 135212） | 探し方の十分性の集計（results/2026-12-09/search_coverage_check/214527、results/2026-12-09/search_coverage_check/225619、results/2026-12-10/search_coverage_check/001203、参照 ['results/2026-12-10/search_reference_check/013511']） | 完了 |
| 14:44:00 | [coupled_waveforms/](coupled_waveforms/)（最後の実行 144400） | 64 開始点の探索の代表解の再現波形の列挙（214527・225619・001203、best_loss・best_met、判定の 16 fold） | 完了 |
| 22:55:15 | [search_reference_fold_comparison/](search_reference_fold_comparison/)（最後の実行 225515） | 案 B main：参照（A3 + DE、16 fold）と 64 開始点の最良の fold ごとの比較（診断） | 完了 |
