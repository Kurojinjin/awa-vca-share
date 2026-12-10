# 2026-12-09 の実行結果

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 10:48:58 | [representative_rule_sensitivity/](representative_rule_sensitivity/)（最後の実行 104858） | 代表解の規則の感度（best_loss、Fig5AB 案 B、元 results/2026-12-04/fig5_coupled_evaluation/153303）：Fig5AB の N2 での結合モデルと比べる相手の本評価：第 2 段（案 B、5 点 × 20 fold × seed 5） | 完了 |
| 10:30:38 | [model_structure_figures_en/](model_structure_figures_en/)（最後の実行 103038） | 結合モデルと比べる相手の構造図の英語版（共有用・修論用） | 完了 |
| 10:30:58 | [model_architecture_ml/](model_architecture_ml/)（最後の実行 103058） | 結合モデルと比較モデルの構成図（機械学習の論文の作法、英語） | 完了 |
| 11:51:49 | [coupling_scale_check/](coupling_scale_check/)（最後の実行 115149） | 結合モデルの強さの係数のスケール（κ_q・γ_z が A_T でそろっていないこと）と、ブレーキの反転の上界を、保存済みの係数で確かめる | 完了 |
| 11:53:46 | [representative_rule_comparison/](representative_rule_comparison/)（最後の実行 115346） | 代表解の規則の感度：best_loss の本評価（results/2026-12-09/representative_rule_sensitivity/093744, results/2026-12-09/representative_rule_sensitivity/104235, results/2026-12-09/representative_rule_sensitivity/104858）に既存の判定を当て、元と 4 段で比べる | 完了 |
| 12:16:50 | [representative_rule_followup/](representative_rule_followup/)（最後の実行 121650） | 代表解の規則の感度への critic・外部レビューの指摘を、保存済みの結果で確かめる（入れ子の大小、入れ替わった仕事の ΔJ、δ_P の交差確認、外側の探索の食い違い） | 完了 |
| 22:56:19 | [search_coverage_check/](search_coverage_check/)（最後の実行 225619） | 探し方の確認：開始点 64（Fig5AB 案 A、判定の 16 fold × seed 5 × 5 モデル、元 results/2026-12-09/representative_rule_sensitivity/104235） | 完了 |
