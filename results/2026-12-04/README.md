# 2026-12-04 の実行結果

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 01:49:27 | [coupled_judgment/](coupled_judgment/)（最後の実行 014927） | 結合モデルの本評価の判定の集計（results/2026-12-03/coupled_evaluation/231132、fold 20、seed 5） | 完了 |
| 10:00:38 | [null_comparison/](null_comparison/)（最後の実行 100038） | 学習平均との組比較と収束の有無による再集計（results/2026-12-03/coupled_evaluation/231132） | 完了 |
| 10:16:57 | [coupled_waveforms/](coupled_waveforms/)（最後の実行 101657） | 結合モデルの本評価の再現波形の列挙（results/2026-12-03/coupled_evaluation/231132、判定の 16 fold） | 完了 |
| 14:05:50 | [v_peak_alignment/](v_peak_alignment/)（最後の実行 140550） | Fig1D の V の刺激直後の山を記録ごとに見る（10⁻⁶ が平均波形で高く見える理由の記述） | 完了 |
| 14:11:29 | [v_drive_decomposition/](v_drive_decomposition/)（最後の実行 141129） | 結合モデルの V の駆動の 3 項の寄与（results/2026-12-03/coupled_evaluation/231132、判定の 16 fold） | 完了 |
| 14:16:06 | [fig5_coupled_search/](fig5_coupled_search/)（最後の実行 141606） | Fig5AB の N2 での結合モデルと比べる相手の探索：第 1 段（案 B、split_set 1、seed [20261211, 20261212, 20261213]） | 完了 |
| 15:33:03 | [fig5_coupled_evaluation/](fig5_coupled_evaluation/)（最後の実行 153303） | Fig5AB の N2 での結合モデルと比べる相手の本評価：第 2 段（案 B、5 点 × 20 fold × seed 5） | 完了 |
| 15:40:15 | [fig5_coupled_judgment/](fig5_coupled_judgment/)（最後の実行 154015） | Fig5AB の N2 での当てはめ直しの判定の集計（案 A results/2026-12-04/fig5_coupled_evaluation/152645、案 B results/2026-12-04/fig5_coupled_evaluation/153303、fold 20） | 完了 |
| 19:52:04 | [null_noise_comparison/](null_noise_comparison/)（最後の実行 195204） | 雑音を除いた帰無（差し引き・平滑化）での帰無比較のやり直し（Fig1D 231132、Fig5AB 152645・153303） | 完了 |
| 19:57:53 | [bound_summary/](bound_summary/)（最後の実行 195753） | 結合モデルの本評価の係数の境界への張り付きの一覧（Fig1D 231132、Fig5AB 152645・153303） | 完了 |
| 20:07:55 | [chi_zm_sensitivity/](chi_zm_sensitivity/)（最後の実行 200755） | χ_zm の上限を 1000 に広げた感度確認（main_r3・direct_r3、Fig1D 231132・Fig5AB 案 B 153303 と同じ点・fold・seed） | 完了 |
