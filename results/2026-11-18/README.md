# 2026-11-18 の実行結果

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 00:46:50 | [v_aligned_target/](v_aligned_target/)（最後の実行 004650） | 山の時刻をそろえた目標での段階 A の代表候補の読み出しの解き直し（h 固定、β 選び直し、入れ替えの帰無 1,000 回） | 完了 |
| 01:06:48 | [v_aligned_target_waveforms/](v_aligned_target_waveforms/)（最後の実行 010648） | 山をそろえた目標での段階 A の代表候補の LOCO 予測波形の図（段階 A の図 1〜3 と同じ形、照合 400 件） | 完了 |
| 03:36:05 | [v_pool_peak/](v_pool_peak/)（最後の実行 033605） | 段階 A の current の Sobol の点の集合での、両目標の LOCO と山の量（新しい提案なし、選択用 seed 10） | 完了 |
| 05:11:39 | [v_pool_peak_collect/](v_pool_peak_collect/)（最後の実行 051139） | v_pool_peak の集約（results/2026-11-18/v_pool_peak/033605）：到達・選択・学習側の山・診断用 seed・範囲の端 | 完了 |
| 06:24:07 | [v_pool_peak_waveforms/](v_pool_peak_waveforms/)（最後の実行 062407） | Sobol の点の集合から山をそろえた目標で選んだ点（J_N 最小・10⁻⁶ の山が最大）の LOCO 予測波形の図 | 完了 |
