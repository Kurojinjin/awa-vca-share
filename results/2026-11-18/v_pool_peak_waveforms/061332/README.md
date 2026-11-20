# Sobol の点の集合から選んだ点の、山をそろえた目標での LOCO 予測波形

- スクリプト：`v_pool_peak_waveforms.py`。元の解析：`results/2026-11-18/v_pool_peak_collect/051139`（REPORT.md）。
- 選んだ点（構造ごと、A_end、各点の β*）：`best_jn` は J_N が最小の点、`max_peak6` は 10⁻⁶ の予測の山が最大の点。一覧は `chosen_points.csv`。
- 予測を作り直し、seed 平均の濃度ごとの N0 を `points_table.csv` と照合した（相対差 1e-10 以内、10 点すべて一致）。
- 図 1：列＝構造、行＝外した濃度。図 2：濃度別の構造間比較。図 3：点ごとの予測と残差。`_shared_y` は縦軸を全濃度で共通にした版。
- 段階 A の代表候補での同じ図は `results/2026-11-18/v_aligned_target_waveforms/010648/`。
