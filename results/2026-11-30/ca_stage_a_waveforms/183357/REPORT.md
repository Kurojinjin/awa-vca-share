# 段階 A の再現波形（採点の後の探索的な記述。判定・分類には使わない）

- 凍結：`results/2026-11-30/ca_stage_a/045928`（台帳 `7056b8d8e9d0636fae1aa7471f184c0f9df3f5951cc855322f56bf3c9efdcf13` を照合してから外側評価の Ca を読んだ）。採点：`results/2026-11-30/ca_stage_a/180613`（scores.csv は図 2 の fold の選択だけに使った）。
- 新しい当てはめ・再採点・分類の再計算・β の格子の拡張・候補や腕の追加はしていない。特徴の表（山の高さ・時刻・持続・減衰）は出していない。
- 予測の非有限 0、観測の非有限 0。図 1・4 の観測は 64 記録（{'-9': 8, '-8': 16, '-7': 16, '-6': 8, '-5': 16}）。

## 図（キャプションは英語）
- `concentration_waveforms.png`：Row: main. Arm: A. Predictions: 20 outer folds (5 split sets x 4 folds), frozen run 045928; line = median, band = 10-90th percentile across folds. Observed: concentration means of the held-out records pooled over the 4 folds of one split set (each record held out once per set; 64 records; 10^-9: 8, 10^-8: 16, 10^-7: 16, 10^-6: 8, 10^-5: 16); band = SE across records. Scale: Ca in %ΔF/F0, the same observation and prediction arrays that enter J_Ca, before division by the frozen per-concentration denominator d_c (J_Ca = mean over concentrations of MSE over frames 200-599 / d_c^2). Shaded: stimulus (10-20 s). Frames 0-199 (0-10 s) are outside the scoring window; model predictions (direct, gated, linear, exp) are 0 there by construction, the train mean is not.
- `individual_folds.png`：Row: main. Arm: A. Folds chosen by a rule fixed before plotting: fold 1-1, delta J closest to the 20-fold median, largest and smallest delta J (delta J = J_direct - J_gated from the scoring run 180613). Observed: the 16 held-out records of that fold (mean ± SE across records; records per concentration: 10^-9: 2, 10^-8: 4, 10^-7: 4, 10^-6: 2, 10^-5: 4). Scale: Ca in %ΔF/F0, the same observation and prediction arrays that enter J_Ca, before division by the frozen per-concentration denominator d_c (J_Ca = mean over concentrations of MSE over frames 200-599 / d_c^2). Shaded: stimulus (10-20 s). Frames 0-199 (0-10 s) are outside the scoring window; model predictions (direct, gated, linear, exp) are 0 there by construction, the train mean is not.
- `prediction_minus_observation.png`：Row: main. Arm: A. 20 outer folds; each fold uses its own 16 held-out records as the observation. Top: prediction - observation. Bottom: |gated - observation| - |direct - observation|. Scale: Ca in %ΔF/F0, the same observation and prediction arrays that enter J_Ca, before division by the frozen per-concentration denominator d_c (J_Ca = mean over concentrations of MSE over frames 200-599 / d_c^2). Shaded: stimulus (10-20 s). Frames 0-199 (0-10 s) are outside the scoring window; model predictions (direct, gated, linear, exp) are 0 there by construction, the train mean is not.
- `arm_comparison.png`：Row: main. Arms A, B, C, D1, D2 (direct uses each arm's own upstream state). Lines = median across 20 folds. Bottom: diagnostic arm obs_mean (observed V, concentration-wise mean) with gated (median, 10-90%), direct of arm A for reference. Observed: concentration means of the held-out records pooled over the 4 folds of one split set (each record held out once per set; 64 records; 10^-9: 8, 10^-8: 16, 10^-7: 16, 10^-6: 8, 10^-5: 16); band = SE across records. Scale: Ca in %ΔF/F0, the same observation and prediction arrays that enter J_Ca, before division by the frozen per-concentration denominator d_c (J_Ca = mean over concentrations of MSE over frames 200-599 / d_c^2). Shaded: stimulus (10-20 s). Frames 0-199 (0-10 s) are outside the scoring window; model predictions (direct, gated, linear, exp) are 0 there by construction, the train mean is not.

全ての図の下部：Post-hoc exploratory description after scoring. Not used for judgment or classification.

## 図 2 の fold（事前の規則）
| rule | split_set | outer_fold | delta_j | median_delta_j |
|---|---|---|---|---|
| fold 1-1 | 1 | 1 | -0.322 | -0.230 |
| closest to median | 2 | 4 | -0.231 | -0.230 |
| largest delta J | 3 | 2 | 0.131 | -0.230 |
| smallest delta J | 1 | 4 | -0.713 | -0.230 |
