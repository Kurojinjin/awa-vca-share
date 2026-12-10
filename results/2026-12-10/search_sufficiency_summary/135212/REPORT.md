# 探し方の十分性の集計

- 計画：docs/search_coverage_check_plan.md 第 3 版。読みは計画に固定した基準で機械的に出した。解釈は書かない。
- 入力：Fig1D results/2026-12-09/search_coverage_check/214527、案 A results/2026-12-09/search_coverage_check/225619、案 B results/2026-12-10/search_coverage_check/001203、参照 ['results/2026-12-10/search_reference_check/013511']。結果：results/2026-12-10/search_sufficiency_summary/135212。コードの sha256 は config.json。
- 4 開始点の指標は 64 開始点の実行の先頭 4 終点から作った。判定の 4 通りの ①② は既存の結果（元の判定、115346）、③④ は既存の判定のスクリプトを 64 開始点の本評価に当てた。
- 読みの閾値：改善した仕事の割合 5 %・25 %、32 → 64 の g ≥ 1 % が 5 % 超で未飽和、k ≥ 3 が 75 % 以上、入れ子の破れ・参照の負けは相対 1 % 以上。k = 1 の仕事の割合の閾値は計画に無いので、割合だけを並べた。
- 10⁻⁹ の関門（③④）：元の基準は 20 fold 中 18 以上（90 %）。64 開始点の実行は判定の 16 fold だけなので、90 % 以上を満たす最小の整数 15 以上で合格とした（逸脱の修正、2026-12-10。120221 は 18 のままで全モデルが不合格になり、最終の判定の表の ③④ が使えなかった）。①② は元の 20 fold・18 以上のまま。

# fig1d

## g と読み（改善した仕事 = g ≥ 1 %。5 %・25 % の閾値）

| model | n_jobs | n_improved | fraction_improved | gain_median | gain_q90 | gain_max | reading |
|---|---|---|---|---|---|---|---|
| direct | 80 | 1 | 0.0125 | 1.412e-12 | 1.549e-09 | 0.2332 | 4 開始点でほぼ足りている |
| g5 | 80 | 0 | 0 | 2.599e-12 | 2.187e-10 | 0.0001213 | 4 開始点でほぼ足りている |
| kq_zero | 80 | 0 | 0 | 1.419e-15 | 1.64e-14 | 4.691e-13 | 4 開始点でほぼ足りている |
| main | 80 | 0 | 0 | 9.437e-13 | 2.024e-09 | 4.547e-07 | 4 開始点でほぼ足りている |
| oneway | 80 | 0 | 0 | 2.072e-15 | 1.979e-14 | 2.007e-13 | 4 開始点でほぼ足りている |

## split_set ごとの内訳（g ≥ 1 % の割合）

| model | split_set | n_jobs | n_improved | fraction |
|---|---|---|---|---|
| direct | 2 | 20 | 0 | 0 |
| direct | 3 | 20 | 0 | 0 |
| direct | 4 | 20 | 0 | 0 |
| direct | 5 | 20 | 1 | 0.05 |
| g5 | 2 | 20 | 0 | 0 |
| g5 | 3 | 20 | 0 | 0 |
| g5 | 4 | 20 | 0 | 0 |
| g5 | 5 | 20 | 0 | 0 |
| kq_zero | 2 | 20 | 0 | 0 |
| kq_zero | 3 | 20 | 0 | 0 |
| kq_zero | 4 | 20 | 0 | 0 |
| kq_zero | 5 | 20 | 0 | 0 |
| main | 2 | 20 | 0 | 0 |
| main | 3 | 20 | 0 | 0 |
| main | 4 | 20 | 0 | 0 |
| main | 5 | 20 | 0 | 0 |
| oneway | 2 | 20 | 0 | 0 |
| oneway | 3 | 20 | 0 | 0 |
| oneway | 4 | 20 | 0 | 0 |
| oneway | 5 | 20 | 0 | 0 |

## 飽和の曲線（k → 64 の g_k）

| model | k | gain_median | fraction_ge_1pct | unsaturated |
|---|---|---|---|---|
| direct | 4 | 1.412e-12 | 0.0125 | False |
| direct | 8 | 2.024e-13 | 0.0125 | False |
| direct | 16 | 6.281e-15 | 0.0125 | False |
| direct | 32 | 0 | 0.0125 | False |
| g5 | 4 | 2.599e-12 | 0 | False |
| g5 | 8 | 1.162e-12 | 0 | False |
| g5 | 16 | 2.024e-13 | 0 | False |
| g5 | 32 | 3.093e-15 | 0 | False |
| kq_zero | 4 | 1.419e-15 | 0 | False |
| kq_zero | 8 | 6.241e-16 | 0 | False |
| kq_zero | 16 | 3.133e-16 | 0 | False |
| kq_zero | 32 | 0 | 0 | False |
| main | 4 | 9.437e-13 | 0 | False |
| main | 8 | 7.504e-14 | 0 | False |
| main | 16 | 5.577e-15 | 0 | False |
| main | 32 | 0 | 0 | False |
| oneway | 4 | 2.072e-15 | 0 | False |
| oneway | 8 | 1.053e-15 | 0 | False |
| oneway | 16 | 3.107e-16 | 0 | False |
| oneway | 32 | 0 | 0 | False |

## k（最良と相対 1 % 以内の終点の数）と境界の別集計

| model | n_jobs | k_median | fraction_k_ge3 | k_ok | n_not_stuck | fraction_k_ge3_not_stuck | fraction_k_eq1 | fraction_best_stuck | ref_miss_4_median | ref_miss_64_median |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | 80 | 61 | 0.9875 | True | 0 | nan | 0.0125 | 1 | 4.828e-06 | 8.714e-86 |
| g5 | 80 | 52.5 | 1 | True | 0 | nan | 0 | 1 | 0.001054 | 1.488e-47 |
| kq_zero | 80 | 50 | 1 | True | 0 | nan | 0 | 1 | 0.00229 | 5.711e-43 |
| main | 80 | 50 | 1 | True | 0 | nan | 0 | 1 | 0.00229 | 5.711e-43 |
| oneway | 80 | 50 | 1 | True | 0 | nan | 0 | 1 | 0.00229 | 5.711e-43 |

## 1 % 以内の終点の X の振れと判定の余裕（補助）

| model | x | range_median | range_max | margin | n_k_ge3 | n_range_over_margin |
|---|---|---|---|---|---|---|
| direct | j | 2.468e-07 | 0.0004702 | 0.005748 | 79 | 0 |
| direct | j_v | 9.018e-08 | 0.001734 | 0.007192 | 79 | 0 |
| direct | j_ca | 2.081e-07 | 0.001489 | 0.003654 | 79 | 0 |
| direct | peak | 2.866e-06 | 0.03394 | nan | 79 | nan |
| direct | post | 2.108e-07 | 0.0002664 | nan | 79 | nan |
| g5 | j | 5.581e-07 | 0.106 | 0.02375 | 80 | 1 |
| g5 | j_v | 3.058e-07 | 0.01306 | 0.01226 | 80 | 1 |
| g5 | j_ca | 3.757e-07 | 0.1028 | 0.03171 | 80 | 1 |
| g5 | peak | 6.8e-06 | 0.6765 | nan | 80 | nan |
| g5 | post | 5.501e-07 | 0.01838 | 0.01616 | 80 | 1 |
| kq_zero | j | 3.096e-08 | 2.224e-07 | 0.007733 | 80 | 0 |
| kq_zero | j_v | 2.311e-08 | 1.253e-07 | 0.007941 | 80 | 0 |
| kq_zero | j_ca | 3.553e-08 | 1.915e-07 | 0.00695 | 80 | 0 |
| kq_zero | peak | 1.339e-07 | 8.622e-07 | 0.2116 | 80 | 0 |
| kq_zero | post | 2.553e-08 | 2.363e-07 | nan | 80 | nan |
| main | j | 4.369e-07 | 3.894e-05 | 0.005748 | 80 | 0 |
| main | j_v | 2.147e-07 | 1.062e-05 | 0.00626 | 80 | 0 |
| main | j_ca | 6.811e-07 | 3.838e-05 | 0.003654 | 80 | 0 |
| main | peak | 1.093e-05 | 0.0007175 | 0.2116 | 80 | 0 |
| main | post | 2.888e-07 | 6.78e-05 | 0.01616 | 80 | 0 |
| oneway | j | 1.87e-08 | 1.979e-07 | 0.007519 | 80 | 0 |
| oneway | j_v | 7.221e-09 | 1.277e-07 | 0.00626 | 80 | 0 |
| oneway | j_ca | 1.476e-08 | 2.282e-07 | 0.009597 | 80 | 0 |
| oneway | peak | 4.27e-08 | 1.319e-06 | nan | 80 | nan |
| oneway | post | 2.04e-08 | 2.097e-07 | nan | 80 | nan |

## 収束の内訳（met の終点だけの g を含む）

| model | fraction_met | fraction_status0 | n_gain_met_undefined | n_improved_met | fraction_improved_met | gain_met_median | n_improved | improved_best_status0 | improved_best_met |
|---|---|---|---|---|---|---|---|---|---|
| direct | 0.3912 | 0.6088 | 40 | 1 | 0.025 | 6.654e-14 | 1 | 1 | 0 |
| g5 | 0.5883 | 0.4117 | 16 | 1 | 0.01562 | 1.331e-12 | 0 | 0 | 0 |
| kq_zero | 0.9447 | 0.05527 | 0 | 0 | 0 | 1.419e-15 | 0 | 0 | 0 |
| main | 0.4402 | 0.5598 | 18 | 9 | 0.1452 | 2.018e-14 | 0 | 0 | 0 |
| oneway | 0.8924 | 0.1076 | 3 | 0 | 0 | 1.689e-15 | 0 | 0 | 0 |

## 改善した仕事での評価側の X の差（64 − 4、best_loss）と判定の余裕との比（参考）

| model | x | n_improved | n_better | diff_median | margin | diff_over_margin |
|---|---|---|---|---|---|---|
| direct | j | 1 | 1 | -0.09569 | 0.005748 | -16.65 |
| direct | j_v | 1 | 1 | -0.08398 | 0.007192 | -11.68 |
| direct | j_ca | 1 | 1 | -0.01171 | 0.003654 | -3.205 |
| direct | peak | 1 | 1 | -1.74 | nan | nan |
| direct | post | 1 | 1 | -0.007196 | nan | nan |

## 入れ子（学習損失、best_loss）

| k | opponent | n_jobs | fraction_main_le | n_violation |
|---|---|---|---|---|
| 4 | oneway | 80 | 1 | 0 |
| 4 | kq_zero | 80 | 1 | 0 |
| 64 | oneway | 80 | 1 | 0 |
| 64 | kq_zero | 80 | 1 | 0 |

- 偏りの読み（main・g5・direct の割合が oneway・kq_zero より全部高いか）：False。未飽和（32 → 64 の g ≥ 1 % が 5 % 超）：[]。先頭 4 終点が元と合わない仕事：0 / 400。

# fig5_a

## g と読み（改善した仕事 = g ≥ 1 %。5 %・25 % の閾値）

| model | n_jobs | n_improved | fraction_improved | gain_median | gain_q90 | gain_max | reading |
|---|---|---|---|---|---|---|---|
| direct | 80 | 3 | 0.0375 | 9.532e-11 | 5.4e-05 | 0.0767 | 4 開始点でほぼ足りている |
| g5 | 80 | 4 | 0.05 | 4.642e-11 | 0.003636 | 0.02547 | 4 開始点でほぼ足りている |
| kq_zero | 80 | 0 | 0 | 3.618e-16 | 1.472e-14 | 4.809e-11 | 4 開始点でほぼ足りている |
| main | 80 | 1 | 0.0125 | 1.264e-13 | 7.755e-08 | 0.01062 | 4 開始点でほぼ足りている |
| oneway | 80 | 0 | 0 | 3.109e-15 | 6.231e-14 | 2.465e-12 | 4 開始点でほぼ足りている |

## split_set ごとの内訳（g ≥ 1 % の割合）

| model | split_set | n_jobs | n_improved | fraction |
|---|---|---|---|---|
| direct | 2 | 20 | 1 | 0.05 |
| direct | 3 | 20 | 0 | 0 |
| direct | 4 | 20 | 0 | 0 |
| direct | 5 | 20 | 2 | 0.1 |
| g5 | 2 | 20 | 0 | 0 |
| g5 | 3 | 20 | 1 | 0.05 |
| g5 | 4 | 20 | 2 | 0.1 |
| g5 | 5 | 20 | 1 | 0.05 |
| kq_zero | 2 | 20 | 0 | 0 |
| kq_zero | 3 | 20 | 0 | 0 |
| kq_zero | 4 | 20 | 0 | 0 |
| kq_zero | 5 | 20 | 0 | 0 |
| main | 2 | 20 | 0 | 0 |
| main | 3 | 20 | 0 | 0 |
| main | 4 | 20 | 1 | 0.05 |
| main | 5 | 20 | 0 | 0 |
| oneway | 2 | 20 | 0 | 0 |
| oneway | 3 | 20 | 0 | 0 |
| oneway | 4 | 20 | 0 | 0 |
| oneway | 5 | 20 | 0 | 0 |

## 飽和の曲線（k → 64 の g_k）

| model | k | gain_median | fraction_ge_1pct | unsaturated |
|---|---|---|---|---|
| direct | 4 | 9.532e-11 | 0.0375 | False |
| direct | 8 | 2.239e-11 | 0.0375 | False |
| direct | 16 | 1.228e-12 | 0.025 | False |
| direct | 32 | 9.531e-15 | 0 | False |
| g5 | 4 | 4.642e-11 | 0.05 | False |
| g5 | 8 | 3.368e-12 | 0.025 | False |
| g5 | 16 | 3.453e-13 | 0.025 | False |
| g5 | 32 | 0 | 0.0125 | False |
| kq_zero | 4 | 3.618e-16 | 0 | False |
| kq_zero | 8 | 2.427e-16 | 0 | False |
| kq_zero | 16 | 1.779e-16 | 0 | False |
| kq_zero | 32 | 0 | 0 | False |
| main | 4 | 1.264e-13 | 0.0125 | False |
| main | 8 | 3.983e-15 | 0.0125 | False |
| main | 16 | 5.783e-16 | 0 | False |
| main | 32 | 0 | 0 | False |
| oneway | 4 | 3.109e-15 | 0 | False |
| oneway | 8 | 4.626e-16 | 0 | False |
| oneway | 16 | 2.156e-16 | 0 | False |
| oneway | 32 | 0 | 0 | False |

## k（最良と相対 1 % 以内の終点の数）と境界の別集計

| model | n_jobs | k_median | fraction_k_ge3 | k_ok | n_not_stuck | fraction_k_ge3_not_stuck | fraction_k_eq1 | fraction_best_stuck | ref_miss_4_median | ref_miss_64_median |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | 80 | 42 | 0.975 | True | 0 | nan | 0.025 | 1 | 0.01396 | 2.087e-30 |
| g5 | 80 | 45 | 0.9625 | True | 0 | nan | 0.025 | 1 | 0.007768 | 1.757e-34 |
| kq_zero | 80 | 47 | 1 | True | 0 | nan | 0 | 1 | 0.004978 | 1.423e-37 |
| main | 80 | 46 | 1 | True | 0 | nan | 0 | 1 | 0.006257 | 5.52e-36 |
| oneway | 80 | 47 | 1 | True | 0 | nan | 0 | 1 | 0.004978 | 1.423e-37 |

## 1 % 以内の終点の X の振れと判定の余裕（補助）

| model | x | range_median | range_max | margin | n_k_ge3 | n_range_over_margin |
|---|---|---|---|---|---|---|
| direct | j | 2.065e-06 | 0.497 | 0.0363 | 78 | 3 |
| direct | j_v | 1.727e-06 | 0.3224 | 0.02536 | 78 | 3 |
| direct | j_ca | 7.738e-07 | 0.179 | 0.007006 | 78 | 3 |
| direct | peak | 1.962e-05 | 0.909 | nan | 78 | nan |
| direct | post | 6.172e-07 | 0.2985 | nan | 78 | nan |
| g5 | j | 4.438e-05 | 0.09987 | 0.01893 | 77 | 11 |
| g5 | j_v | 2.581e-05 | 0.1446 | 0.03133 | 77 | 7 |
| g5 | j_ca | 2.605e-05 | 0.1665 | 0.01032 | 77 | 12 |
| g5 | peak | 0.0003204 | 0.9872 | nan | 77 | nan |
| g5 | post | 5.114e-05 | 0.1572 | 0.04577 | 77 | 5 |
| kq_zero | j | 4.543e-08 | 0.3968 | 0.0163 | 80 | 12 |
| kq_zero | j_v | 2.529e-08 | 0.2984 | 0.02466 | 80 | 2 |
| kq_zero | j_ca | 2.658e-08 | 0.09847 | 0.003398 | 80 | 24 |
| kq_zero | peak | 8.143e-08 | 0.2249 | 0.07244 | 80 | 2 |
| kq_zero | post | 2.929e-08 | 0.3672 | nan | 80 | nan |
| main | j | 9.795e-08 | 0.05299 | 0.0163 | 80 | 3 |
| main | j_v | 6.193e-08 | 0.04523 | 0.02466 | 80 | 1 |
| main | j_ca | 6.147e-08 | 0.01779 | 0.003398 | 80 | 6 |
| main | peak | 5.597e-07 | 0.1776 | 0.07244 | 80 | 3 |
| main | post | 5.593e-08 | 0.08912 | 0.04577 | 80 | 1 |
| oneway | j | 9.258e-08 | 0.4093 | 0.02229 | 80 | 7 |
| oneway | j_v | 5.356e-08 | 0.3 | 0.02779 | 80 | 1 |
| oneway | j_ca | 5.153e-08 | 0.1094 | 0.003419 | 80 | 24 |
| oneway | peak | 1.753e-07 | 0.226 | nan | 80 | nan |
| oneway | post | 7.313e-08 | 0.4157 | nan | 80 | nan |

## 収束の内訳（met の終点だけの g を含む）

| model | fraction_met | fraction_status0 | n_gain_met_undefined | n_improved_met | fraction_improved_met | gain_met_median | n_improved | improved_best_status0 | improved_best_met |
|---|---|---|---|---|---|---|---|---|---|
| direct | 0.1801 | 0.8199 | 52 | 2 | 0.07143 | 1.073e-13 | 3 | 1 | 2 |
| g5 | 0.473 | 0.527 | 17 | 8 | 0.127 | 6.167e-13 | 4 | 3 | 1 |
| kq_zero | 0.7045 | 0.2955 | 10 | 0 | 0 | 3.6e-16 | 0 | 0 | 0 |
| main | 0.5059 | 0.4941 | 21 | 3 | 0.05085 | 1.21e-14 | 1 | 0 | 1 |
| oneway | 0.6902 | 0.3098 | 8 | 2 | 0.02778 | 3.933e-15 | 0 | 0 | 0 |

## 改善した仕事での評価側の X の差（64 − 4、best_loss）と判定の余裕との比（参考）

| model | x | n_improved | n_better | diff_median | margin | diff_over_margin |
|---|---|---|---|---|---|---|
| direct | j | 3 | 1 | 0.4904 | 0.0363 | 13.51 |
| direct | j_v | 3 | 0 | 0.3149 | 0.02536 | 12.42 |
| direct | j_ca | 3 | 1 | 0.1755 | 0.007006 | 25.06 |
| direct | peak | 3 | 0 | 1.176 | nan | nan |
| direct | post | 3 | 1 | 0.2708 | nan | nan |
| g5 | j | 4 | 2 | 0.0003138 | 0.01893 | 0.01658 |
| g5 | j_v | 4 | 2 | 0.001202 | 0.03133 | 0.03835 |
| g5 | j_ca | 4 | 1 | 0.007378 | 0.01032 | 0.7152 |
| g5 | peak | 4 | 3 | -0.1679 | nan | nan |
| g5 | post | 4 | 2 | -0.009742 | 0.04577 | -0.2129 |
| main | j | 1 | 1 | -0.1298 | 0.0163 | -7.961 |
| main | j_v | 1 | 1 | -0.03255 | 0.02466 | -1.32 |
| main | j_ca | 1 | 1 | -0.09721 | 0.003398 | -28.61 |
| main | peak | 1 | 1 | -0.9214 | 0.07244 | -12.72 |
| main | post | 1 | 1 | -0.08807 | 0.04577 | -1.924 |

## 入れ子（学習損失、best_loss）

| k | opponent | n_jobs | fraction_main_le | n_violation |
|---|---|---|---|---|
| 4 | oneway | 80 | 1 | 0 |
| 4 | kq_zero | 80 | 1 | 0 |
| 64 | oneway | 80 | 1 | 0 |
| 64 | kq_zero | 80 | 1 | 0 |

- 偏りの読み（main・g5・direct の割合が oneway・kq_zero より全部高いか）：True。未飽和（32 → 64 の g ≥ 1 % が 5 % 超）：[]。先頭 4 終点が元と合わない仕事：0 / 400。

# fig5_b

## g と読み（改善した仕事 = g ≥ 1 %。5 %・25 % の閾値）

| model | n_jobs | n_improved | fraction_improved | gain_median | gain_q90 | gain_max | reading |
|---|---|---|---|---|---|---|---|
| direct | 80 | 4 | 0.05 | 1.996e-13 | 0.0004681 | 0.1731 | 4 開始点でほぼ足りている |
| g5 | 80 | 0 | 0 | 6.344e-14 | 3.647e-11 | 0.008633 | 4 開始点でほぼ足りている |
| kq_zero | 80 | 1 | 0.0125 | 1.289e-14 | 1.77e-13 | 0.04354 | 4 開始点でほぼ足りている |
| main | 80 | 11 | 0.1375 | 2.513e-13 | 0.01676 | 0.1154 | 一部の仕事で足りない |
| oneway | 80 | 0 | 0 | 3.33e-15 | 5.032e-14 | 0.0008653 | 4 開始点でほぼ足りている |

## split_set ごとの内訳（g ≥ 1 % の割合）

| model | split_set | n_jobs | n_improved | fraction |
|---|---|---|---|---|
| direct | 2 | 20 | 1 | 0.05 |
| direct | 3 | 20 | 1 | 0.05 |
| direct | 4 | 20 | 1 | 0.05 |
| direct | 5 | 20 | 1 | 0.05 |
| g5 | 2 | 20 | 0 | 0 |
| g5 | 3 | 20 | 0 | 0 |
| g5 | 4 | 20 | 0 | 0 |
| g5 | 5 | 20 | 0 | 0 |
| kq_zero | 2 | 20 | 0 | 0 |
| kq_zero | 3 | 20 | 0 | 0 |
| kq_zero | 4 | 20 | 1 | 0.05 |
| kq_zero | 5 | 20 | 0 | 0 |
| main | 2 | 20 | 0 | 0 |
| main | 3 | 20 | 4 | 0.2 |
| main | 4 | 20 | 3 | 0.15 |
| main | 5 | 20 | 4 | 0.2 |
| oneway | 2 | 20 | 0 | 0 |
| oneway | 3 | 20 | 0 | 0 |
| oneway | 4 | 20 | 0 | 0 |
| oneway | 5 | 20 | 0 | 0 |

## 飽和の曲線（k → 64 の g_k）

| model | k | gain_median | fraction_ge_1pct | unsaturated |
|---|---|---|---|---|
| direct | 4 | 1.996e-13 | 0.05 | False |
| direct | 8 | 1.519e-13 | 0.025 | False |
| direct | 16 | 1.031e-14 | 0.0125 | False |
| direct | 32 | 1.057e-16 | 0 | False |
| g5 | 4 | 6.344e-14 | 0 | False |
| g5 | 8 | 3.156e-14 | 0 | False |
| g5 | 16 | 1.019e-14 | 0 | False |
| g5 | 32 | 0 | 0 | False |
| kq_zero | 4 | 1.289e-14 | 0.0125 | False |
| kq_zero | 8 | 4.101e-15 | 0.0125 | False |
| kq_zero | 16 | 1.279e-15 | 0 | False |
| kq_zero | 32 | 0 | 0 | False |
| main | 4 | 2.513e-13 | 0.1375 | False |
| main | 8 | 7.45e-14 | 0.1 | False |
| main | 16 | 3.392e-14 | 0.075 | False |
| main | 32 | 1.069e-15 | 0.0375 | False |
| oneway | 4 | 3.33e-15 | 0 | False |
| oneway | 8 | 2.241e-15 | 0 | False |
| oneway | 16 | 4.781e-16 | 0 | False |
| oneway | 32 | 0 | 0 | False |

## k（最良と相対 1 % 以内の終点の数）と境界の別集計

| model | n_jobs | k_median | fraction_k_ge3 | k_ok | n_not_stuck | fraction_k_ge3_not_stuck | fraction_k_eq1 | fraction_best_stuck | ref_miss_4_median | ref_miss_64_median |
|---|---|---|---|---|---|---|---|---|---|---|
| direct | 80 | 48.5 | 0.9875 | True | 0 | nan | 0.0125 | 1 | 0.003462 | 1.493e-39 |
| g5 | 80 | 50 | 1 | True | 0 | nan | 0 | 1 | 0.00229 | 5.711e-43 |
| kq_zero | 80 | 49 | 0.9875 | True | 0 | nan | 0.0125 | 1 | 0.003017 | 4.724e-41 |
| main | 80 | 46.5 | 0.9125 | True | 2 | 0.5 | 0.075 | 0.975 | 0.005618 | 2.831e-36 |
| oneway | 80 | 47 | 1 | True | 0 | nan | 0 | 1 | 0.004978 | 1.423e-37 |

## 1 % 以内の終点の X の振れと判定の余裕（補助）

| model | x | range_median | range_max | margin | n_k_ge3 | n_range_over_margin |
|---|---|---|---|---|---|---|
| direct | j | 6.042e-07 | 0.04319 | 0.05603 | 79 | 0 |
| direct | j_v | 3.433e-07 | 0.02797 | 0.05295 | 79 | 0 |
| direct | j_ca | 2.933e-07 | 0.01574 | 0.009387 | 79 | 2 |
| direct | peak | 3.492e-06 | 0.1964 | nan | 79 | nan |
| direct | post | 5.936e-07 | 0.02066 | nan | 79 | nan |
| g5 | j | 2.617e-07 | 0.1438 | 0.0427 | 80 | 6 |
| g5 | j_v | 2.545e-07 | 0.1302 | 0.01267 | 80 | 7 |
| g5 | j_ca | 1.454e-07 | 0.0529 | 0.0111 | 80 | 6 |
| g5 | peak | 1.325e-06 | 0.6554 | nan | 80 | nan |
| g5 | post | 2.632e-07 | 0.1194 | 0.03755 | 80 | 4 |
| kq_zero | j | 4.005e-07 | 0.0461 | 0.1122 | 79 | 0 |
| kq_zero | j_v | 2.431e-07 | 0.03467 | 0.07277 | 79 | 0 |
| kq_zero | j_ca | 2.455e-07 | 0.02064 | 0.01801 | 79 | 4 |
| kq_zero | peak | 7.56e-07 | 0.0276 | 0.166 | 79 | 0 |
| kq_zero | post | 3.143e-07 | 0.03354 | nan | 79 | nan |
| main | j | 2.663e-07 | 0.02048 | 0.0427 | 73 | 0 |
| main | j_v | 1.793e-07 | 0.02337 | 0.01267 | 73 | 4 |
| main | j_ca | 1.91e-07 | 0.01663 | 0.009387 | 73 | 1 |
| main | peak | 2.478e-06 | 0.1276 | 0.166 | 73 | 0 |
| main | post | 1.912e-07 | 0.01275 | 0.03755 | 73 | 0 |
| oneway | j | 7.273e-08 | 0.2446 | 0.04942 | 80 | 3 |
| oneway | j_v | 3.928e-08 | 0.2213 | 0.03168 | 80 | 3 |
| oneway | j_ca | 4.323e-08 | 0.1097 | 0.02573 | 80 | 2 |
| oneway | peak | 2.243e-07 | 0.2032 | nan | 80 | nan |
| oneway | post | 5.389e-08 | 0.4421 | nan | 80 | nan |

## 収束の内訳（met の終点だけの g を含む）

| model | fraction_met | fraction_status0 | n_gain_met_undefined | n_improved_met | fraction_improved_met | gain_met_median | n_improved | improved_best_status0 | improved_best_met |
|---|---|---|---|---|---|---|---|---|---|
| direct | 0.4096 | 0.5904 | 32 | 2 | 0.04167 | 1.875e-14 | 4 | 1 | 3 |
| g5 | 0.7471 | 0.2529 | 4 | 2 | 0.02632 | 4.812e-14 | 0 | 0 | 0 |
| kq_zero | 0.9967 | 0.00332 | 0 | 1 | 0.0125 | 1.138e-14 | 1 | 0 | 1 |
| main | 0.4953 | 0.5047 | 24 | 5 | 0.08929 | 8.574e-14 | 11 | 6 | 5 |
| oneway | 0.8404 | 0.1596 | 4 | 0 | 0 | 3.079e-15 | 0 | 0 | 0 |

## 改善した仕事での評価側の X の差（64 − 4、best_loss）と判定の余裕との比（参考）

| model | x | n_improved | n_better | diff_median | margin | diff_over_margin |
|---|---|---|---|---|---|---|
| direct | j | 4 | 1 | 0.1912 | 0.05603 | 3.412 |
| direct | j_v | 4 | 1 | 0.1787 | 0.05295 | 3.375 |
| direct | j_ca | 4 | 1 | 0.0213 | 0.009387 | 2.269 |
| direct | peak | 4 | 1 | 0.6396 | nan | nan |
| direct | post | 4 | 1 | 0.3026 | nan | nan |
| kq_zero | j | 1 | 1 | -0.1276 | 0.1122 | -1.137 |
| kq_zero | j_v | 1 | 1 | -0.09568 | 0.07277 | -1.315 |
| kq_zero | j_ca | 1 | 1 | -0.03192 | 0.01801 | -1.773 |
| kq_zero | peak | 1 | 0 | 0.4551 | 0.166 | 2.741 |
| kq_zero | post | 1 | 1 | -0.04796 | nan | nan |
| main | j | 11 | 10 | -0.0602 | 0.0427 | -1.41 |
| main | j_v | 11 | 11 | -0.04375 | 0.01267 | -3.453 |
| main | j_ca | 11 | 9 | -0.02063 | 0.009387 | -2.197 |
| main | peak | 11 | 7 | -0.1793 | 0.166 | -1.08 |
| main | post | 11 | 9 | -0.02377 | 0.03755 | -0.633 |

## 入れ子（学習損失、best_loss）

| k | opponent | n_jobs | fraction_main_le | n_violation |
|---|---|---|---|---|
| 4 | oneway | 80 | 0.975 | 1 |
| 4 | kq_zero | 80 | 0.9875 | 0 |
| 64 | oneway | 80 | 0.9875 | 0 |
| 64 | kq_zero | 80 | 1 | 0 |

- 偏りの読み（main・g5・direct の割合が oneway・kq_zero より全部高いか）：False。未飽和（32 → 64 の g ≥ 1 % が 5 % 超）：[]。先頭 4 終点が元と合わない仕事：0 / 400。

# 参照・感度分析・判定

## 参照との差（問題ごと。参照 = A3・B・64 の学習損失最小、d = X(参照) − X(64)）

| model | split_set | outer_fold | seed | source | loss_64 | loss_a3 | loss_b | loss_ref | loss_gain | d_j | d_j_v | d_j_ca | d_peak | d_post | panel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 2 | 1 | 20261221 | A3 | 0.2482 | 0.2482 | 0.2482 | 0.2482 | 9.596e-11 | 5.184e-07 | -1.406e-07 | 6.59e-07 | 7.122e-06 | 1.377e-06 | fig1d |
| oneway | 2 | 1 | 20261221 | A3 | 0.3233 | 0.3233 | 0.3233 | 0.3233 | 8.415e-15 | -1.71e-10 | -1.847e-09 | 1.676e-09 | 1.284e-07 | 1.973e-08 | fig1d |
| kq_zero | 2 | 1 | 20261221 | A3 | 0.3075 | 0.3075 | 0.3075 | 0.3075 | 1.986e-15 | -1.556e-08 | -8.98e-09 | -6.579e-09 | 1.249e-07 | 2.067e-09 | fig1d |
| g5 | 2 | 1 | 20261221 | A3 | 0.276 | 0.276 | 0.2839 | 0.276 | 1.295e-11 | 4.145e-07 | 1.218e-07 | 2.927e-07 | -2.186e-06 | 5.991e-07 | fig1d |
| direct | 2 | 1 | 20261221 | A3 | 0.1884 | 0.1884 | 0.1884 | 0.1884 | 9.406e-13 | 2.118e-08 | -9.767e-09 | 3.095e-08 | 6.469e-07 | 7.741e-08 | fig1d |
| main | 3 | 1 | 20261221 | A3 | 0.2148 | 0.2148 | 0.2148 | 0.2148 | 1.093e-12 | -7.681e-09 | 3.306e-08 | -4.074e-08 | 8.057e-07 | 2.506e-09 | fig1d |
| oneway | 3 | 1 | 20261221 | A3 | 0.2691 | 0.2691 | 0.2691 | 0.2691 | 8.25e-16 | -2.676e-09 | 9.223e-11 | -2.769e-09 | -8.7e-10 | 4.376e-10 | fig1d |
| kq_zero | 3 | 1 | 20261221 | coverage_64 | 0.2643 | 0.2643 | 0.2643 | 0.2643 | 0 | 0 | 0 | 0 | 0 | 0 | fig1d |
| g5 | 3 | 1 | 20261221 | coverage_64 | 0.2394 | 0.2394 | 0.2394 | 0.2394 | 0 | 0 | 0 | 0 | 0 | 0 | fig1d |
| direct | 3 | 1 | 20261221 | A3 | 0.1893 | 0.1893 | 0.1893 | 0.1893 | 4.839e-15 | 6.853e-10 | 6.461e-10 | 3.925e-11 | 2.269e-08 | -1.197e-09 | fig1d |
| main | 4 | 1 | 20261221 | A3 | 0.2769 | 0.2769 | 0.2769 | 0.2769 | 6.938e-12 | -1.841e-07 | -4.529e-08 | -1.388e-07 | 2.986e-06 | 9.396e-07 | fig1d |
| oneway | 4 | 1 | 20261221 | A3 | 0.3578 | 0.3578 | 0.3578 | 0.3578 | 1.567e-14 | -4.494e-10 | -1.25e-09 | 8.008e-10 | -4.855e-09 | -3.208e-08 | fig1d |
| kq_zero | 4 | 1 | 20261221 | coverage_64 | 0.3504 | 0.3504 | 0.3504 | 0.3504 | 0 | 0 | 0 | 0 | 0 | 0 | fig1d |
| g5 | 4 | 1 | 20261221 | coverage_64 | 0.3037 | 0.3037 | 0.3037 | 0.3037 | 0 | 0 | 0 | 0 | 0 | 0 | fig1d |
| direct | 4 | 1 | 20261221 | A3 | 0.2138 | 0.2138 | 0.2138 | 0.2138 | 2.066e-09 | -2.078e-06 | -2.576e-07 | -1.821e-06 | 4.829e-05 | 5.713e-07 | fig1d |
| main | 5 | 1 | 20261221 | A3 | 0.2716 | 0.2716 | 0.2716 | 0.2716 | 3.645e-13 | 1.021e-08 | -1.214e-08 | 2.235e-08 | 8.19e-07 | -1.453e-08 | fig1d |
| oneway | 5 | 1 | 20261221 | A3 | 0.34 | 0.34 | 0.34 | 0.34 | 3.918e-14 | -8.888e-09 | -6.908e-09 | -1.98e-09 | -5.359e-08 | 4.648e-09 | fig1d |
| kq_zero | 5 | 1 | 20261221 | A3 | 0.3252 | 0.3252 | 0.3252 | 0.3252 | 8.022e-15 | 8.35e-10 | 9.911e-09 | -9.076e-09 | 2.765e-08 | 6.459e-09 | fig1d |
| g5 | 5 | 1 | 20261221 | A3 | 0.3025 | 0.3021 | 0.3021 | 0.3021 | 0.001267 | 0.02743 | 0.006783 | 0.02065 | 0.06867 | -0.01352 | fig1d |
| direct | 5 | 1 | 20261221 | A3 | 0.2017 | 0.2017 | 0.2017 | 0.2017 | 5.647e-13 | -5.999e-08 | -2.115e-08 | -3.884e-08 | 1.641e-06 | -1.504e-08 | fig1d |
| main | 2 | 1 | 20261221 | coverage_64 | 0.582 | 0.582 | 0.582 | 0.582 | 0 | 0 | 0 | 0 | 0 | 0 | fig5_b |
| oneway | 2 | 1 | 20261221 | A3 | 0.6762 | 0.6762 | 0.6762 | 0.6762 | 1.2e-13 | -2.323e-07 | 1.505e-08 | -2.474e-07 | 6.251e-08 | -2.227e-07 | fig5_b |
| kq_zero | 2 | 1 | 20261221 | A3 | 0.6996 | 0.6996 | 0.6996 | 0.6996 | 1.428e-15 | 9.113e-09 | 5.063e-09 | 4.05e-09 | -1.725e-08 | 2.669e-08 | fig5_b |
| g5 | 2 | 1 | 20261221 | coverage_64 | 0.6015 | 0.6015 | 0.6015 | 0.6015 | 0 | 0 | 0 | 0 | 0 | 0 | fig5_b |
| direct | 2 | 1 | 20261221 | A3 | 0.556 | 0.556 | 0.556 | 0.556 | 3.911e-10 | 2.003e-05 | 1.859e-05 | 1.436e-06 | -5.487e-05 | 4.75e-06 | fig5_b |
| main | 3 | 1 | 20261221 | A3 | 0.5353 | 0.5353 | 0.5353 | 0.5353 | 2.075e-10 | -7.117e-06 | -3.536e-06 | -3.581e-06 | 6.852e-05 | -9.476e-06 | fig5_b |
| oneway | 3 | 1 | 20261221 | A3 | 0.6208 | 0.6208 | 0.6208 | 0.6208 | 1.052e-13 | 3.201e-08 | -2.724e-08 | 5.925e-08 | 1.071e-07 | 3.171e-08 | fig5_b |
| kq_zero | 3 | 1 | 20261221 | coverage_64 | 0.6485 | 0.6485 | 0.6485 | 0.6485 | 0 | 0 | 0 | 0 | 0 | 0 | fig5_b |
| g5 | 3 | 1 | 20261221 | A3 | 0.5512 | 0.5512 | 0.5573 | 0.5512 | 2.934e-09 | -1.141e-05 | -4.555e-06 | -6.857e-06 | 0.0001282 | -2.123e-05 | fig5_b |
| direct | 3 | 1 | 20261221 | B | 0.5068 | 0.5068 | 0.5068 | 0.5068 | 7.894e-06 | 0.001015 | 0.0008692 | 0.0001459 | 0.003714 | 0.0004453 | fig5_b |
| main | 4 | 1 | 20261221 | A3 | 0.5729 | 0.5448 | 0.545 | 0.5448 | 0.04904 | -0.06829 | -0.07026 | 0.001972 | 0.6028 | 0.01629 | fig5_b |
| oneway | 4 | 1 | 20261221 | A3 | 0.6477 | 0.6477 | 0.6477 | 0.6477 | 7.062e-14 | -9.197e-08 | -1.056e-07 | 1.368e-08 | -9.299e-09 | -2.605e-08 | fig5_b |
| kq_zero | 4 | 1 | 20261221 | A3 | 0.7004 | 0.7004 | 0.7004 | 0.7004 | 1.744e-15 | 4.284e-09 | 2.428e-09 | 1.857e-09 | -8.726e-09 | 7.935e-09 | fig5_b |
| g5 | 4 | 1 | 20261221 | coverage_64 | 0.5056 | 0.5056 | 0.5056 | 0.5056 | 0 | 0 | 0 | 0 | 0 | 0 | fig5_b |
| direct | 4 | 1 | 20261221 | A3 | 0.5422 | 0.5353 | 0.5353 | 0.5353 | 0.01278 | -0.03362 | -0.03533 | 0.001708 | 0.1581 | 0.01808 | fig5_b |
| main | 5 | 1 | 20261221 | B | 0.4497 | 0.4497 | 0.4497 | 0.4497 | 1.317e-11 | 1.422e-08 | 1.881e-08 | -4.589e-09 | 2.404e-06 | -1.512e-09 | fig5_b |
| oneway | 5 | 1 | 20261221 | A3 | 0.5121 | 0.5121 | 0.5121 | 0.5121 | 6.504e-16 | 1.919e-09 | 2.927e-09 | -1.008e-09 | 8.06e-08 | -1.131e-08 | fig5_b |
| kq_zero | 5 | 1 | 20261221 | coverage_64 | 0.5651 | 0.5651 | 0.5651 | 0.5651 | 0 | 0 | 0 | 0 | 0 | 0 | fig5_b |
| g5 | 5 | 1 | 20261221 | A3 | 0.4339 | 0.4339 | 0.4339 | 0.4339 | 1.157e-12 | 2.881e-07 | 4.72e-07 | -1.839e-07 | 2.2e-06 | 5.085e-08 | fig5_b |
| direct | 5 | 1 | 20261221 | A3 | 0.444 | 0.444 | 0.444 | 0.444 | 2.503e-11 | 1.822e-07 | -1.809e-07 | 3.63e-07 | 1.487e-05 | -1.646e-06 | fig5_b |

## そのモデルを良くする向きの d の大きさ（最大・中央値）

| model | x | n_problems | max_shift | median_shift | panel |
|---|---|---|---|---|---|
| main | j | 4 | 1.841e-07 | 0 | fig1d |
| main | j_v | 4 | 1.406e-07 | 2.872e-08 | fig1d |
| main | j_ca | 4 | 1.388e-07 | 9.193e-09 | fig1d |
| main | peak | 4 | 0 | 0 | fig1d |
| main | post | 4 | 1.453e-08 | 0 | fig1d |
| oneway | j | 4 | 8.888e-09 | 1.563e-09 | fig1d |
| oneway | j_v | 4 | 6.908e-09 | 1.549e-09 | fig1d |
| oneway | j_ca | 4 | 2.769e-09 | 5.896e-10 | fig1d |
| oneway | peak | 4 | 5.359e-08 | 2.862e-09 | fig1d |
| oneway | post | 4 | 3.208e-08 | 0 | fig1d |
| kq_zero | j | 4 | 1.556e-08 | 0 | fig1d |
| kq_zero | j_v | 4 | 8.98e-09 | 0 | fig1d |
| kq_zero | j_ca | 4 | 9.076e-09 | 3.289e-09 | fig1d |
| kq_zero | peak | 4 | 0 | 0 | fig1d |
| kq_zero | post | 4 | 0 | 0 | fig1d |
| g5 | j | 4 | 0 | 0 | fig1d |
| g5 | j_v | 4 | 0 | 0 | fig1d |
| g5 | j_ca | 4 | 0 | 0 | fig1d |
| g5 | peak | 4 | 2.186e-06 | 0 | fig1d |
| g5 | post | 4 | 0.01352 | 0 | fig1d |
| direct | j | 4 | 2.078e-06 | 2.965e-08 | fig1d |
| direct | j_v | 4 | 2.576e-07 | 1.546e-08 | fig1d |
| direct | j_ca | 4 | 1.821e-06 | 1.94e-08 | fig1d |
| direct | peak | 4 | 0 | 0 | fig1d |
| direct | post | 4 | 1.504e-08 | 0 | fig1d |
| main | j | 4 | 0.06829 | 3.559e-06 | fig5_b |
| main | j_v | 4 | 0.07026 | 1.768e-06 | fig5_b |
| main | j_ca | 4 | 3.581e-06 | 2.294e-09 | fig5_b |
| main | peak | 4 | 0 | 0 | fig5_b |
| main | post | 4 | 9.476e-06 | 7.559e-10 | fig5_b |
| oneway | j | 4 | 2.323e-07 | 4.502e-08 | fig5_b |
| oneway | j_v | 4 | 1.056e-07 | 1.216e-08 | fig5_b |
| oneway | j_ca | 4 | 2.474e-07 | 0 | fig5_b |
| oneway | peak | 4 | 9.299e-09 | 0 | fig5_b |
| oneway | post | 4 | 2.227e-07 | 1.868e-08 | fig5_b |
| kq_zero | j | 4 | 0 | 0 | fig5_b |
| kq_zero | j_v | 4 | 0 | 0 | fig5_b |
| kq_zero | j_ca | 4 | 0 | 0 | fig5_b |
| kq_zero | peak | 4 | 1.725e-08 | 4.363e-09 | fig5_b |
| kq_zero | post | 4 | 0 | 0 | fig5_b |
| g5 | j | 4 | 1.141e-05 | 0 | fig5_b |
| g5 | j_v | 4 | 4.555e-06 | 0 | fig5_b |
| g5 | j_ca | 4 | 6.857e-06 | 9.195e-08 | fig5_b |
| g5 | peak | 4 | 0 | 0 | fig5_b |
| g5 | post | 4 | 2.123e-05 | 0 | fig5_b |
| direct | j | 4 | 0.03362 | 0 | fig5_b |
| direct | j_v | 4 | 0.03533 | 0 | fig5_b |
| direct | j_ca | 4 | 0 | 0 | fig5_b |
| direct | peak | 4 | 5.487e-05 | 0 | fig5_b |
| direct | post | 4 | 1.646e-06 | 0 | fig5_b |

## 感度分析（新だけ・相手だけ、最大・中央値で判定をやり直す）

| panel | rule | hypothesis | opponent | quantity | stat | shift_main | shift_opponent | base_label | main_only_label | opponent_only_label | changed_main_only | changed_opponent_only | delta_med_base | delta_med_main_only | delta_med_opponent_only | wins_base | wins_main_only | wins_opponent_only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fig1d | best_loss | H1 | oneway | J | max | 1.841e-07 | 8.888e-09 | 支持 | 支持 | 支持 | False | False | -0.08087 | -0.08087 | -0.08087 | 16 | 16 | 16 |
| fig1d | best_loss | H1 | oneway | J | median | 0 | 1.563e-09 | 支持 | 支持 | 支持 | False | False | -0.08087 | -0.08087 | -0.08087 | 16 | 16 | 16 |
| fig1d | best_loss | H1 | oneway | J_V | max | 1.406e-07 | 6.908e-09 | 支持 | 支持 | 支持 | False | False | -0.05543 | -0.05543 | -0.05543 | 16 | 16 | 16 |
| fig1d | best_loss | H1 | oneway | J_V | median | 2.872e-08 | 1.549e-09 | 支持 | 支持 | 支持 | False | False | -0.05543 | -0.05543 | -0.05543 | 16 | 16 | 16 |
| fig1d | best_loss | H1 | oneway | J_Ca | max | 1.388e-07 | 2.769e-09 | 支持 | 支持 | 支持 | False | False | -0.021 | -0.021 | -0.021 | 12 | 12 | 12 |
| fig1d | best_loss | H1 | oneway | J_Ca | median | 9.193e-09 | 5.896e-10 | 支持 | 支持 | 支持 | False | False | -0.021 | -0.021 | -0.021 | 12 | 12 | 12 |
| fig1d | best_loss | H2 | kq_zero | J | max | 1.841e-07 | 1.556e-08 | 支持 | 支持 | 支持 | False | False | -0.06857 | -0.06857 | -0.06857 | 13 | 13 | 13 |
| fig1d | best_loss | H2 | kq_zero | J | median | 0 | 0 | 支持 | 支持 | 支持 | False | False | -0.06857 | -0.06857 | -0.06857 | 13 | 13 | 13 |
| fig1d | best_loss | H2 | kq_zero | J_V | max | 1.406e-07 | 8.98e-09 | 支持 | 支持 | 支持 | False | False | -0.06677 | -0.06678 | -0.06677 | 16 | 16 | 16 |
| fig1d | best_loss | H2 | kq_zero | J_V | median | 2.872e-08 | 0 | 支持 | 支持 | 支持 | False | False | -0.06677 | -0.06678 | -0.06677 | 16 | 16 | 16 |
| fig1d | best_loss | H2 | kq_zero | J_Ca | max | 1.388e-07 | 9.076e-09 | 区別できない | 区別できない | 区別できない | False | False | 0.005514 | 0.005513 | 0.005514 | 5 | 5 | 5 |
| fig1d | best_loss | H2 | kq_zero | J_Ca | median | 9.193e-09 | 3.289e-09 | 区別できない | 区別できない | 区別できない | False | False | 0.005514 | 0.005514 | 0.005514 | 5 | 5 | 5 |
| fig1d | best_loss | H2 | kq_zero | peak | max | 0 | 0 | 支持 | 支持 | 支持 | False | False | -1.294 | -1.294 | -1.294 | 16 | 16 | 16 |
| fig1d | best_loss | H2 | kq_zero | peak | median | 0 | 0 | 支持 | 支持 | 支持 | False | False | -1.294 | -1.294 | -1.294 | 16 | 16 | 16 |
| fig1d | best_loss | H5 | g5 | J | max | 1.841e-07 | 0 | 支持 | 支持 | 支持 | False | False | -0.0386 | -0.0386 | -0.0386 | 13 | 13 | 13 |
| fig1d | best_loss | H5 | g5 | J | median | 0 | 0 | 支持 | 支持 | 支持 | False | False | -0.0386 | -0.0386 | -0.0386 | 13 | 13 | 13 |
| fig1d | best_loss | H5 | g5 | J_V | max | 1.406e-07 | 0 | 支持 | 支持 | 支持 | False | False | -0.02314 | -0.02314 | -0.02314 | 13 | 13 | 13 |
| fig1d | best_loss | H5 | g5 | J_V | median | 2.872e-08 | 0 | 支持 | 支持 | 支持 | False | False | -0.02314 | -0.02314 | -0.02314 | 13 | 13 | 13 |
| fig1d | best_loss | H5 | g5 | J_Ca | max | 1.388e-07 | 0 | 保留 | 保留 | 保留 | False | False | -0.02705 | -0.02705 | -0.02705 | 12 | 12 | 12 |
| fig1d | best_loss | H5 | g5 | J_Ca | median | 9.193e-09 | 0 | 保留 | 保留 | 保留 | False | False | -0.02705 | -0.02705 | -0.02705 | 12 | 12 | 12 |
| fig1d | best_loss | H5 | g5 | post | max | 1.453e-08 | 0.01352 | 保留 | 保留 | 区別できない | False | True | -0.0168 | -0.0168 | -0.003283 | 11 | 11 | 8 |
| fig1d | best_loss | H5 | g5 | post | median | 0 | 0 | 保留 | 保留 | 保留 | False | False | -0.0168 | -0.0168 | -0.0168 | 11 | 11 | 11 |
| fig1d | best_loss | upstream | direct | J | max | 1.841e-07 | 2.078e-06 | 悪い | 悪い | 悪い | False | False | 0.04289 | 0.04289 | 0.04289 | 3 | 3 | 3 |
| fig1d | best_loss | upstream | direct | J | median | 0 | 2.965e-08 | 悪い | 悪い | 悪い | False | False | 0.04289 | 0.04289 | 0.04289 | 3 | 3 | 3 |
| fig1d | best_loss | upstream | direct | J_V | max | 1.406e-07 | 2.576e-07 | 区別できない | 区別できない | 区別できない | False | False | 0.003176 | 0.003175 | 0.003176 | 6 | 6 | 6 |
| fig1d | best_loss | upstream | direct | J_V | median | 2.872e-08 | 1.546e-08 | 区別できない | 区別できない | 区別できない | False | False | 0.003176 | 0.003176 | 0.003176 | 6 | 6 | 6 |
| fig1d | best_loss | upstream | direct | J_Ca | max | 1.388e-07 | 1.821e-06 | 区別できない | 区別できない | 区別できない | False | False | 0.04353 | 0.04353 | 0.04353 | 5 | 5 | 5 |
| fig1d | best_loss | upstream | direct | J_Ca | median | 9.193e-09 | 1.94e-08 | 区別できない | 区別できない | 区別できない | False | False | 0.04353 | 0.04353 | 0.04353 | 5 | 5 | 5 |
| fig1d | best_met | H1 | oneway | J | max | 1.841e-07 | 8.888e-09 | 保留 | 保留 | 保留 | False | False | -0.01917 | -0.01917 | -0.01917 | 9 | 9 | 9 |
| fig1d | best_met | H1 | oneway | J | median | 0 | 1.563e-09 | 保留 | 保留 | 保留 | False | False | -0.01917 | -0.01917 | -0.01917 | 9 | 9 | 9 |
| fig1d | best_met | H1 | oneway | J_V | max | 1.406e-07 | 6.908e-09 | 支持 | 支持 | 支持 | False | False | -0.02154 | -0.02154 | -0.02154 | 13 | 13 | 13 |
| fig1d | best_met | H1 | oneway | J_V | median | 2.872e-08 | 1.549e-09 | 支持 | 支持 | 支持 | False | False | -0.02154 | -0.02154 | -0.02154 | 13 | 13 | 13 |
| fig1d | best_met | H1 | oneway | J_Ca | max | 1.388e-07 | 2.769e-09 | 区別できない | 区別できない | 区別できない | False | False | -0.005834 | -0.005834 | -0.005834 | 9 | 9 | 9 |
| fig1d | best_met | H1 | oneway | J_Ca | median | 9.193e-09 | 5.896e-10 | 区別できない | 区別できない | 区別できない | False | False | -0.005834 | -0.005834 | -0.005834 | 9 | 9 | 9 |
| fig1d | best_met | H2 | kq_zero | J | max | 1.841e-07 | 1.556e-08 | 保留 | 保留 | 保留 | False | False | 0.0001387 | 0.0001385 | 0.0001387 | 8 | 8 | 8 |
| fig1d | best_met | H2 | kq_zero | J | median | 0 | 0 | 保留 | 保留 | 保留 | False | False | 0.0001387 | 0.0001387 | 0.0001387 | 8 | 8 | 8 |
| fig1d | best_met | H2 | kq_zero | J_V | max | 1.406e-07 | 8.98e-09 | 支持 | 支持 | 支持 | False | False | -0.03671 | -0.03671 | -0.03671 | 12 | 12 | 12 |
| fig1d | best_met | H2 | kq_zero | J_V | median | 2.872e-08 | 0 | 支持 | 支持 | 支持 | False | False | -0.03671 | -0.03671 | -0.03671 | 12 | 12 | 12 |
| fig1d | best_met | H2 | kq_zero | J_Ca | max | 1.388e-07 | 9.076e-09 | 悪い | 悪い | 悪い | False | False | 0.02214 | 0.02214 | 0.02214 | 2 | 2 | 2 |
| fig1d | best_met | H2 | kq_zero | J_Ca | median | 9.193e-09 | 3.289e-09 | 悪い | 悪い | 悪い | False | False | 0.02214 | 0.02214 | 0.02214 | 2 | 2 | 2 |
| fig1d | best_met | H2 | kq_zero | peak | max | 0 | 0 | 保留 | 保留 | 保留 | False | False | -0.2954 | -0.2954 | -0.2954 | 11 | 11 | 11 |
| fig1d | best_met | H2 | kq_zero | peak | median | 0 | 0 | 保留 | 保留 | 保留 | False | False | -0.2954 | -0.2954 | -0.2954 | 11 | 11 | 11 |
| fig1d | best_met | H5 | g5 | J | max | 1.841e-07 | 0 | 区別できない | 区別できない | 区別できない | False | False | -0.01457 | -0.01457 | -0.01457 | 8 | 8 | 8 |
| fig1d | best_met | H5 | g5 | J | median | 0 | 0 | 区別できない | 区別できない | 区別できない | False | False | -0.01457 | -0.01457 | -0.01457 | 8 | 8 | 8 |
| fig1d | best_met | H5 | g5 | J_V | max | 1.406e-07 | 0 | 区別できない | 区別できない | 区別できない | False | False | -0.01034 | -0.01034 | -0.01034 | 9 | 9 | 9 |
| fig1d | best_met | H5 | g5 | J_V | median | 2.872e-08 | 0 | 区別できない | 区別できない | 区別できない | False | False | -0.01034 | -0.01034 | -0.01034 | 9 | 9 | 9 |
| fig1d | best_met | H5 | g5 | J_Ca | max | 1.388e-07 | 0 | 区別できない | 区別できない | 区別できない | False | False | -0.008772 | -0.008773 | -0.008772 | 9 | 9 | 9 |
| fig1d | best_met | H5 | g5 | J_Ca | median | 9.193e-09 | 0 | 区別できない | 区別できない | 区別できない | False | False | -0.008772 | -0.008772 | -0.008772 | 9 | 9 | 9 |
| fig1d | best_met | H5 | g5 | post | max | 1.453e-08 | 0.01352 | 区別できない | 区別できない | 区別できない | False | False | 0.006343 | 0.006343 | 0.01986 | 8 | 8 | 5 |
| fig1d | best_met | H5 | g5 | post | median | 0 | 0 | 区別できない | 区別できない | 区別できない | False | False | 0.006343 | 0.006343 | 0.006343 | 8 | 8 | 8 |
| fig1d | best_met | upstream | direct | J | max | 1.841e-07 | 2.078e-06 | 悪い | 悪い | 悪い | False | False | 0.04685 | 0.04685 | 0.04686 | 2 | 2 | 2 |
| fig1d | best_met | upstream | direct | J | median | 0 | 2.965e-08 | 悪い | 悪い | 悪い | False | False | 0.04685 | 0.04685 | 0.04685 | 2 | 2 | 2 |
| fig1d | best_met | upstream | direct | J_V | max | 1.406e-07 | 2.576e-07 | 区別できない | 区別できない | 区別できない | False | False | 0.01956 | 0.01956 | 0.01956 | 4 | 4 | 4 |
| fig1d | best_met | upstream | direct | J_V | median | 2.872e-08 | 1.546e-08 | 区別できない | 区別できない | 区別できない | False | False | 0.01956 | 0.01956 | 0.01956 | 4 | 4 | 4 |
| fig1d | best_met | upstream | direct | J_Ca | max | 1.388e-07 | 1.821e-06 | 区別できない | 区別できない | 区別できない | False | False | 0.03694 | 0.03694 | 0.03694 | 5 | 5 | 5 |
| fig1d | best_met | upstream | direct | J_Ca | median | 9.193e-09 | 1.94e-08 | 区別できない | 区別できない | 区別できない | False | False | 0.03694 | 0.03694 | 0.03694 | 5 | 5 | 5 |
| fig5_b | best_loss | H1 | oneway | J | max | 0.06829 | 2.323e-07 | 保留 | 支持 | 保留 | True | False | -0.02597 | -0.09427 | -0.02597 | 12 | 12 | 12 |
| fig5_b | best_loss | H1 | oneway | J | median | 3.559e-06 | 4.502e-08 | 保留 | 保留 | 保留 | False | False | -0.02597 | -0.02598 | -0.02597 | 12 | 12 | 12 |
| fig5_b | best_loss | H1 | oneway | J_V | max | 0.07026 | 1.056e-07 | 保留 | 支持 | 保留 | True | False | -0.005333 | -0.0756 | -0.005333 | 9 | 15 | 9 |
| fig5_b | best_loss | H1 | oneway | J_V | median | 1.768e-06 | 1.216e-08 | 保留 | 保留 | 保留 | False | False | -0.005333 | -0.005335 | -0.005333 | 9 | 9 | 9 |
| fig5_b | best_loss | H1 | oneway | J_Ca | max | 3.581e-06 | 2.474e-07 | 保留 | 保留 | 保留 | False | False | -0.001254 | -0.001258 | -0.001254 | 8 | 8 | 8 |
| fig5_b | best_loss | H1 | oneway | J_Ca | median | 2.294e-09 | 0 | 保留 | 保留 | 保留 | False | False | -0.001254 | -0.001254 | -0.001254 | 8 | 8 | 8 |
| fig5_b | best_loss | H2 | kq_zero | J | max | 0.06829 | 0 | 保留 | 支持 | 保留 | True | False | -0.02816 | -0.09645 | -0.02816 | 12 | 13 | 12 |
| fig5_b | best_loss | H2 | kq_zero | J | median | 3.559e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.02816 | -0.02816 | -0.02816 | 12 | 12 | 12 |
| fig5_b | best_loss | H2 | kq_zero | J_V | max | 0.07026 | 0 | 保留 | 支持 | 保留 | True | False | -0.03888 | -0.1091 | -0.03888 | 11 | 16 | 11 |
| fig5_b | best_loss | H2 | kq_zero | J_V | median | 1.768e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.03888 | -0.03889 | -0.03888 | 11 | 11 | 11 |
| fig5_b | best_loss | H2 | kq_zero | J_Ca | max | 3.581e-06 | 0 | 区別できない | 区別できない | 区別できない | False | False | -0.009208 | -0.009212 | -0.009208 | 9 | 9 | 9 |
| fig5_b | best_loss | H2 | kq_zero | J_Ca | median | 2.294e-09 | 0 | 区別できない | 区別できない | 区別できない | False | False | -0.009208 | -0.009208 | -0.009208 | 9 | 9 | 9 |
| fig5_b | best_loss | H2 | kq_zero | peak | max | 0 | 1.725e-08 | 支持 | 支持 | 支持 | False | False | -0.6736 | -0.6736 | -0.6736 | 13 | 13 | 13 |
| fig5_b | best_loss | H2 | kq_zero | peak | median | 0 | 4.363e-09 | 支持 | 支持 | 支持 | False | False | -0.6736 | -0.6736 | -0.6736 | 13 | 13 | 13 |
| fig5_b | best_loss | H5 | g5 | J | max | 0.06829 | 1.141e-05 | 保留 | 支持 | 保留 | True | False | -0.03315 | -0.1014 | -0.03314 | 11 | 16 | 11 |
| fig5_b | best_loss | H5 | g5 | J | median | 3.559e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.03315 | -0.03315 | -0.03315 | 11 | 11 | 11 |
| fig5_b | best_loss | H5 | g5 | J_V | max | 0.07026 | 4.555e-06 | 保留 | 支持 | 保留 | True | False | -0.02879 | -0.09906 | -0.02879 | 11 | 14 | 11 |
| fig5_b | best_loss | H5 | g5 | J_V | median | 1.768e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.02879 | -0.0288 | -0.02879 | 11 | 11 | 11 |
| fig5_b | best_loss | H5 | g5 | J_Ca | max | 3.581e-06 | 6.857e-06 | 支持 | 支持 | 支持 | False | False | -0.01649 | -0.01649 | -0.01648 | 13 | 13 | 13 |
| fig5_b | best_loss | H5 | g5 | J_Ca | median | 2.294e-09 | 9.195e-08 | 支持 | 支持 | 支持 | False | False | -0.01649 | -0.01649 | -0.01649 | 13 | 13 | 13 |
| fig5_b | best_loss | H5 | g5 | post | max | 9.476e-06 | 2.123e-05 | 保留 | 保留 | 保留 | False | False | -0.01566 | -0.01567 | -0.01564 | 8 | 8 | 8 |
| fig5_b | best_loss | H5 | g5 | post | median | 7.559e-10 | 0 | 保留 | 保留 | 保留 | False | False | -0.01566 | -0.01566 | -0.01566 | 8 | 8 | 8 |
| fig5_b | best_loss | upstream | direct | J | max | 0.06829 | 0.03362 | 保留 | 支持 | 保留 | True | False | -0.03981 | -0.1081 | -0.006192 | 12 | 16 | 9 |
| fig5_b | best_loss | upstream | direct | J | median | 3.559e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.03981 | -0.03981 | -0.03981 | 12 | 12 | 12 |
| fig5_b | best_loss | upstream | direct | J_V | max | 0.07026 | 0.03533 | 保留 | 支持 | 区別できない | True | True | -0.01091 | -0.08117 | 0.02442 | 11 | 16 | 3 |
| fig5_b | best_loss | upstream | direct | J_V | median | 1.768e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.01091 | -0.01091 | -0.01091 | 11 | 11 | 11 |
| fig5_b | best_loss | upstream | direct | J_Ca | max | 3.581e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.02137 | -0.02137 | -0.02137 | 11 | 11 | 11 |
| fig5_b | best_loss | upstream | direct | J_Ca | median | 2.294e-09 | 0 | 保留 | 保留 | 保留 | False | False | -0.02137 | -0.02137 | -0.02137 | 11 | 11 | 11 |
| fig5_b | best_met | H1 | oneway | J | max | 0.06829 | 2.323e-07 | 保留 | 支持 | 保留 | True | False | -0.02339 | -0.09169 | -0.02339 | 10 | 12 | 10 |
| fig5_b | best_met | H1 | oneway | J | median | 3.559e-06 | 4.502e-08 | 保留 | 保留 | 保留 | False | False | -0.02339 | -0.0234 | -0.02339 | 10 | 10 | 10 |
| fig5_b | best_met | H1 | oneway | J_V | max | 0.07026 | 1.056e-07 | 区別できない | 支持 | 区別できない | True | False | -0.006592 | -0.07686 | -0.006592 | 9 | 15 | 9 |
| fig5_b | best_met | H1 | oneway | J_V | median | 1.768e-06 | 1.216e-08 | 区別できない | 区別できない | 区別できない | False | False | -0.006592 | -0.006594 | -0.006592 | 9 | 9 | 9 |
| fig5_b | best_met | H1 | oneway | J_Ca | max | 3.581e-06 | 2.474e-07 | 保留 | 保留 | 保留 | False | False | 0.005424 | 0.00542 | 0.005424 | 7 | 7 | 7 |
| fig5_b | best_met | H1 | oneway | J_Ca | median | 2.294e-09 | 0 | 保留 | 保留 | 保留 | False | False | 0.005424 | 0.005424 | 0.005424 | 7 | 7 | 7 |
| fig5_b | best_met | H2 | kq_zero | J | max | 0.06829 | 0 | 保留 | 支持 | 保留 | True | False | -0.02816 | -0.09645 | -0.02816 | 12 | 13 | 12 |
| fig5_b | best_met | H2 | kq_zero | J | median | 3.559e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.02816 | -0.02816 | -0.02816 | 12 | 12 | 12 |
| fig5_b | best_met | H2 | kq_zero | J_V | max | 0.07026 | 0 | 保留 | 支持 | 保留 | True | False | -0.03727 | -0.1075 | -0.03727 | 12 | 16 | 12 |
| fig5_b | best_met | H2 | kq_zero | J_V | median | 1.768e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.03727 | -0.03727 | -0.03727 | 12 | 12 | 12 |
| fig5_b | best_met | H2 | kq_zero | J_Ca | max | 3.581e-06 | 0 | 区別できない | 区別できない | 区別できない | False | False | -0.001121 | -0.001125 | -0.001121 | 8 | 8 | 8 |
| fig5_b | best_met | H2 | kq_zero | J_Ca | median | 2.294e-09 | 0 | 区別できない | 区別できない | 区別できない | False | False | -0.001121 | -0.001121 | -0.001121 | 8 | 8 | 8 |
| fig5_b | best_met | H2 | kq_zero | peak | max | 0 | 1.725e-08 | 支持 | 支持 | 支持 | False | False | -0.6736 | -0.6736 | -0.6736 | 13 | 13 | 13 |
| fig5_b | best_met | H2 | kq_zero | peak | median | 0 | 4.363e-09 | 支持 | 支持 | 支持 | False | False | -0.6736 | -0.6736 | -0.6736 | 13 | 13 | 13 |
| fig5_b | best_met | H5 | g5 | J | max | 0.06829 | 1.141e-05 | 保留 | 支持 | 保留 | True | False | -0.02361 | -0.0919 | -0.0236 | 10 | 15 | 10 |
| fig5_b | best_met | H5 | g5 | J | median | 3.559e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.02361 | -0.02361 | -0.02361 | 10 | 10 | 10 |
| fig5_b | best_met | H5 | g5 | J_V | max | 0.07026 | 4.555e-06 | 保留 | 支持 | 保留 | True | False | -0.02101 | -0.09128 | -0.02101 | 10 | 14 | 10 |
| fig5_b | best_met | H5 | g5 | J_V | median | 1.768e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.02101 | -0.02101 | -0.02101 | 10 | 10 | 10 |
| fig5_b | best_met | H5 | g5 | J_Ca | max | 3.581e-06 | 6.857e-06 | 支持 | 支持 | 支持 | False | False | -0.01163 | -0.01163 | -0.01162 | 12 | 12 | 12 |
| fig5_b | best_met | H5 | g5 | J_Ca | median | 2.294e-09 | 9.195e-08 | 支持 | 支持 | 支持 | False | False | -0.01163 | -0.01163 | -0.01163 | 12 | 12 | 12 |
| fig5_b | best_met | H5 | g5 | post | max | 9.476e-06 | 2.123e-05 | 保留 | 保留 | 保留 | False | False | -0.01566 | -0.01567 | -0.01564 | 8 | 8 | 8 |
| fig5_b | best_met | H5 | g5 | post | median | 7.559e-10 | 0 | 保留 | 保留 | 保留 | False | False | -0.01566 | -0.01566 | -0.01566 | 8 | 8 | 8 |
| fig5_b | best_met | upstream | direct | J | max | 0.06829 | 0.03362 | 保留 | 支持 | 保留 | True | False | -0.04032 | -0.1086 | -0.006697 | 13 | 15 | 10 |
| fig5_b | best_met | upstream | direct | J | median | 3.559e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.04032 | -0.04032 | -0.04032 | 13 | 13 | 13 |
| fig5_b | best_met | upstream | direct | J_V | max | 0.07026 | 0.03533 | 保留 | 支持 | 区別できない | True | True | -0.01764 | -0.08791 | 0.01768 | 12 | 16 | 4 |
| fig5_b | best_met | upstream | direct | J_V | median | 1.768e-06 | 0 | 保留 | 保留 | 保留 | False | False | -0.01764 | -0.01765 | -0.01764 | 12 | 12 | 12 |
| fig5_b | best_met | upstream | direct | J_Ca | max | 3.581e-06 | 0 | 支持 | 支持 | 支持 | False | False | -0.01956 | -0.01957 | -0.01956 | 13 | 13 | 13 |
| fig5_b | best_met | upstream | direct | J_Ca | median | 2.294e-09 | 0 | 支持 | 支持 | 支持 | False | False | -0.01956 | -0.01956 | -0.01956 | 13 | 13 | 13 |

## 読み（11.4・11.8。best_loss）

| panel | model | n_nesting_violation | n_reference_wins | k_ge3_share | changed_median | changed_max | reading | affected |
|---|---|---|---|---|---|---|---|---|
| fig1d | main | 0 | 0 | 1 | False | False | 足りている |  |
| fig1d | oneway | 0 | 0 | 1 | False | False | 足りている |  |
| fig1d | kq_zero | 0 | 0 | 1 | False | False | 足りている |  |
| fig1d | g5 | 0 | 0 | 1 | False | True | 判定には足りている（最悪の場合に注意） | H5:post:max |
| fig1d | direct | 0 | 0 | 0.9875 | False | False | 足りている |  |
| fig5_b | main | 0 | 1 | 0.9125 | False | True | 判定には足りている（最悪の場合に注意） | H1:J:max H1:J_V:max H2:J:max H2:J_V:max H5:J:max H5:J_V:max upstream:J:max upstream:J_V:max |
| fig5_b | oneway | 0 | 0 | 1 | False | False | 足りている |  |
| fig5_b | kq_zero | 0 | 0 | 0.9875 | False | False | 足りている |  |
| fig5_b | g5 | 0 | 0 | 1 | False | False | 足りている |  |
| fig5_b | direct | 0 | 1 | 0.9875 | False | True | 判定には足りている（最悪の場合に注意） | upstream:J_V:max |

## 4 段の比較の数（旧 → 新）

| transition | meaning | panel | kind | 分類の変化 | 同じ | 向きの反転 | 小さな動き |
|---|---|---|---|---|---|---|---|
| best_loss_4 → best_loss_64 | 開始点の効果（best_loss） | fig1d | null_noise | 0 | 44 | 0 | 1 |
| best_loss_4 → best_loss_64 | 開始点の効果（best_loss） | fig1d | null_train_mean | 0 | 15 | 0 | 0 |
| best_loss_4 → best_loss_64 | 開始点の効果（best_loss） | fig1d | pair | 0 | 14 | 0 | 0 |
| best_loss_4 → best_loss_64 | 開始点の効果（best_loss） | fig5_a | null_noise | 0 | 45 | 0 | 0 |
| best_loss_4 → best_loss_64 | 開始点の効果（best_loss） | fig5_a | null_train_mean | 0 | 15 | 0 | 0 |
| best_loss_4 → best_loss_64 | 開始点の効果（best_loss） | fig5_a | pair | 0 | 12 | 1 | 1 |
| best_loss_4 → best_loss_64 | 開始点の効果（best_loss） | fig5_b | null_noise | 1 | 43 | 0 | 1 |
| best_loss_4 → best_loss_64 | 開始点の効果（best_loss） | fig5_b | null_train_mean | 0 | 15 | 0 | 0 |
| best_loss_4 → best_loss_64 | 開始点の効果（best_loss） | fig5_b | pair | 0 | 13 | 1 | 0 |
| best_loss_64 → best_met_64 | 規則の効果（64 開始点） | fig1d | null_noise | 1 | 41 | 2 | 1 |
| best_loss_64 → best_met_64 | 規則の効果（64 開始点） | fig1d | null_train_mean | 1 | 13 | 1 | 0 |
| best_loss_64 → best_met_64 | 規則の効果（64 開始点） | fig1d | pair | 2 | 3 | 2 | 7 |
| best_loss_64 → best_met_64 | 規則の効果（64 開始点） | fig5_a | null_noise | 0 | 43 | 2 | 0 |
| best_loss_64 → best_met_64 | 規則の効果（64 開始点） | fig5_a | null_train_mean | 0 | 14 | 1 | 0 |
| best_loss_64 → best_met_64 | 規則の効果（64 開始点） | fig5_a | pair | 2 | 9 | 2 | 1 |
| best_loss_64 → best_met_64 | 規則の効果（64 開始点） | fig5_b | null_noise | 0 | 45 | 0 | 0 |
| best_loss_64 → best_met_64 | 規則の効果（64 開始点） | fig5_b | null_train_mean | 0 | 15 | 0 | 0 |
| best_loss_64 → best_met_64 | 規則の効果（64 開始点） | fig5_b | pair | 1 | 11 | 1 | 1 |
| original → best_loss_4 | 規則の効果（4 開始点） | fig1d | null_noise | 0 | 42 | 2 | 1 |
| original → best_loss_4 | 規則の効果（4 開始点） | fig1d | null_train_mean | 0 | 13 | 1 | 1 |
| original → best_loss_4 | 規則の効果（4 開始点） | fig1d | pair | 6 | 4 | 1 | 3 |
| original → best_loss_4 | 規則の効果（4 開始点） | fig5_a | null_noise | 1 | 44 | 0 | 0 |
| original → best_loss_4 | 規則の効果（4 開始点） | fig5_a | null_train_mean | 0 | 15 | 0 | 0 |
| original → best_loss_4 | 規則の効果（4 開始点） | fig5_a | pair | 2 | 9 | 2 | 1 |
| original → best_loss_4 | 規則の効果（4 開始点） | fig5_b | null_noise | 0 | 45 | 0 | 0 |
| original → best_loss_4 | 規則の効果（4 開始点） | fig5_b | null_train_mean | 0 | 15 | 0 | 0 |
| original → best_loss_4 | 規則の効果（4 開始点） | fig5_b | pair | 0 | 12 | 1 | 1 |
| original → best_met_64 | 開始点の効果（best_met） | fig1d | null_noise | 0 | 45 | 0 | 0 |
| original → best_met_64 | 開始点の効果（best_met） | fig1d | null_train_mean | 0 | 15 | 0 | 0 |
| original → best_met_64 | 開始点の効果（best_met） | fig1d | pair | 3 | 9 | 1 | 1 |
| original → best_met_64 | 開始点の効果（best_met） | fig5_a | null_noise | 0 | 43 | 2 | 0 |
| original → best_met_64 | 開始点の効果（best_met） | fig5_a | null_train_mean | 0 | 14 | 1 | 0 |
| original → best_met_64 | 開始点の効果（best_met） | fig5_a | pair | 3 | 9 | 1 | 1 |
| original → best_met_64 | 開始点の効果（best_met） | fig5_b | null_noise | 1 | 43 | 0 | 1 |
| original → best_met_64 | 開始点の効果（best_met） | fig5_b | null_train_mean | 0 | 15 | 0 | 0 |
| original → best_met_64 | 開始点の効果（best_met） | fig5_b | pair | 0 | 10 | 1 | 3 |

## 最終の判定（関門・H1 の条件を含む）の 4 通り

| hypothesis | r | main | opponent | original | best_loss_4 | best_loss_64 | best_met_64 | panel |
|---|---|---|---|---|---|---|---|---|
| H1 | 3 | main_r3 | oneway_r3 | 保留 | 支持 | 支持 | 保留 | fig1d |
| H2 | 3 | main_r3 | kq_zero_r3 | 保留 | 支持 | 支持 | 保留 | fig1d |
| H5 | 3 | main_r3 | g5_r3 | 区別できない | 保留 | 保留 | 区別できない | fig1d |
| upstream | 3 | main_r3 | direct_r3 | 保留（相手の 10⁻⁹ の関門） | 保留（相手の 10⁻⁹ の関門） | 保留（相手の 10⁻⁹ の関門） | 保留（相手の 10⁻⁹ の関門） | fig1d |
| H1 | 3 | main_r3 | oneway_r3 | 区別できない | 保留 | 保留 | 区別できない | fig5_a |
| H2 | 3 | main_r3 | kq_zero_r3 | 保留 | 保留 | 保留 | 保留 | fig5_a |
| H5 | 3 | main_r3 | g5_r3 | 保留 | 保留 | 保留 | 保留 | fig5_a |
| upstream | 3 | main_r3 | direct_r3 | 保留 | 保留 | 支持 | 支持 | fig5_a |
| H1 | 3 | main_r3 | oneway_r3 | 保留 | 保留 | 保留 | 保留 | fig5_b |
| H2 | 3 | main_r3 | kq_zero_r3 | 支持 | 支持 | 支持 | 支持 | fig5_b |
| H5 | 3 | main_r3 | g5_r3 | 保留 | 保留 | 保留 | 保留 | fig5_b |
| upstream | 3 | main_r3 | direct_r3 | 保留 | 保留 | 保留 | 保留 | fig5_b |

## 開始点の効果（②→③）で「分類の変化」「向きの反転」の行

| panel | kind | hypothesis | quantity | group | null | old_label | new_label | category | old_over_delta_p | new_over_delta_p | fraction_improved |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fig5_a | pair | upstream | J_V | nan | nan | 保留 | 保留 | 向きの反転 | 0.0842 | 0.7721 | main:0.013 direct:0.037 |
| fig5_b | pair | H1 | J_V | nan | nan | 区別できない | 保留 | 向きの反転 | 0.1043 | 0.2133 | main:0.138 oneway:0.000 |
| fig5_b | null_noise | nan | J_V | main_r3 | noise_corrected | 区別できない | 保留 | 分類の変化 | 0.7622 | 1.638 | main:0.138 |

- 開始点の効果（②→③、best_loss）：「分類の変化」「向きの反転」が 3 行ある。その比較は開始点の数に依存する（関わるモデルの改善した仕事の割合を添えた）。

## 書かないこと（計画 6 節・11 節）

- 64 開始点の解が大域的な最適だとは書かない。判定が変わらなかったことを、構造の差が無い・有るの証拠にしない。64 開始点で判定が変わっても、変わった方が正しいとは書かない。
- 結論の文には「選んだ係数の範囲と損失の中では」「抽出した 40 問題で見た差の大きさの範囲では」を付ける。案 A は (a)・(c) の対象外で、(b) だけで読む。
- 12-08 の確認で 64 開始点が負けた 1 件（案 B、2.8 %）は、評価側の J を保存していないので X の差は出せない。参照の数にも入れていない。
