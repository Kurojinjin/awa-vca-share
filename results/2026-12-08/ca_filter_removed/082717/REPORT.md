観測フィルタ K（τ_K = 0.4 s）を外した Ca の波形（記述。当てはめ・判定・探索はしない。利用者の依頼 2026-12-08）。

結合モデル main（r = 3）の保存した係数（jobs.csv の coefficients）で順伝播をやり直し、次の 2 つを並べる：
    フィルタあり：Ĉa = b_C z̃（保存した予測。順伝播が保存値と 1e-10 以内で一致しなければ止める）
    フィルタなし：Ĉa = b_C z（同じ係数・同じ z。τ_K の平滑化だけを外す。当てはめ直さない）
範囲：判定の split_set 2〜5 の 16 fold × 5 seed。パネルは Fig1D（231132）と Fig5AB 案 B（153303）。
観測：folds.npz の eval_mean_ca（外側評価の濃度平均、褪色を除いた形）。
数値：t50（prediction_timing.read_t50、平滑化なし）の予測 − 観測（セル = fold × seed）の中央値、J_Ca（coupled_search.j_score、4 濃度）の中央値。
図：濃度ごとに、観測・フィルタあり・フィルタなしの seed 平均の、時刻ごとの fold 中央値。
配列：予測 (F, S, 5, 600)、観測 (F, 5, 600)。単位 %ΔF/F0、時刻 s。
使い方（リポジトリの直下で）：python ca_filter_removed.py

## 結果

![](waveforms_ca.png)

lag は t50 の予測 − 観測（s、セルの中央値）。最後の行は J_Ca の中央値（この行の数値は J）。

| panel | c | lag_ca_filtered | lag_ca_unfiltered | n_cells | n_defined_filtered | n_defined_unfiltered |
|---|---|---|---|---|---|---|
| Fig1D | -9 | 1.36 | 1.08 | 80 | 55 | 55 |
| Fig1D | -8 | 0.876 | 0.531 | 80 | 80 | 80 |
| Fig1D | -7 | 0.828 | 0.518 | 80 | 80 | 80 |
| Fig1D | -6 | 0.46 | 0.101 | 80 | 80 | 80 |
| Fig1D | -5 | 0.448 | 0.0748 | 80 | 80 | 80 |
| Fig1D | J_Ca（4 濃度） | 0.324 | nan | nan | nan | nan |
| Fig1D | J_Ca（4 濃度） | nan | 0.29 | nan | nan | nan |
| Fig5AB_case_b | -9 | -0.0457 | -0.404 | 80 | 50 | 50 |
| Fig5AB_case_b | -8 | 0.667 | 0.299 | 80 | 65 | 65 |
| Fig5AB_case_b | -7 | 0.448 | 0.0879 | 80 | 80 | 80 |
| Fig5AB_case_b | -6 | 0.49 | 0.136 | 80 | 80 | 80 |
| Fig5AB_case_b | -5 | 0.916 | 0.533 | 80 | 80 | 80 |
| Fig5AB_case_b | J_Ca（4 濃度） | 0.496 | nan | nan | nan | nan |
| Fig5AB_case_b | J_Ca（4 濃度） | nan | 0.464 | nan | nan | nan |

保存した係数はフィルタありで当てはめたもの。フィルタなしの波形は、当てはめ直したモデルの予測ではない。
