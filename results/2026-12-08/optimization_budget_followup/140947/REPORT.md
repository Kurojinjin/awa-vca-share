最適化の量の確認（134723）の critic の指摘への追加の確認（保存結果だけ。当てはめ直しはしない。2026-12-08）。

入力：results/2026-12-08/optimization_budget_check/134723（representatives.csv、de.csv、endpoints_u.npz）、本評価の jobs.csv（Fig1D 231132、Fig5AB 案 B 153303）。
出すもの：
1. best_loss どうしの損失の改善（現状の best_loss 比、%）。7 節の基準（現状の best_met 比）と並べる補助。
2. DE だけの損失と、trf で仕上げたあとの損失の差（%）。
3. 現状と各設定の best_loss の終点の座標の距離（u 座標の max |Δu|）。損失が同じでも別の点かを見る。
4. A2 の best_loss の終点で、範囲に張り付いた係数の「外向きの勾配」= 範囲の外へ動いたときの損失 ‖f‖² の減り方（u 座標、3-point 差分）。正なら範囲を広げると損失が下がる向き。
5. 本評価で、代表解の損失が同じ仕事の開始点の最良より 1 % 以上高かった仕事の数（group ごと、判定の split_set 2〜5）。
使い方（リポジトリの直下で）：python optimization_budget_followup.py

入力：results/2026-12-08/optimization_budget_check/134723

## 結果

1. best_loss どうしの改善（%）と座標の距離

| panel | problem | setting | gain_percent | max_du |
|---|---|---|---|---|
| Fig1D | 0 | A1 | 0 | 0 |
| Fig1D | 0 | A2 | 0 | 0 |
| Fig1D | 0 | A3 | 0 | 0.0001 |
| Fig1D | 0 | B | 0 | 0 |
| Fig1D | 1 | A1 | 0 | 0 |
| Fig1D | 1 | A2 | 0 | 0 |
| Fig1D | 1 | A3 | 0 | 0 |
| Fig1D | 1 | B | -0 | 0 |
| Fig1D | 2 | A1 | 0 | 0 |
| Fig1D | 2 | A2 | 0 | 0 |
| Fig1D | 2 | A3 | 0 | 0 |
| Fig1D | 2 | B | -0 | 0 |
| Fig1D | 3 | A1 | 0 | 0 |
| Fig1D | 3 | A2 | 0 | 0 |
| Fig1D | 3 | A3 | 0 | 0 |
| Fig1D | 3 | B | -0 | 0 |
| Fig1D | 4 | A1 | 0 | 0 |
| Fig1D | 4 | A2 | 0 | 0 |
| Fig1D | 4 | A3 | -0 | 0 |
| Fig1D | 4 | B | -0 | 0 |
| Fig1D | 5 | A1 | 0 | 0 |
| Fig1D | 5 | A2 | 0 | 0 |
| Fig1D | 5 | A3 | 0 | 0 |
| Fig1D | 5 | B | 0 | 0 |
| Fig1D | 6 | A1 | 0 | 0 |
| Fig1D | 6 | A2 | 0 | 0 |
| Fig1D | 6 | A3 | 0 | 0 |
| Fig1D | 6 | B | -0 | 0 |
| Fig1D | 7 | A1 | 0 | 0 |
| Fig1D | 7 | A2 | 0 | 0 |
| Fig1D | 7 | A3 | 0 | 0 |
| Fig1D | 7 | B | -0 | 0 |
| Fig5AB_case_b | 8 | A1 | 0 | 0 |
| Fig5AB_case_b | 8 | A2 | 0 | 0 |
| Fig5AB_case_b | 8 | A3 | 0 | 0 |
| Fig5AB_case_b | 8 | B | 0 | 0 |
| Fig5AB_case_b | 9 | A1 | 0 | 0 |
| Fig5AB_case_b | 9 | A2 | 0 | 0 |
| Fig5AB_case_b | 9 | A3 | 0 | 0 |
| Fig5AB_case_b | 9 | B | -0 | 0 |
| Fig5AB_case_b | 10 | A1 | 6.08 | 0.203 |
| Fig5AB_case_b | 10 | A2 | 6.08 | 0.203 |
| Fig5AB_case_b | 10 | A3 | 8.7 | 0.979 |
| Fig5AB_case_b | 10 | B | 8.7 | 0.979 |
| Fig5AB_case_b | 11 | A1 | 3.28 | 0.937 |
| Fig5AB_case_b | 11 | A2 | 3.28 | 0.937 |
| Fig5AB_case_b | 11 | A3 | 3.28 | 0.937 |
| Fig5AB_case_b | 11 | B | 3.28 | 0.937 |
| Fig5AB_case_b | 12 | A1 | 0 | 0 |
| Fig5AB_case_b | 12 | A2 | 0 | 0 |
| Fig5AB_case_b | 12 | A3 | 0 | 0 |
| Fig5AB_case_b | 12 | B | 0 | 0 |
| Fig5AB_case_b | 13 | A1 | 0 | 0 |
| Fig5AB_case_b | 13 | A2 | 0 | 0 |
| Fig5AB_case_b | 13 | A3 | 0 | 0 |
| Fig5AB_case_b | 13 | B | 0 | 0 |
| Fig5AB_case_b | 14 | A1 | 0 | 0 |
| Fig5AB_case_b | 14 | A2 | 0 | 0 |
| Fig5AB_case_b | 14 | A3 | 0 | 0 |
| Fig5AB_case_b | 14 | B | 0 | 0 |
| Fig5AB_case_b | 15 | A1 | 0 | 0 |
| Fig5AB_case_b | 15 | A2 | 0 | 0 |
| Fig5AB_case_b | 15 | A3 | 0 | 0 |
| Fig5AB_case_b | 15 | B | -7.74 | 0.594 |

2. DE だけと trf 後

| problem | panel | de_loss | de_population_sd_max | trf_loss | de_above_trf_percent |
|---|---|---|---|---|---|
| 0 | Fig1D | 0.309 | 0.106 | 0.304 | 1.55 |
| 1 | Fig1D | 0.305 | 0.0883 | 0.302 | 0.992 |
| 2 | Fig1D | 0.223 | 0.0992 | 0.219 | 1.47 |
| 3 | Fig1D | 0.22 | 0.103 | 0.218 | 0.847 |
| 4 | Fig1D | 0.211 | 0.105 | 0.209 | 1.26 |
| 5 | Fig1D | 0.214 | 0.11 | 0.209 | 2.05 |
| 6 | Fig1D | 0.252 | 0.0994 | 0.248 | 1.5 |
| 7 | Fig1D | 0.251 | 0.133 | 0.246 | 1.97 |
| 8 | Fig5AB_case_b | 0.532 | 0.142 | 0.523 | 1.63 |
| 9 | Fig5AB_case_b | 0.555 | 0.23 | 0.511 | 8.63 |
| 10 | Fig5AB_case_b | 0.503 | 0.159 | 0.489 | 2.83 |
| 11 | Fig5AB_case_b | 0.503 | 0.173 | 0.483 | 4.03 |
| 12 | Fig5AB_case_b | 0.533 | 0.186 | 0.515 | 3.53 |
| 13 | Fig5AB_case_b | 0.526 | 0.173 | 0.511 | 2.83 |
| 14 | Fig5AB_case_b | 0.577 | 0.141 | 0.55 | 4.88 |
| 15 | Fig5AB_case_b | 0.605 | 0.221 | 0.59 | 2.54 |

4. 張り付いた係数の外向きの勾配（A2 の best_loss）

| panel | bound | n | n_positive | median | min | max |
|---|---|---|---|---|---|---|
| Fig1D | chi_zm:high | 8 | 8 | 0.00476 | 0.00318 | 0.00597 |
| Fig1D | gamma_z:high | 8 | 8 | 0.00378 | 8.99e-09 | 0.00987 |
| Fig1D | tau_m:low | 8 | 8 | 0.0246 | 0.0184 | 0.0272 |
| Fig5AB_case_b | chi_zm:high | 7 | 7 | 0.00347 | 0.00281 | 0.00792 |
| Fig5AB_case_b | s:low | 2 | 2 | 0.139 | 0.137 | 0.14 |
| Fig5AB_case_b | tau_m:low | 7 | 7 | 0.0217 | 0.0128 | 0.0301 |

5. 本評価の代表解と開始点の最良の差

| group | n_jobs | n_worse_1pct | max_gap | panel |
|---|---|---|---|---|
| direct_r10 | 80 | 8 | 0.917 | Fig1D |
| direct_r20 | 80 | 12 | 0.202 | Fig1D |
| direct_r3 | 80 | 2 | 1.11 | Fig1D |
| direct_r5 | 80 | 4 | 0.728 | Fig1D |
| g5_r10 | 80 | 11 | 0.144 | Fig1D |
| g5_r20 | 80 | 6 | 0.103 | Fig1D |
| g5_r3 | 80 | 3 | 0.195 | Fig1D |
| g5_r5 | 80 | 24 | 0.254 | Fig1D |
| kq_zero_r10 | 80 | 0 | 0 | Fig1D |
| kq_zero_r20 | 80 | 0 | 0 | Fig1D |
| kq_zero_r3 | 80 | 0 | 0 | Fig1D |
| kq_zero_r5 | 80 | 0 | 0 | Fig1D |
| main_r10 | 80 | 24 | 0.277 | Fig1D |
| main_r20 | 80 | 21 | 0.259 | Fig1D |
| main_r3 | 80 | 33 | 0.559 | Fig1D |
| main_r5 | 80 | 37 | 0.422 | Fig1D |
| oneway_r10 | 80 | 0 | 0 | Fig1D |
| oneway_r20 | 80 | 1 | 0.01 | Fig1D |
| oneway_r3 | 80 | 0 | 0 | Fig1D |
| oneway_r5 | 80 | 0 | 0 | Fig1D |
| direct_r3 | 80 | 2 | 0.072 | Fig5AB_case_b |
| g5_r3 | 80 | 5 | 0.107 | Fig5AB_case_b |
| kq_zero_r3 | 80 | 0 | 0 | Fig5AB_case_b |
| main_r3 | 80 | 6 | 0.104 | Fig5AB_case_b |
| oneway_r3 | 80 | 1 | 0.01 | Fig5AB_case_b |
