# 最適化の量の確認

計画：docs/optimization_budget_check_plan.md 第 2 版。結果を見る前に固定した基準（7 節）をそのまま適用した。この文書は条件と数値だけで、8 節の読みは書かない。

## 条件

- 結果フォルダ：results/2026-12-08/optimization_budget_check/134723。引数：processes 18、smoke False。全体の壁時計 1054 s。scipy 1.13.1、numpy 1.26.4。
- 問題：パネルごとに split_set 1 の fold [1, 2, 3, 4] × seed [20261211, 20261212]（合計 16 問題）。格子の点：{'Fig1D': {'r': 3, 'alpha': 0.03, 'input_scale': 0.1}, 'Fig5AB_case_b': {'r': 3, 'alpha': 0.3, 'input_scale': 0.1}}。
- 開始点 64（Sobol。現状は先頭 4 点）、max_nfev {'A1': 400, 'A2': 2000, 'A3': 2000, 'B': 2000}（継続も同じ値で 1 回）、DE maxiter 1000（popsize 15、polish なし）。
- 判定の定数：損失 1%、濃度 2/3、問題 6/8、fold 3/4、保留 3/8。必要な幅は {('Fig1D', -7): (0.436, 0.227), ('Fig1D', -6): (0.343, 0.263), ('Fig1D', -5): (0.351, 0.199), ('Fig5AB_case_b', -7): (0.285, 0.078), ('Fig5AB_case_b', -6): (0.297, 0.168), ('Fig5AB_case_b', -5): (0.489, 0.21)}。
- 現状は A1 の先頭開始点の best_met の代表解。判定の比較の基準は、両方の規則とも現状の best_met の代表解（計画 4 節の定義どおり）。
- t50・早い山の比が未算出（NaN）の問題・濃度は、改善の幅が定義できないので「改善した」に数えない（計画に規定なし。数は judgment.csv の n_cells_undefined と shape.csv）。

## 段階ごとの学習側の損失（現状 → A1 → A2 → A3 → B）

### Fig1D、best_loss

| outer_fold | seed | current | A1 | A2 | A3 | B |
|---|---|---|---|---|---|---|
| 1 | 20261211 | 0.30405 | 0.30405 | 0.30405 | 0.30405 | 0.30405 |
| 1 | 20261212 | 0.30242 | 0.30242 | 0.30242 | 0.30242 | 0.30242 |
| 2 | 20261211 | 0.21929 | 0.21929 | 0.21929 | 0.21929 | 0.21929 |
| 2 | 20261212 | 0.21815 | 0.21815 | 0.21815 | 0.21815 | 0.21815 |
| 3 | 20261211 | 0.20888 | 0.20888 | 0.20888 | 0.20888 | 0.20888 |
| 3 | 20261212 | 0.20954 | 0.20954 | 0.20954 | 0.20954 | 0.20954 |
| 4 | 20261211 | 0.24792 | 0.24792 | 0.24792 | 0.24792 | 0.24792 |
| 4 | 20261212 | 0.24589 | 0.24589 | 0.24589 | 0.24589 | 0.24589 |

### Fig1D、best_met

| outer_fold | seed | current | A1 | A2 | A3 | B |
|---|---|---|---|---|---|---|
| 1 | 20261211 | 0.30405 | 0.30405 | 0.30405 | 0.30405 | 0.30405 |
| 1 | 20261212 | 0.30242 | 0.41158 | 0.41158 | 0.30242 | 0.30242 |
| 2 | 20261211 | 0.21929 | 0.30689 | 0.30689 | 0.30327 | 0.21929 |
| 2 | 20261212 | 0.21815 | 0.29863 | 0.29863 | 0.21815 | 0.21815 |
| 3 | 20261211 | 0.20888 | 0.2933 | 0.2933 | 0.20888 | 0.20888 |
| 3 | 20261212 | 0.20954 | 0.20954 | 0.20954 | 0.20954 | 0.20954 |
| 4 | 20261211 | 0.24792 | 0.33822 | 0.33822 | 0.33822 | 0.24792 |
| 4 | 20261212 | 0.24589 | 0.33653 | 0.33653 | 0.33507 | 0.24589 |

### Fig5AB_case_b、best_loss

| outer_fold | seed | current | A1 | A2 | A3 | B |
|---|---|---|---|---|---|---|
| 1 | 20261211 | 0.52313 | 0.52313 | 0.52313 | 0.52313 | 0.52313 |
| 1 | 20261212 | 0.51129 | 0.51129 | 0.51129 | 0.51129 | 0.51129 |
| 2 | 20261211 | 0.53575 | 0.50318 | 0.50318 | 0.48912 | 0.48912 |
| 2 | 20261212 | 0.49977 | 0.48335 | 0.48335 | 0.48335 | 0.48335 |
| 3 | 20261211 | 0.51513 | 0.51513 | 0.51513 | 0.51513 | 0.51513 |
| 3 | 20261212 | 0.51134 | 0.51134 | 0.51134 | 0.51134 | 0.51134 |
| 4 | 20261211 | 0.5497 | 0.5497 | 0.5497 | 0.5497 | 0.5497 |
| 4 | 20261212 | 0.54723 | 0.54723 | 0.54723 | 0.54723 | 0.58959 |

### Fig5AB_case_b、best_met

| outer_fold | seed | current | A1 | A2 | A3 | B |
|---|---|---|---|---|---|---|
| 1 | 20261211 | 0.52313 | 0.52313 | 0.52313 | 0.52313 | 0.52313 |
| 1 | 20261212 | 0.51129 | 0.51129 | 0.51129 | 0.51129 | 0.51129 |
| 2 | 20261211 | 0.53575 | 0.50318 | 0.50318 | 0.48912 | 0.48912 |
| 2 | 20261212 | 0.49977 | 0.52525 | 0.52525 | 0.48335 | 0.48335 |
| 3 | 20261211 | 0.51513 | 0.51513 | 0.51513 | 0.51513 | 0.51513 |
| 3 | 20261212 | 0.51134 | 0.51134 | 0.51134 | 0.51134 | 0.51134 |
| 4 | 20261211 | 0.5497 | 0.5497 | 0.5497 | 0.6036 | 0.5497 |
| 4 | 20261212 | 0.54723 | 0.54723 | 0.54723 | 0.54723 | 0.58959 |

## 収束・谷の幅・評価の回数（設定ごと、問題の中央値）

| panel | setting | n_problems | met_fraction | budget_stop_fraction | nfev_median | evaluations_median | seconds_median | valley_width_median | best_loss_median |
|---|---|---|---|---|---|---|---|---|---|
| Fig1D | current | 8 | 0.2188 | 0.7812 | 400 | 7975 | 3.38 | 3.5 | 0.2326 |
| Fig1D | A1 | 8 | 0.3926 | 0.6074 | 400 | 1.457e+05 | 65.39 | 45.5 | 0.2326 |
| Fig1D | A2 | 8 | 0.3926 | 0.6074 | 2000 | 2.195e+05 | 286.4 | 45.5 | 0.2326 |
| Fig1D | A3 | 8 | 0.4004 | 0.5996 | 2000 | 1.543e+05 | 181.9 | 48 | 0.2326 |
| Fig1D | B | 8 | 0.125 | 0.875 | 2000 | 1.826e+05 | 8.336 | 1 | 0.2326 |
| Fig5AB_case_b | current | 8 | 0.4062 | 0.5938 | 400 | 1.752e+04 | 5.627 | 3 | 0.5191 |
| Fig5AB_case_b | A1 | 8 | 0.459 | 0.541 | 211.5 | 2.452e+05 | 102.7 | 46 | 0.5132 |
| Fig5AB_case_b | A2 | 8 | 0.459 | 0.541 | 1012 | 3.834e+05 | 473.8 | 46 | 0.5132 |
| Fig5AB_case_b | A3 | 8 | 0.5352 | 0.4648 | 1012 | 1.566e+05 | 145.2 | 41.5 | 0.5132 |
| Fig5AB_case_b | B | 8 | 0.625 | 0.375 | 20 | 1.811e+05 | 0.3867 | 1 | 0.5132 |

- met_fraction：開始点の最終終点（第 2 段の最後）のうち q_opt ≤ 1e-6 の割合。budget_stop_fraction：status 0（予算で停止）の割合。evaluations：全段の残差の評価の回数（B は DE を含む）。valley_width：最良の損失から相対 0.1 % 以内の終点の数。問題ごとの値は summary.csv。

## 開始点の数に対する飽和（取り出し方の記述。区間推定ではない）

| panel | setting | k | excess |
|---|---|---|---|
| Fig1D | A1 | 4 | 4.27e-13 |
| Fig1D | A1 | 8 | 4.252e-13 |
| Fig1D | A1 | 16 | 5.995e-15 |
| Fig1D | A1 | 32 | 1.11e-16 |
| Fig1D | A2 | 4 | 4.27e-13 |
| Fig1D | A2 | 8 | 8.993e-15 |
| Fig1D | A2 | 16 | 5.995e-15 |
| Fig1D | A2 | 32 | 0 |
| Fig1D | A3 | 4 | 1.049e-10 |
| Fig1D | A3 | 8 | 6.648e-11 |
| Fig1D | A3 | 16 | 3.468e-11 |
| Fig1D | A3 | 32 | 0 |
| Fig5AB_case_b | A1 | 4 | 3.955e-12 |
| Fig5AB_case_b | A1 | 8 | 2.267e-12 |
| Fig5AB_case_b | A1 | 16 | 2.021e-12 |
| Fig5AB_case_b | A1 | 32 | 4.441e-16 |
| Fig5AB_case_b | A2 | 4 | 3.954e-12 |
| Fig5AB_case_b | A2 | 8 | 2.265e-12 |
| Fig5AB_case_b | A2 | 16 | 2.021e-12 |
| Fig5AB_case_b | A2 | 32 | 0 |
| Fig5AB_case_b | A3 | 4 | 3.501e-12 |
| Fig5AB_case_b | A3 | 8 | 1.819e-12 |
| Fig5AB_case_b | A3 | 16 | 1.557e-12 |
| Fig5AB_case_b | A3 | 32 | 0 |

- 値は k 点を重複なしで 1,000 回取り出した最良損失の中央値 ÷ 64 点の最良 − 1 の、問題の中央値。10・90 % 点は saturation.csv。

## 範囲に張り付いた係数（代表解）

| panel | setting | rule | n_with_bound | n_problems | coefficients |
|---|---|---|---|---|---|
| Fig1D | current | best_loss | 8 | 8 | tau_m:low×8 gamma_z:high×8 chi_zm:high×8 |
| Fig1D | current | best_met | 8 | 8 | tau_m:low×8 gamma_z:high×8 chi_zm:high×8 |
| Fig1D | A1 | best_loss | 8 | 8 | tau_m:low×8 gamma_z:high×8 chi_zm:high×8 |
| Fig1D | A1 | best_met | 8 | 8 | gamma_z:high×8 tau_v:low×6 chi_zm:high×5 tau_z:low×4 s:low×3 m_rest:low×3 tau_m:low×2 |
| Fig1D | A2 | best_loss | 8 | 8 | tau_m:low×8 gamma_z:high×8 chi_zm:high×8 |
| Fig1D | A2 | best_met | 8 | 8 | gamma_z:high×8 tau_v:low×6 chi_zm:high×5 tau_z:low×4 s:low×3 m_rest:low×3 tau_m:low×2 |
| Fig1D | A3 | best_loss | 8 | 8 | tau_m:low×8 gamma_z:high×8 chi_zm:high×8 |
| Fig1D | A3 | best_met | 8 | 8 | gamma_z:high×8 tau_m:low×5 chi_zm:high×5 tau_v:low×3 s:low×2 |
| Fig1D | B | best_loss | 8 | 8 | tau_m:low×8 gamma_z:high×8 chi_zm:high×8 |
| Fig1D | B | best_met | 8 | 8 | tau_m:low×8 gamma_z:high×8 chi_zm:high×8 |
| Fig5AB_case_b | current | best_loss | 7 | 8 | tau_m:low×7 chi_zm:high×6 s:low×2 |
| Fig5AB_case_b | current | best_met | 7 | 8 | tau_m:low×7 chi_zm:high×6 s:low×2 |
| Fig5AB_case_b | A1 | best_loss | 7 | 8 | tau_m:low×7 chi_zm:high×7 s:low×2 |
| Fig5AB_case_b | A1 | best_met | 7 | 8 | tau_m:low×6 chi_zm:high×6 s:low×2 tau_v:low×1 kappa_q:high×1 |
| Fig5AB_case_b | A2 | best_loss | 7 | 8 | tau_m:low×7 chi_zm:high×7 s:low×2 |
| Fig5AB_case_b | A2 | best_met | 7 | 8 | tau_m:low×6 chi_zm:high×6 s:low×2 tau_v:low×1 kappa_q:high×1 |
| Fig5AB_case_b | A3 | best_loss | 8 | 8 | tau_m:low×8 chi_zm:high×8 s:low×2 |
| Fig5AB_case_b | A3 | best_met | 8 | 8 | tau_m:low×7 chi_zm:high×7 s:low×2 kappa_q:high×1 gamma_z:high×1 |
| Fig5AB_case_b | B | best_loss | 8 | 8 | chi_zm:high×8 tau_m:low×7 s:low×3 |
| Fig5AB_case_b | B | best_met | 8 | 8 | chi_zm:high×8 tau_m:low×7 s:low×3 |

## Ca の形（代表解、学習側の目標に対して。問題の中央値）

| panel | setting | rule | c | target_ratio | ratio | lag | n_lag_undefined |
|---|---|---|---|---|---|---|---|
| Fig1D | current | best_loss | -7 | 1.384 | 0.93 | 0.8832 | 0 |
| Fig1D | current | best_loss | -6 | 1.464 | 1.106 | 0.2827 | 0 |
| Fig1D | current | best_loss | -5 | 1.306 | 1.024 | 0.4004 | 0 |
| Fig1D | current | best_met | -7 | 1.384 | 0.93 | 0.8832 | 0 |
| Fig1D | current | best_met | -6 | 1.464 | 1.106 | 0.2827 | 0 |
| Fig1D | current | best_met | -5 | 1.306 | 1.024 | 0.4004 | 0 |
| Fig1D | A1 | best_loss | -7 | 1.384 | 0.93 | 0.8832 | 0 |
| Fig1D | A1 | best_loss | -6 | 1.464 | 1.106 | 0.2827 | 0 |
| Fig1D | A1 | best_loss | -5 | 1.306 | 1.024 | 0.4004 | 0 |
| Fig1D | A1 | best_met | -7 | 1.384 | 0.8731 | 0.8174 | 0 |
| Fig1D | A1 | best_met | -6 | 1.464 | 0.9588 | 0.4627 | 0 |
| Fig1D | A1 | best_met | -5 | 1.306 | 0.9002 | 0.533 | 0 |
| Fig1D | A2 | best_loss | -7 | 1.384 | 0.93 | 0.8832 | 0 |
| Fig1D | A2 | best_loss | -6 | 1.464 | 1.106 | 0.2827 | 0 |
| Fig1D | A2 | best_loss | -5 | 1.306 | 1.024 | 0.4004 | 0 |
| Fig1D | A2 | best_met | -7 | 1.384 | 0.8731 | 0.8174 | 0 |
| Fig1D | A2 | best_met | -6 | 1.464 | 0.9588 | 0.4627 | 0 |
| Fig1D | A2 | best_met | -5 | 1.306 | 0.9002 | 0.533 | 0 |
| Fig1D | A3 | best_loss | -7 | 1.384 | 0.93 | 0.8832 | 0 |
| Fig1D | A3 | best_loss | -6 | 1.464 | 1.106 | 0.2827 | 0 |
| Fig1D | A3 | best_loss | -5 | 1.306 | 1.024 | 0.4004 | 0 |
| Fig1D | A3 | best_met | -7 | 1.384 | 0.9351 | 0.8291 | 0 |
| Fig1D | A3 | best_met | -6 | 1.464 | 1.076 | 0.299 | 0 |
| Fig1D | A3 | best_met | -5 | 1.306 | 0.9872 | 0.4376 | 0 |
| Fig1D | B | best_loss | -7 | 1.384 | 0.93 | 0.8832 | 0 |
| Fig1D | B | best_loss | -6 | 1.464 | 1.106 | 0.2828 | 0 |
| Fig1D | B | best_loss | -5 | 1.306 | 1.024 | 0.4004 | 0 |
| Fig1D | B | best_met | -7 | 1.384 | 0.93 | 0.8832 | 0 |
| Fig1D | B | best_met | -6 | 1.464 | 1.106 | 0.2828 | 0 |
| Fig1D | B | best_met | -5 | 1.306 | 1.024 | 0.4004 | 0 |
| Fig5AB_case_b | current | best_loss | -7 | 1.074 | 0.8826 | 0.4851 | 0 |
| Fig5AB_case_b | current | best_loss | -6 | 1.149 | 0.8363 | 0.5915 | 0 |
| Fig5AB_case_b | current | best_loss | -5 | 1.211 | 0.7972 | 0.9557 | 0 |
| Fig5AB_case_b | current | best_met | -7 | 1.074 | 0.8826 | 0.4851 | 0 |
| Fig5AB_case_b | current | best_met | -6 | 1.149 | 0.8363 | 0.5915 | 0 |
| Fig5AB_case_b | current | best_met | -5 | 1.211 | 0.7972 | 0.9557 | 0 |
| Fig5AB_case_b | A1 | best_loss | -7 | 1.074 | 0.8826 | 0.4968 | 0 |
| Fig5AB_case_b | A1 | best_loss | -6 | 1.149 | 0.8681 | 0.5541 | 0 |
| Fig5AB_case_b | A1 | best_loss | -5 | 1.211 | 0.8162 | 0.9158 | 0 |
| Fig5AB_case_b | A1 | best_met | -7 | 1.074 | 0.8582 | 0.502 | 0 |
| Fig5AB_case_b | A1 | best_met | -6 | 1.149 | 0.8428 | 0.5915 | 0 |
| Fig5AB_case_b | A1 | best_met | -5 | 1.211 | 0.7972 | 0.9557 | 0 |
| Fig5AB_case_b | A2 | best_loss | -7 | 1.074 | 0.8826 | 0.4968 | 0 |
| Fig5AB_case_b | A2 | best_loss | -6 | 1.149 | 0.8681 | 0.5541 | 0 |
| Fig5AB_case_b | A2 | best_loss | -5 | 1.211 | 0.8162 | 0.9158 | 0 |
| Fig5AB_case_b | A2 | best_met | -7 | 1.074 | 0.8582 | 0.502 | 0 |
| Fig5AB_case_b | A2 | best_met | -6 | 1.149 | 0.8428 | 0.5915 | 0 |
| Fig5AB_case_b | A2 | best_met | -5 | 1.211 | 0.7972 | 0.9557 | 0 |
| Fig5AB_case_b | A3 | best_loss | -7 | 1.074 | 0.8826 | 0.4967 | 0 |
| Fig5AB_case_b | A3 | best_loss | -6 | 1.149 | 0.8807 | 0.554 | 0 |
| Fig5AB_case_b | A3 | best_loss | -5 | 1.211 | 0.8234 | 0.8891 | 0 |
| Fig5AB_case_b | A3 | best_met | -7 | 1.074 | 0.8582 | 0.504 | 0 |
| Fig5AB_case_b | A3 | best_met | -6 | 1.149 | 0.8681 | 0.5548 | 0 |
| Fig5AB_case_b | A3 | best_met | -5 | 1.211 | 0.8132 | 0.9158 | 0 |
| Fig5AB_case_b | B | best_loss | -7 | 1.074 | 0.8843 | 0.4968 | 0 |
| Fig5AB_case_b | B | best_loss | -6 | 1.149 | 0.8681 | 0.5541 | 0 |
| Fig5AB_case_b | B | best_loss | -5 | 1.211 | 0.8223 | 0.8891 | 0 |
| Fig5AB_case_b | B | best_met | -7 | 1.074 | 0.8843 | 0.4968 | 0 |
| Fig5AB_case_b | B | best_met | -6 | 1.149 | 0.8681 | 0.5541 | 0 |
| Fig5AB_case_b | B | best_met | -5 | 1.211 | 0.8223 | 0.8891 | 0 |

- ratio = 予測の早い山の比、target_ratio = 目標の比、lag = t50 の予測 − 目標（s）。V の同じ指標は shape.csv（記述。判定には使わない）。

## V の形（記述）

| panel | setting | rule | c | target_ratio | ratio | lag | n_lag_undefined |
|---|---|---|---|---|---|---|---|
| Fig1D | current | best_loss | -7 | 1.733 | 1.807 | -0.3139 | 0 |
| Fig1D | current | best_loss | -6 | 2.812 | 2.503 | -0.217 | 0 |
| Fig1D | current | best_loss | -5 | 1.739 | 2.13 | -0.0226 | 0 |
| Fig1D | current | best_met | -7 | 1.733 | 1.807 | -0.3139 | 0 |
| Fig1D | current | best_met | -6 | 2.812 | 2.503 | -0.217 | 0 |
| Fig1D | current | best_met | -5 | 1.739 | 2.13 | -0.0226 | 0 |
| Fig1D | A1 | best_loss | -7 | 1.733 | 1.807 | -0.3139 | 0 |
| Fig1D | A1 | best_loss | -6 | 2.812 | 2.503 | -0.217 | 0 |
| Fig1D | A1 | best_loss | -5 | 1.739 | 2.13 | -0.0226 | 0 |
| Fig1D | A1 | best_met | -7 | 1.733 | 1.385 | -0.6703 | 0 |
| Fig1D | A1 | best_met | -6 | 2.812 | 1.396 | -0.6171 | 0 |
| Fig1D | A1 | best_met | -5 | 1.739 | 1.34 | -0.3119 | 0 |
| Fig1D | A2 | best_loss | -7 | 1.733 | 1.807 | -0.3139 | 0 |
| Fig1D | A2 | best_loss | -6 | 2.812 | 2.503 | -0.217 | 0 |
| Fig1D | A2 | best_loss | -5 | 1.739 | 2.13 | -0.0226 | 0 |
| Fig1D | A2 | best_met | -7 | 1.733 | 1.385 | -0.6703 | 0 |
| Fig1D | A2 | best_met | -6 | 2.812 | 1.396 | -0.6171 | 0 |
| Fig1D | A2 | best_met | -5 | 1.739 | 1.34 | -0.3119 | 0 |
| Fig1D | A3 | best_loss | -7 | 1.733 | 1.807 | -0.3139 | 0 |
| Fig1D | A3 | best_loss | -6 | 2.812 | 2.503 | -0.2169 | 0 |
| Fig1D | A3 | best_loss | -5 | 1.739 | 2.13 | -0.0226 | 0 |
| Fig1D | A3 | best_met | -7 | 1.733 | 1.802 | -0.3268 | 0 |
| Fig1D | A3 | best_met | -6 | 2.812 | 2.403 | -0.2439 | 0 |
| Fig1D | A3 | best_met | -5 | 1.739 | 2.059 | -0.04533 | 0 |
| Fig1D | B | best_loss | -7 | 1.733 | 1.807 | -0.3139 | 0 |
| Fig1D | B | best_loss | -6 | 2.812 | 2.503 | -0.217 | 0 |
| Fig1D | B | best_loss | -5 | 1.739 | 2.13 | -0.0226 | 0 |
| Fig1D | B | best_met | -7 | 1.733 | 1.807 | -0.3139 | 0 |
| Fig1D | B | best_met | -6 | 2.812 | 2.503 | -0.217 | 0 |
| Fig1D | B | best_met | -5 | 1.739 | 2.13 | -0.0226 | 0 |
| Fig5AB_case_b | current | best_loss | -7 | 3.493 | 1.729 | 0.349 | 2 |
| Fig5AB_case_b | current | best_loss | -6 | 1.923 | 2.051 | -0.3124 | 0 |
| Fig5AB_case_b | current | best_loss | -5 | 1.981 | 1.817 | -0.07231 | 0 |
| Fig5AB_case_b | current | best_met | -7 | 3.493 | 1.729 | 0.349 | 2 |
| Fig5AB_case_b | current | best_met | -6 | 1.923 | 2.051 | -0.3124 | 0 |
| Fig5AB_case_b | current | best_met | -5 | 1.981 | 1.817 | -0.07231 | 0 |
| Fig5AB_case_b | A1 | best_loss | -7 | 3.493 | 1.729 | 0.349 | 2 |
| Fig5AB_case_b | A1 | best_loss | -6 | 1.923 | 2.431 | -0.302 | 0 |
| Fig5AB_case_b | A1 | best_loss | -5 | 1.981 | 2.11 | -0.01743 | 0 |
| Fig5AB_case_b | A1 | best_met | -7 | 3.493 | 1.71 | 0.2823 | 2 |
| Fig5AB_case_b | A1 | best_met | -6 | 1.923 | 1.999 | -0.3457 | 0 |
| Fig5AB_case_b | A1 | best_met | -5 | 1.981 | 1.817 | -0.04631 | 0 |
| Fig5AB_case_b | A2 | best_loss | -7 | 3.493 | 1.729 | 0.349 | 2 |
| Fig5AB_case_b | A2 | best_loss | -6 | 1.923 | 2.431 | -0.302 | 0 |
| Fig5AB_case_b | A2 | best_loss | -5 | 1.981 | 2.11 | -0.01743 | 0 |
| Fig5AB_case_b | A2 | best_met | -7 | 3.493 | 1.71 | 0.2823 | 2 |
| Fig5AB_case_b | A2 | best_met | -6 | 1.923 | 1.999 | -0.3457 | 0 |
| Fig5AB_case_b | A2 | best_met | -5 | 1.981 | 1.817 | -0.04631 | 0 |
| Fig5AB_case_b | A3 | best_loss | -7 | 3.493 | 1.729 | 0.349 | 2 |
| Fig5AB_case_b | A3 | best_loss | -6 | 1.923 | 2.431 | -0.302 | 0 |
| Fig5AB_case_b | A3 | best_loss | -5 | 1.981 | 2.11 | -0.007469 | 0 |
| Fig5AB_case_b | A3 | best_met | -7 | 3.493 | 1.627 | 0.349 | 2 |
| Fig5AB_case_b | A3 | best_met | -6 | 1.923 | 1.999 | -0.3312 | 0 |
| Fig5AB_case_b | A3 | best_met | -5 | 1.981 | 1.817 | -0.03632 | 0 |
| Fig5AB_case_b | B | best_loss | -7 | 3.493 | 1.627 | 0.349 | 2 |
| Fig5AB_case_b | B | best_loss | -6 | 1.923 | 1.999 | -0.3457 | 0 |
| Fig5AB_case_b | B | best_loss | -5 | 1.981 | 1.817 | -0.03633 | 0 |
| Fig5AB_case_b | B | best_met | -7 | 3.493 | 1.627 | 0.349 | 2 |
| Fig5AB_case_b | B | best_met | -6 | 1.923 | 1.999 | -0.3457 | 0 |
| Fig5AB_case_b | B | best_met | -5 | 1.981 | 1.817 | -0.03633 | 0 |

## 判定（計画 7 節）

| panel | setting | rule | n_loss | loss_pass | n_ca | ca_pass | n_secondary_folds | secondary_pass | n_cells_improved | n_cells_unreachable | n_cells_undefined | n_problems | loss_verdict | ca_verdict | hold_met_reading |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fig1D | A1 | best_loss | 0 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | C の対象外（A1） |
| Fig1D | A1 | best_met | 0 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | C の対象外（A1） |
| Fig1D | A2 | best_loss | 0 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | 保留しない |
| Fig1D | A2 | best_met | 0 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | 保留しない |
| Fig1D | A3 | best_loss | 0 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | 保留しない |
| Fig1D | A3 | best_met | 0 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | 保留しない |
| Fig1D | B | best_loss | 0 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | 保留しない |
| Fig1D | B | best_met | 0 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | 保留しない |
| Fig5AB_case_b | A1 | best_loss | 2 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | C の対象外（A1） |
| Fig5AB_case_b | A1 | best_met | 1 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | C の対象外（A1） |
| Fig5AB_case_b | A2 | best_loss | 2 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | 保留 |
| Fig5AB_case_b | A2 | best_met | 1 | False | 0 | False | 0 | False | 0 | 0 | 0 | 8 | 満たさない | 満たさない | 保留 |
| Fig5AB_case_b | A3 | best_loss | 2 | False | 1 | False | 0 | False | 2 | 0 | 0 | 8 | 満たさない | 満たさない | 保留 |
| Fig5AB_case_b | A3 | best_met | 2 | False | 1 | False | 0 | False | 2 | 0 | 0 | 8 | 満たさない | 満たさない | 保留 |
| Fig5AB_case_b | B | best_loss | 2 | False | 1 | False | 0 | False | 3 | 0 | 0 | 8 | 満たさない | 満たさない | 保留 |
| Fig5AB_case_b | B | best_met | 2 | False | 1 | False | 0 | False | 3 | 0 | 0 | 8 | 満たさない | 満たさない | 保留 |

- n_loss：損失が現状より相対 1 % 以上低い問題の数。n_ca：Ca の形が改善した問題（3 濃度中 2 以上）の数。n_secondary_folds：2 seed ともに改善した fold の数（4 中 3 以上で secondary_pass）。
- n_cells_unreachable：現状の誤差が両方の必要な幅より小さいセルの数（誤差が 0 になっても通らない。問題 × 濃度）。詳細は unreachable.csv。

### 食い違い（best_loss だけで満たした）の解

なし

### B 対 A3（best_loss、8 節）

| panel | n_b_lower | n_problems | b_lower_pass | median_relative_gain |
|---|---|---|---|---|
| Fig1D | 0 | 8 | False | -1.717e-10 |
| Fig5AB_case_b | 0 | 8 | False | -2.903e-12 |

### 2 seed の間の損失差（参考）

| panel | setting | rule | relative_diff |
|---|---|---|---|
| Fig1D | A1 | best_loss | 0.005296 |
| Fig1D | A1 | best_met | 0.1907 |
| Fig1D | A2 | best_loss | 0.005296 |
| Fig1D | A2 | best_met | 0.1907 |
| Fig1D | A3 | best_loss | 0.005296 |
| Fig1D | A3 | best_met | 0.007392 |
| Fig1D | B | best_loss | 0.005296 |
| Fig1D | B | best_met | 0.005296 |
| Fig1D | current | best_loss | 0.005296 |
| Fig1D | current | best_met | 0.005296 |
| Fig5AB_case_b | A1 | best_loss | 0.01528 |
| Fig5AB_case_b | A1 | best_met | 0.01528 |
| Fig5AB_case_b | A2 | best_loss | 0.01528 |
| Fig5AB_case_b | A2 | best_met | 0.01528 |
| Fig5AB_case_b | A3 | best_loss | 0.00967 |
| Fig5AB_case_b | A3 | best_met | 0.01753 |
| Fig5AB_case_b | B | best_loss | 0.01753 |
| Fig5AB_case_b | B | best_met | 0.01753 |
| Fig5AB_case_b | current | best_loss | 0.01528 |
| Fig5AB_case_b | current | best_met | 0.01528 |

## C：平らさと差分の確認（A2・A3・B の best_loss の終点）

met の裏返り（今の差分と刻み 0.1 倍・10 倍の間。側ごとと、どちらかで）と、met に頼る読みの保留（どちらかでの裏返りが 8 問題中 3 以上）：

| panel | setting | n_flipped_fine | n_flipped_coarse | n_flipped | n_problems | hold_met_reading |
|---|---|---|---|---|---|---|
| Fig1D | A2 | 2 | 2 | 2 | 8 | False |
| Fig1D | A3 | 1 | 1 | 1 | 8 | False |
| Fig1D | B | 1 | 1 | 1 | 8 | False |
| Fig5AB_case_b | A2 | 4 | 4 | 4 | 8 | True |
| Fig5AB_case_b | A3 | 3 | 3 | 3 | 8 | True |
| Fig5AB_case_b | B | 5 | 5 | 5 | 8 | True |

- 保存した q_opt と、今の差分で計算し直した q_opt の最大の相対差：0。特異値・最小の方向の係数・q_opt は singular.csv。

## DE（B）の記録

| problem | panel | outer_fold | seed | de_loss | de_nit | de_nfev | de_evaluations | de_nonfinite | de_success | de_seconds | de_population_sd_max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Fig1D | 1 | 20261211 | 0.3088 | 1000 | 180180 | 180180 | 0 | False | 246.5 | 0.1062 |
| 1 | Fig1D | 1 | 20261212 | 0.3054 | 1000 | 180180 | 180180 | 0 | False | 259.5 | 0.08826 |
| 2 | Fig1D | 2 | 20261211 | 0.2225 | 1000 | 180180 | 180180 | 0 | False | 219.7 | 0.0992 |
| 3 | Fig1D | 2 | 20261212 | 0.22 | 1000 | 180180 | 180180 | 0 | False | 244.9 | 0.1033 |
| 4 | Fig1D | 3 | 20261211 | 0.2115 | 1000 | 180180 | 180180 | 0 | False | 99.32 | 0.1054 |
| 5 | Fig1D | 3 | 20261212 | 0.2138 | 1000 | 180180 | 180180 | 0 | False | 255.8 | 0.1096 |
| 6 | Fig1D | 4 | 20261211 | 0.2516 | 1000 | 180180 | 180180 | 0 | False | 237 | 0.09944 |
| 7 | Fig1D | 4 | 20261212 | 0.2507 | 1000 | 180180 | 180180 | 0 | False | 243.3 | 0.133 |
| 8 | Fig5AB_case_b | 1 | 20261211 | 0.5317 | 1000 | 180180 | 180180 | 0 | False | 192.3 | 0.1416 |
| 9 | Fig5AB_case_b | 1 | 20261212 | 0.5554 | 1000 | 180180 | 180180 | 0 | False | 232.7 | 0.2304 |
| 10 | Fig5AB_case_b | 2 | 20261211 | 0.503 | 1000 | 180180 | 180180 | 0 | False | 198.1 | 0.159 |
| 11 | Fig5AB_case_b | 2 | 20261212 | 0.5029 | 1000 | 180180 | 180180 | 0 | False | 231.6 | 0.1732 |
| 12 | Fig5AB_case_b | 3 | 20261211 | 0.5333 | 1000 | 180180 | 180180 | 0 | False | 184.8 | 0.1862 |
| 13 | Fig5AB_case_b | 3 | 20261212 | 0.5258 | 1000 | 180180 | 180180 | 0 | False | 101.5 | 0.1735 |
| 14 | Fig5AB_case_b | 4 | 20261211 | 0.5765 | 1000 | 180180 | 180180 | 0 | False | 234.6 | 0.1412 |
| 15 | Fig5AB_case_b | 4 | 20261212 | 0.6046 | 1000 | 180180 | 180180 | 0 | False | 240.8 | 0.2207 |

## 失敗・非収束

- 無効な終点（非有限）：4 個。第 2 段の最終終点のうち met でないもの：1731 / 3088。DE の非有限の目的の回数は上の表（de_nonfinite）。

## 限界（計画 9 節）

- 8 問題は 4 fold × 2 seed で、独立な 8 回ではない。fold の間で学習の記録は大きく重なる。
- split_set 1 は格子の選択に使った fold なので、選んだ点の損失は低い方向に偏っている可能性がある。
- 設定の間で、予算・開始点の次元・評価の回数は完全にはそろわない。A3 は段の有無と開始点の次元が同時に変わる。評価の回数は実測して並べる。
- Ca の閾値の検討の途中で、判定の split_set 2〜5 の学習側の予測（seed の幅）を一度見た（外側評価は見ていない）。閾値そのものは split_set 1 だけから作り直した。
- 結論は今の係数の範囲の中に限る。

## 読み（2026-12-08、critic の指摘と追加の確認 results/2026-12-08/optimization_budget_followup/140947 を受けて）

事前の基準（計画 7 節）は、両パネル・全設定・両規則で満たさなかった。ただし計画 8 節の読みは、そのままでは Fig1D にしか当てられない。

**Fig1D（split_set 1 の 8 問題）**
- 現状の 4 開始点・max_nfev 400 の解は、A1・A2・A3・B が見つけた最良の解と同じ点だった（損失が一致し、座標の差 max |Δu| ≤ 1e-4）。DE だけでも trf 後の 0.9〜2.1 % 上まで来ていた。
- この 8 問題では、開始点・予算・2 段式・探索の方法を増やしても損失も Ca の形も変わらない。Ca の早い山が出ないのは、最適化の量のせいではない。
- 最良の解は τ_m 下限・γ_z 上限・χ_zm 上限に張り付いている。張り付いた係数はすべて、範囲の外へ動くと損失が下がる向きの勾配を持つ（24/24）。勾配は小さい（u 座標で 0.003〜0.027）が、範囲の端は効いている。そのため「構造の限界」とは言えない。言えるのは「今の範囲の中では、最適化の量によらない」まで。

**Fig5AB 案 B（split_set 1 の 8 問題）**
- 6 問題では、現状の解が最良の解と同じ点だった。
- 2 問題では、現状の 4 開始点が最良の谷に届いていなかった（損失 3.3 %・8.7 % 改善、座標も大きく違う）。この 2 問題では Ca の t50 の遅れが 0.5〜0.6 s 縮んだが、早い山の比は目標に届かない（10⁻⁶ で 0.88 と目標 1.14）。
- 「今の予算で最良の谷にほぼ届いている」は 6/8 で成り立ち、2/8 では成り立たない。
- 張り付いた係数（τ_m 下限・χ_zm 上限、2 問題で s 下限）は、すべて外向きの勾配が正（16/16）。

**met（q_opt ≤ 1e-6）について**
- 差分の刻みを 0.1 倍・10 倍にすると、met だった解はすべて met でなくなった。同じ点でも q_opt は設定により 1e-7〜1e-3 と変わる。
- A1（400）と A2（2,000）の終点は損失・q_opt とも同じで、予算を増やしても trf は進まなかった。met でない解は、予算で止まったのではなく、trf がその先へ進めなくなったもの。定常点に達したとは言えない。
- 64 開始点では、Fig1D の best_met が 8 問題中 6 で、best_loss より損失の高い解を選んだ。met の判定は、代表解の選び方として信頼できない。

**計画の外の事実：本評価の代表解**
- 判定の split_set 2〜5 で、代表解の損失が同じ仕事の 4 開始点の最良より 1 % 以上高い仕事：Fig1D main_r3 33/80（最大 56 %）、oneway_r3 0、kq_zero_r3 0、g5_r3 3、direct_r3 2。Fig5AB 案 B main_r3 6/80、oneway 1、kq_zero 0、g5 5、direct 2。
- この偏りは main に不利に働く。本評価の H1・H2 の判定は、main の優位を支持しない側に偏っていた可能性がある。損失は学習側のもので、評価側の J への影響は計算していない。
- 規則を変えて判定をやり直すかは、利用者の判断に回す（結果を見たあとの変更なので、行う場合は逸脱として記録し、今の判定は差し替えずに並べる）。

**支持しないこと**
- 大域最適に届いたこと。谷の幅（35〜50）は、同じ境界面に多くの終点が着いたことも含む。
- 構造の限界。範囲の端が効いているので、範囲の限界と区別できない。
- 目的関数の側の説明（早い山が損失にほとんど効かないので、損失を下げても山が出ない）は確かめていない。

**限界**
- split_set 1 の 4 fold × 2 seed だけ。B も最後は同じ trf と範囲を通る。
