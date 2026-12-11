# 探し方の確認（別系統の参照）

- 計画：docs/search_coverage_check_plan.md 第 3 版 11.3 (a)・11.8。analyses/search_checks/optimization_budget.py の A3・B を 5 モデルに広げた。
- 結果フォルダ：results/2026-12-10/search_reference_check/224841。引数：processes 18、datasets ['fig5_b']、models ['main']、problems（split_set）[2, 3, 4, 5]、outer_folds [1, 2, 3, 4]、smoke False。全体の壁時計 388 s。コードの sha256 は config.json。
- 問題：16 個（データ ['fig5_b'] × split_set [2, 3, 4, 5] × outer fold [1, 2, 3, 4] × モデル ['main']）、seed 20261221、r = 3。
- 条件：A3 = 第 2 段だけ・Sobol 64 点・max_nfev 2000。B = DE（rand1bin、tol 0、popsize 15、maxiter 1000、polish なし）→ trf max_nfev 2000。

## 問題ごとの最良の学習損失（有効な終点）

| dataset | model | split_set | outer_fold | A3 | B |
|---|---|---|---|---|---|
| fig5_b | main | 2 | 1 | 0.58202 | 0.58202 |
| fig5_b | main | 2 | 2 | 0.53959 | 0.53959 |
| fig5_b | main | 2 | 3 | 0.48785 | 0.48785 |
| fig5_b | main | 2 | 4 | 0.44555 | 0.44555 |
| fig5_b | main | 3 | 1 | 0.53527 | 0.53527 |
| fig5_b | main | 3 | 2 | 0.55509 | 0.55509 |
| fig5_b | main | 3 | 3 | 0.48526 | 0.48526 |
| fig5_b | main | 3 | 4 | 0.42179 | 0.42179 |
| fig5_b | main | 4 | 1 | 0.54483 | 0.54504 |
| fig5_b | main | 4 | 2 | 0.488 | 0.488 |
| fig5_b | main | 4 | 3 | 0.52557 | 0.52557 |
| fig5_b | main | 4 | 4 | 0.58105 | 0.58105 |
| fig5_b | main | 5 | 1 | 0.44967 | 0.44967 |
| fig5_b | main | 5 | 2 | 0.55895 | 0.55895 |
| fig5_b | main | 5 | 3 | 0.51658 | 0.51658 |
| fig5_b | main | 5 | 4 | 0.54833 | 0.54833 |

## DE の記録

| dataset | model | split_set | outer_fold | seed | method | start | de_loss | de_nit | de_nfev | de_evaluations | de_nonfinite | de_success | de_seconds | de_population_sd_max | n_free |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fig5_b | main | 2 | 1 | 20261221 | B | 0 | 0.6097 | 1000 | 180180 | 180180 | 0 | False | 213.5 | 0.1588 | 12 |
| fig5_b | main | 2 | 2 | 20261221 | B | 0 | 0.5523 | 1000 | 180180 | 180180 | 0 | False | 191.4 | 0.1682 | 12 |
| fig5_b | main | 2 | 3 | 20261221 | B | 0 | 0.4936 | 1000 | 180180 | 180180 | 0 | False | 253.5 | 0.1276 | 12 |
| fig5_b | main | 2 | 4 | 20261221 | B | 0 | 0.4495 | 1000 | 180180 | 180180 | 0 | False | 119.1 | 0.1024 | 12 |
| fig5_b | main | 3 | 1 | 20261221 | B | 0 | 0.5659 | 1000 | 180180 | 180180 | 0 | False | 114.5 | 0.1741 | 12 |
| fig5_b | main | 3 | 2 | 20261221 | B | 0 | 0.5709 | 1000 | 180180 | 180180 | 0 | False | 201.8 | 0.1758 | 12 |
| fig5_b | main | 3 | 3 | 20261221 | B | 0 | 0.4886 | 1000 | 180180 | 180180 | 0 | False | 202.5 | 0.1261 | 12 |
| fig5_b | main | 3 | 4 | 20261221 | B | 0 | 0.426 | 1000 | 180180 | 180180 | 0 | False | 113.6 | 0.09166 | 12 |
| fig5_b | main | 4 | 1 | 20261221 | B | 0 | 0.5648 | 1000 | 180180 | 180180 | 0 | False | 228.3 | 0.1403 | 12 |
| fig5_b | main | 4 | 2 | 20261221 | B | 0 | 0.4928 | 1000 | 180180 | 180180 | 0 | False | 188.5 | 0.1244 | 12 |
| fig5_b | main | 4 | 3 | 20261221 | B | 0 | 0.5436 | 1000 | 180180 | 180180 | 0 | False | 128.6 | 0.1777 | 12 |
| fig5_b | main | 4 | 4 | 20261221 | B | 0 | 0.5974 | 1000 | 180180 | 180180 | 0 | False | 231 | 0.1529 | 12 |
| fig5_b | main | 5 | 1 | 20261221 | B | 0 | 0.457 | 1000 | 180180 | 180180 | 0 | False | 134 | 0.1133 | 12 |
| fig5_b | main | 5 | 2 | 20261221 | B | 0 | 0.5689 | 1000 | 180180 | 180180 | 0 | False | 164.9 | 0.1246 | 12 |
| fig5_b | main | 5 | 3 | 20261221 | B | 0 | 0.5338 | 1000 | 180180 | 180180 | 0 | False | 209.5 | 0.1773 | 12 |
| fig5_b | main | 5 | 4 | 20261221 | B | 0 | 0.576 | 1000 | 180180 | 180180 | 0 | False | 220.2 | 0.1805 | 12 |

- 全終点は endpoints.csv（A3 は開始点ごと、B は 1 終点）。参照 = A3・B・本評価の 64 開始点の学習損失最小は、analyses/search_checks/sufficiency_summary.py で作る。
