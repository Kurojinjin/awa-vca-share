# 探し方の確認：開始点 64（Fig1D）

- 計画：docs/search_coverage_check_plan.md 第 3 版。元の本評価の設定のまま、開始点の数だけ 4 → 64（Sobol。先頭 4 点は元の 4 開始点）。評価のスクリプトは変えていない。
- 結果フォルダ：results/2026-12-09/search_coverage_check/214527。引数：dataset fig1d、processes 18、smoke False。設定：configs/coupled_evaluation.json、第 1 段：results/2026-12-03/coupled_search/121543、元の結果：results/2026-12-09/representative_rule_sensitivity/093744。コードの sha256 は config.json。
- 仕事：400 個（モデル 5 × fold 16（判定の split_set [2, 3, 4, 5]）× seed 5）。seed [20261221, 20261222, 20261223, 20261224, 20261225]。全体の壁時計 4247 s。
- 条件：開始点 64、max_nfev 400、継続 1 回、w の罰則 β・E の倍率は元の config。代表解は best_loss（主）と best_met。
- 保存：endpoints.csv（全終点、評価側の X・係数つき）、best_loss/・best_met/（本評価と同じ形）、first_starts.csv（先頭 4 終点の照合）。

## モデルごと（best_loss の代表解）

| model | n_jobs | seconds_median | seconds_max | j_v_median | j_ca_median | met_fraction | at_bound_mean | nonfinite_evaluations | nonfinite_stops |
|---|---|---|---|---|---|---|---|---|---|
| main | 80 | 111.8 | 258.1 | 0.4601 | 0.318 | 0.225 | 2.688 | 0 | 0 |
| oneway | 80 | 66.09 | 127.7 | 0.5129 | 0.3474 | 0.8375 | 2.388 | 0 | 0 |
| kq_zero | 80 | 58.64 | 123.5 | 0.5219 | 0.3066 | 0.85 | 3.013 | 0 | 0 |
| g5 | 80 | 501 | 1032 | 0.4936 | 0.3238 | 0.4125 | 2.062 | 0 | 0 |
| direct | 80 | 187.1 | 350.2 | 0.4605 | 0.3155 | 0.3125 | 2.675 | 0 | 0 |

## 先頭 4 終点の元の結果との照合

- 400 仕事、最大相対差 0、許容 1e-09 を超えた仕事 0（除外していない。一覧は first_starts.csv）。
