# 探し方の確認：開始点 64（Fig5AB 案 A）

- 計画：docs/search_coverage_check_plan.md 第 3 版。元の本評価の設定のまま、開始点の数だけ 4 → 64（Sobol。先頭 4 点は元の 4 開始点）。評価のスクリプトは変えていない。
- 結果フォルダ：results/2026-12-09/search_coverage_check/225619。引数：dataset fig5_a、processes 18、smoke False。設定：configs/fig5_coupled_evaluation.json、第 1 段：results/2026-12-03/coupled_search/121543、元の結果：results/2026-12-09/representative_rule_sensitivity/104235。コードの sha256 は config.json。
- 仕事：400 個（モデル 5 × fold 16（判定の split_set [2, 3, 4, 5]）× seed 5）。seed [20261221, 20261222, 20261223, 20261224, 20261225]。全体の壁時計 4538 s。
- 条件：開始点 64、max_nfev 400、継続 1 回、w の罰則 β・E の倍率は元の config。代表解は best_loss（主）と best_met。
- 保存：endpoints.csv（全終点、評価側の X・係数つき）、best_loss/・best_met/（本評価と同じ形）、first_starts.csv（先頭 4 終点の照合）。

## モデルごと（best_loss の代表解）

| model | n_jobs | seconds_median | seconds_max | j_v_median | j_ca_median | met_fraction | at_bound_mean | nonfinite_evaluations | nonfinite_stops |
|---|---|---|---|---|---|---|---|---|---|
| main | 80 | 117.3 | 311.3 | 2.321 | 0.4735 | 0.5625 | 3.35 | 0 | 1 |
| oneway | 80 | 62.01 | 182.5 | 2.326 | 0.4803 | 0.5625 | 2.6 | 0 | 0 |
| kq_zero | 80 | 64.98 | 177.8 | 2.327 | 0.4803 | 0.625 | 3.325 | 0 | 0 |
| g5 | 80 | 521 | 977.5 | 2.322 | 0.5374 | 0.3875 | 1.95 | 0 | 0 |
| direct | 80 | 231 | 472.2 | 2.367 | 0.5178 | 0.25 | 3.7 | 0 | 1 |

## 先頭 4 終点の元の結果との照合

- 400 仕事、最大相対差 0、許容 1e-09 を超えた仕事 0（除外していない。一覧は first_starts.csv）。
