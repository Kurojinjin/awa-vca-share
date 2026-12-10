# 探し方の確認：開始点 64（Fig5AB 案 B）

- 計画：docs/search_coverage_check_plan.md 第 3 版。元の本評価の設定のまま、開始点の数だけ 4 → 64（Sobol。先頭 4 点は元の 4 開始点）。評価のスクリプトは変えていない。
- 結果フォルダ：results/2026-12-10/search_coverage_check/001203。引数：dataset fig5_b、processes 18、smoke False。設定：configs/fig5_coupled_evaluation.json、第 1 段：results/2026-12-04/fig5_coupled_search/141606、元の結果：results/2026-12-09/representative_rule_sensitivity/104858。コードの sha256 は config.json。
- 仕事：400 個（モデル 5 × fold 16（判定の split_set [2, 3, 4, 5]）× seed 5）。seed [20261221, 20261222, 20261223, 20261224, 20261225]。全体の壁時計 4983 s。
- 条件：開始点 64、max_nfev 400、継続 1 回、w の罰則 β・E の倍率は元の config。代表解は best_loss（主）と best_met。
- 保存：endpoints.csv（全終点、評価側の X・係数つき）、best_loss/・best_met/（本評価と同じ形）、first_starts.csv（先頭 4 終点の照合）。

## モデルごと（best_loss の代表解）

| model | n_jobs | seconds_median | seconds_max | j_v_median | j_ca_median | met_fraction | at_bound_mean | nonfinite_evaluations | nonfinite_stops |
|---|---|---|---|---|---|---|---|---|---|
| main | 80 | 176.6 | 674.1 | 2.288 | 0.4955 | 0.5125 | 2.05 | 0 | 1 |
| oneway | 80 | 71.82 | 208.9 | 2.21 | 0.4617 | 0.7875 | 2.438 | 0 | 0 |
| kq_zero | 80 | 95.83 | 225.8 | 2.285 | 0.4494 | 0.975 | 2.175 | 0 | 0 |
| g5 | 80 | 535.6 | 869.7 | 2.237 | 0.4878 | 0.65 | 1.175 | 0 | 1 |
| direct | 80 | 213.4 | 735.5 | 2.366 | 0.4936 | 0.55 | 3.25 | 0 | 1 |

## 先頭 4 終点の元の結果との照合

- 400 仕事、最大相対差 0、許容 1e-09 を超えた仕事 0（除外していない。一覧は first_starts.csv）。
