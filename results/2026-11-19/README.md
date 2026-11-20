# 2026-11-19 の実行結果

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 05:16:54 | [v_beta_tradeoff/](v_beta_tradeoff/)（最後の実行 051654） | 同じ目標（R_end）での β による in-sample と LOCO の山の対応（docs/v_beta_tradeoff_plan.md 第 3 版） | 完了 |
| 09:43:24 | [v_beta_fine_grid/](v_beta_fine_grid/)（最後の実行 094324） | β 格子の局所的な細分化（100 等分）による両立領域の取りこぼしの点検（docs/v_beta_fine_grid_plan.md 第 3 版） | 完了 |
| 09:47:24 | [v_gain_scaling/](v_gain_scaling/)（最後の実行 094724） | 倍率だけを変えたときのピーク適合と保持予測の対応（docs/v_gain_scaling_plan.md 第 2 版） | 完了 |
| 10:01:00 | [v_joint_leak_gain_trial/](v_joint_leak_gain_trial/)（最後の実行 100100） | 既存の同時探索の Sobol の点への、in-sample と seed ごとの 10⁻⁶ のピーク診断（docs/v_joint_leak_gain_plan.md） | 完了 |
| 10:03:58 | [v_joint_leak_gain/](v_joint_leak_gain/)（最後の実行 100358） | 既存の同時探索の Sobol の点への、in-sample と seed ごとの 10⁻⁶ のピーク診断（docs/v_joint_leak_gain_plan.md） | 完了 |
| 10:41:05 | [v_joint_leak_gain_collect/](v_joint_leak_gain_collect/)（最後の実行 104105） | v_joint_leak_gain（results/2026-11-19/v_joint_leak_gain/100358）の集約：in-sample と seed ごとの 10⁻⁶ のピーク診断 | 完了 |

- v_beta_tradeoff の経緯：1 回目は時間上限（900 秒）で途中停止（出力なし）、2 回目は 062052 との R600 照合の不一致（多スレッドの BLAS、山 4.4e-7）で停止（出力なし）。3 回目（051654）でスレッド数を 1 に固定し、照合が通って完了。REPORT.md の 0 節。
- v_joint_leak_gain_trial（100100）と、v_joint_leak_gain_collect の 100559 は、試走（各系列・構造 2 点）とその集約。本報告には使わない。本計算 100358 は、利用者の指示で本セッションから nohup で実行した（36 分）。
