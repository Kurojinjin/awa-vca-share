# search_selected

旧リポジトリのハイパラ探索（V だけの S1、256 候補 × 5 seed × 4 fold）で選ばれた組（候補 1）。β = 10 は探索で選んだ値で固定（train 内で選び直さない）。seed 20261109 は探索の 5 seed の 1 つ目。他の数値は pilot と同じ。

- config: `configs/search_selected.json`（全文は config.json）
- 実行: 2026-11-09 17:56:24、10 s
- β = 10（候補 [10.0]）
- Ca: θ = 3.231, σ = 0.3984, G0 = 1000, τC = 3.267 s, τK = 0.4 s
- 採用した解の境界: g0、全開始点の終了状態 > 0: True
- 保存したモデルを読み直した予測が一致: True
- 注意: test（10⁻⁷）は旧リポジトリの pilot・探索で既に評価済み。この結果を見て設定を変えたら、test は独立な評価ではなくなる

## test

```
 log10_c channel  mse_to_mean  individual_rmse_median  peak_observed_mean  peak_predicted
      -7 voltage      0.05214                  0.4753               1.252           1.092
      -7 calcium        1.766                   2.126               7.794           4.891
```

## train の平均だけから作った参照（test）

```
 log10_c channel                reference  mse_to_mean  individual_rmse_median
      -7 voltage       nearest_train_mean      0.07096                  0.4421
      -7 voltage interpolated_train_means      0.05791                  0.4631
      -7 calcium       nearest_train_mean        4.585                   1.235
      -7 calcium interpolated_train_means        0.191                   2.015
```

全濃度の指標は metrics.csv、局面別の残差は phase_residuals.csv、図は figures/。
