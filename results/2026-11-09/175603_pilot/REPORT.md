# pilot

凍結した B1 pilot の設定（旧 experiments/reservoir_ca_b1/configs/pilot.json と同じ数値）。β は train 内の検証で選ぶ。

- config: `configs/pilot.json`（全文は config.json）
- 実行: 2026-11-09 17:56:13、10 s
- β = 1（候補 [1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]）
- Ca: θ = 3.392, σ = 0.4472, G0 = 1000, τC = 2.854 s, τK = 0.4 s
- 採用した解の境界: g0、全開始点の終了状態 > 0: True
- 保存したモデルを読み直した予測が一致: True
- 注意: test（10⁻⁷）は旧リポジトリの pilot・探索で既に評価済み。この結果を見て設定を変えたら、test は独立な評価ではなくなる

## test

```
 log10_c channel  mse_to_mean  individual_rmse_median  peak_observed_mean  peak_predicted
      -7 voltage      0.05156                  0.4565               1.252          0.8914
      -7 calcium        2.002                   2.101               7.794           5.392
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
