# Fig1D で学習した無調整の予測と Fig5AB の N2 の平均波形の比較

スクリプト：`fig5_n2_transfer.py`。計画：`docs/fig5_transfer_plan.md`（SHA-256 c81721ee1293…、写しを同じフォルダに保存）。この REPORT は条件と数値だけを書く。

## 1. 条件

- 予測：`results/2026-11-10/162034_ca_weight_compare/held_predictions.csv`（重み individual・concentration、候補 gated・direct、T100 の 3 探索 × 5 seed と B1）。新しい推定はしていない。
- Fig5AB：N2 の 10⁻⁹・10⁻⁸・10⁻⁶・10⁻⁵ の 96 記録（role = transfer）。10⁻⁷ と濃度 0 は使っていない。
- MSE：全 600 フレームが主。10〜30 s と局面ごとは transfer_metrics.csv。形の記述：10〜30 s の Pearson の相関。単位 (%ΔF/F0)²。
- 括弧の外が T100 15 設定の中央値、括弧内が [最小, 最大]。B1 は別の列。設定は独立でない（主の単位は fold）。
- 低応答の印は、特徴量を安定に記述できるかを決める操作上の規則で、応答の有無の判定ではない。比（予測 ÷ 実測）は、実測が低応答の印か 0 以下なら未定義。Fig1D の 4.5 Hz の成分は補正も除外もしていない。

## 2. 照合

| 照合 | 行数 | 通過した行数 | 結果 |
|---|---|---|---|
| individual_arm | 4 | 4 | 通過 |
| saved_mse | 256 | 256 | 通過 |
| units | 4 | 4 | 通過 |
| voltage | 64 | 64 | 通過 |

- 単位の照合（最大の絶対差）：0。a の最大の絶対差：0。b の最大の相対差：0。d の最大の相対差：0。

## 3. Fig5AB と Fig1D の held の実測の平均

| チャネル | log10 c | Fig5 n | Fig5 peak |  | Fig1D n | Fig1D peak |  | 標本変動（全 600） | 標本変動（10〜30 s） |
|---|---|---|---|---|---|---|---|---|---|
| voltage | -9 | 18 | 0.496 |  | 8 | 0.0507 | 低応答の印 | 0.0341 | 0.0314 |
| voltage | -8 | 30 | 0.336 |  | 16 | 0.672 |  | 0.00862 | 0.00908 |
| voltage | -6 | 29 | 0.755 |  | 8 | 2.59 |  | 0.00916 | 0.0108 |
| voltage | -5 | 19 | 1.06 |  | 16 | 1.85 |  | 0.0341 | 0.0422 |
| calcium | -9 | 18 | 0.284 | 低応答の印 | 8 | -0.0264 | 低応答の印 | 0.113 | 0.139 |
| calcium | -8 | 30 | 0.595 | 低応答の印 | 16 | 1.53 |  | 0.0828 | 0.084 |
| calcium | -6 | 29 | 8.57 |  | 8 | 13.8 |  | 0.894 | 1.31 |
| calcium | -5 | 19 | 9.83 |  | 16 | 18.1 |  | 1.44 | 2.13 |

## 4. calcium：設定の分布（T100 15 設定）と B1

| 重み | 候補 | log10 c | Fig5 MSE（全 600） | Fig1D held の MSE | Fig5 Pearson | Fig1D held の Pearson | B1 Fig5 MSE | B1 Fig1D MSE |
|---|---|---|---|---|---|---|---|---|
| individual | gated | -9 | 0.164 [0.117, 0.289] | 0.792 [0.488, 1.34] | -0.156 [-0.723, 0.244] | 0.00901 [-0.732, 0.567] | 0.212 | 0.608 |
| individual | direct | -9 | 3.05 [0.683, 8.5] | 1.26 [0.607, 5.05] | 0.49 [-0.0594, 0.668] | -0.244 [-0.716, 0.629] | 2.73 | 1.18 |
| individual | gated | -8 | 0.403 [0.0835, 1.08] | 0.319 [0.128, 0.739] | 0.637 [0.519, 0.824] | 0.89 [0.832, 0.921] | 0.551 | 0.291 |
| individual | direct | -8 | 1.42 [0.741, 3.09] | 0.867 [0.318, 2.21] | 0.695 [0.441, 0.902] | 0.896 [0.549, 0.952] | 1.2 | 0.78 |
| individual | gated | -6 | 2.03 [1.27, 13.4] | 3.31 [2.69, 21.2] | 0.942 [0.918, 0.969] | 0.848 [0.811, 0.93] | 1.23 | 2.84 |
| individual | direct | -6 | 1.92 [1.13, 2.8] | 0.966 [0.804, 2.11] | 0.95 [0.913, 0.963] | 0.956 [0.944, 0.974] | 2.09 | 1.06 |
| individual | gated | -5 | 16.2 [4.59, 42.4] | 5.37 [2.77, 18.8] | 0.811 [0.798, 0.86] | 0.919 [0.903, 0.952] | 16.2 | 4.81 |
| individual | direct | -5 | 5.21 [3.07, 9.25] | 2.1 [1.45, 4.41] | 0.937 [0.873, 0.958] | 0.978 [0.917, 0.99] | 4.83 | 2.1 |
| concentration | gated | -9 | 0.161 [0.118, 0.305] | 0.806 [0.473, 1.38] | -0.237 [-0.724, 0.243] | 0.0112 [-0.729, 0.568] | 0.221 | 0.594 |
| concentration | direct | -9 | 2.62 [0.66, 13.9] | 1.15 [0.438, 9.3] | 0.482 [-0.162, 0.671] | -0.315 [-0.72, 0.719] | 2.93 | 1.13 |
| concentration | gated | -8 | 0.342 [0.0835, 0.921] | 0.272 [0.134, 0.646] | 0.649 [0.55, 0.829] | 0.894 [0.83, 0.944] | 0.51 | 0.276 |
| concentration | direct | -8 | 1.52 [0.739, 3.51] | 0.932 [0.304, 2.64] | 0.69 [0.475, 0.899] | 0.871 [0.619, 0.953] | 1.13 | 0.744 |
| concentration | gated | -6 | 2.33 [1.25, 12.9] | 3.33 [2.82, 20.5] | 0.942 [0.919, 0.969] | 0.85 [0.813, 0.93] | 1.54 | 2.85 |
| concentration | direct | -6 | 1.92 [1.08, 2.76] | 0.989 [0.856, 1.84] | 0.946 [0.907, 0.962] | 0.955 [0.937, 0.974] | 2.07 | 1.06 |
| concentration | gated | -5 | 13.6 [4.39, 32.7] | 4.71 [2.69, 13.1] | 0.817 [0.806, 0.863] | 0.921 [0.905, 0.951] | 13.8 | 4.16 |
| concentration | direct | -5 | 5.24 [3.06, 9.45] | 2.22 [1.48, 4.04] | 0.941 [0.886, 0.961] | 0.978 [0.925, 0.991] | 3.38 | 2.82 |

## 5. voltage：設定の分布（T100 15 設定）と B1

| 重み | 候補 | log10 c | Fig5 MSE（全 600） | Fig1D held の MSE | Fig5 Pearson | Fig1D held の Pearson | B1 Fig5 MSE | B1 Fig1D MSE |
|---|---|---|---|---|---|---|---|---|
| none | none | -9 | 0.154 [0.0944, 0.266] | 0.0396 [0.022, 0.073] | 0.3 [-0.279, 0.566] | 0.24 [-0.23, 0.52] | 0.19 | 0.0254 |
| none | none | -8 | 0.036 [0.0255, 0.0714] | 0.0184 [0.0151, 0.0329] | 0.508 [0.44, 0.652] | 0.869 [0.795, 0.902] | 0.0395 | 0.014 |
| none | none | -6 | 0.0906 [0.073, 0.106] | 0.0439 [0.0373, 0.0506] | 0.894 [0.871, 0.905] | 0.916 [0.899, 0.931] | 0.0955 | 0.0428 |
| none | none | -5 | 0.0846 [0.0597, 0.114] | 0.0381 [0.0304, 0.0484] | 0.933 [0.913, 0.943] | 0.953 [0.932, 0.966] | 0.084 | 0.0355 |

## 6. 参照・対照・標本変動（Fig5AB の平均波形に対する MSE（全 600）、Pearson）

| 種類 | 名前 | チャネル | log10 c | Fig5 MSE | Fig5 Pearson | Fig1D held の MSE |
|---|---|---|---|---|---|---|
| train3 の参照 | nearest | voltage | -9 | 0.148 | -0.214 | 0.139 |
| train3 の参照 | pooled_train3 | voltage | -9 | 0.235 | -0.346 | 0.289 |
| train3 の参照 | pooled_train3_individual | voltage | -9 | 0.225 | -0.344 | 0.267 |
| train3 の参照 | zero | voltage | -9 | 0.131 | —（zero_variance） | 0.0361 |
| train3 の参照 | nearest | voltage | -8 | 0.0513 | 0.19 | 0.139 |
| train3 の参照 | pooled_train3 | voltage | -8 | 0.0896 | 0.582 | 0.0432 |
| train3 の参照 | pooled_train3_individual | voltage | -8 | 0.122 | 0.57 | 0.0588 |
| train3 の参照 | interp | voltage | -8 | 0.0244 | 0.622 | 0.0449 |
| train3 の参照 | zero | voltage | -8 | 0.00735 | —（zero_variance） | 0.0692 |
| train3 の参照 | nearest | voltage | -6 | 0.153 | 0.85 | 0.0626 |
| train3 の参照 | pooled_train3 | voltage | -6 | 0.0479 | 0.864 | 0.134 |
| train3 の参照 | pooled_train3_individual | voltage | -6 | 0.0453 | 0.877 | 0.101 |
| train3 の参照 | interp | voltage | -6 | 0.081 | 0.877 | 0.0564 |
| train3 の参照 | zero | voltage | -6 | 0.0749 | —（zero_variance） | 0.306 |
| train3 の参照 | nearest | voltage | -5 | 0.0927 | 0.877 | 0.0626 |
| train3 の参照 | pooled_train3 | voltage | -5 | 0.0363 | 0.86 | 0.129 |
| train3 の参照 | pooled_train3_individual | voltage | -5 | 0.036 | 0.845 | 0.131 |
| train3 の参照 | zero | voltage | -5 | 0.104 | —（zero_variance） | 0.308 |
| train3 の参照 | nearest | calcium | -9 | 0.604 | -0.539 | 1.2 |
| train3 の参照 | pooled_train3 | calcium | -9 | 15.6 | -0.458 | 19.6 |
| train3 の参照 | pooled_train3_individual | calcium | -9 | 14.7 | -0.464 | 18.5 |
| train3 の参照 | zero | calcium | -9 | 0.129 | —（zero_variance） | 0.837 |
| train3 の参照 | nearest | calcium | -8 | 1.07 | 0.319 | 1.2 |
| train3 の参照 | pooled_train3 | calcium | -8 | 12.2 | 0.59 | 9.72 |
| train3 の参照 | pooled_train3_individual | calcium | -8 | 18.2 | 0.585 | 15.2 |
| train3 の参照 | interp | calcium | -8 | 1.42 | 0.585 | 0.596 |
| train3 の参照 | zero | calcium | -8 | 0.0835 | —（zero_variance） | 0.497 |
| train3 の参照 | nearest | calcium | -6 | 11.3 | 0.961 | 5.89 |
| train3 の参照 | pooled_train3 | calcium | -6 | 3.03 | 0.954 | 6.05 |
| train3 の参照 | pooled_train3_individual | calcium | -6 | 1.78 | 0.959 | 3.81 |
| train3 の参照 | interp | calcium | -6 | 2.27 | 0.963 | 0.845 |
| train3 の参照 | zero | calcium | -6 | 13.7 | —（zero_variance） | 21.5 |
| train3 の参照 | nearest | calcium | -5 | 2.34 | 0.947 | 5.89 |
| train3 の参照 | pooled_train3 | calcium | -5 | 12.7 | 0.925 | 27.5 |
| train3 の参照 | pooled_train3_individual | calcium | -5 | 14.3 | 0.921 | 30.2 |
| train3 の参照 | zero | calcium | -5 | 23.6 | —（zero_variance） | 46.7 |
| パネル差の対照 | fig1d_same_concentration_mean | voltage | -9 | 0.272 | 0.191 | — |
| パネル差の対照 | fig1d_same_concentration_mean | voltage | -8 | 0.0561 | 0.377 | — |
| パネル差の対照 | fig1d_same_concentration_mean | voltage | -6 | 0.136 | 0.859 | — |
| パネル差の対照 | fig1d_same_concentration_mean | voltage | -5 | 0.0938 | 0.919 | — |
| パネル差の対照 | fig1d_same_concentration_mean | calcium | -9 | 1.08 | -0.495 | — |
| パネル差の対照 | fig1d_same_concentration_mean | calcium | -8 | 0.292 | 0.689 | — |
| パネル差の対照 | fig1d_same_concentration_mean | calcium | -6 | 1.46 | 0.964 | — |
| パネル差の対照 | fig1d_same_concentration_mean | calcium | -5 | 9.18 | 0.923 | — |

標本変動の目安（SEM² の時間平均）は表 3。

## 7. 参照より MSE（全 600）が小さい設定の数（探索ごと、Fig5AB と Fig1D の held）

| 重み | 候補 | チャネル | log10 c | 参照 | 範囲 | Fig5 で小さい数 | Fig1D held で小さい数 |
|---|---|---|---|---|---|---|---|
| individual | gated | calcium | -9 | nearest | T100 探索 1 | 5/5 | 4/5 |
| individual | gated | calcium | -9 | nearest | T100 探索 2 | 5/5 | 4/5 |
| individual | gated | calcium | -9 | nearest | T100 探索 3 | 5/5 | 5/5 |
| individual | gated | calcium | -9 | nearest | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -9 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| individual | gated | calcium | -9 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| individual | gated | calcium | -9 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| individual | gated | calcium | -9 | pooled_train3 | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -9 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| individual | gated | calcium | -9 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| individual | gated | calcium | -9 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| individual | gated | calcium | -9 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -9 | zero | T100 探索 1 | 0/5 | 3/5 |
| individual | gated | calcium | -9 | zero | T100 探索 2 | 1/5 | 2/5 |
| individual | gated | calcium | -9 | zero | T100 探索 3 | 0/5 | 4/5 |
| individual | gated | calcium | -9 | zero | B1 | 0/1 | 1/1 |
| individual | direct | calcium | -9 | nearest | T100 探索 1 | 0/5 | 2/5 |
| individual | direct | calcium | -9 | nearest | T100 探索 2 | 0/5 | 1/5 |
| individual | direct | calcium | -9 | nearest | T100 探索 3 | 0/5 | 3/5 |
| individual | direct | calcium | -9 | nearest | B1 | 0/1 | 1/1 |
| individual | direct | calcium | -9 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| individual | direct | calcium | -9 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| individual | direct | calcium | -9 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| individual | direct | calcium | -9 | pooled_train3 | B1 | 1/1 | 1/1 |
| individual | direct | calcium | -9 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| individual | direct | calcium | -9 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| individual | direct | calcium | -9 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| individual | direct | calcium | -9 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| individual | direct | calcium | -9 | zero | T100 探索 1 | 0/5 | 1/5 |
| individual | direct | calcium | -9 | zero | T100 探索 2 | 0/5 | 0/5 |
| individual | direct | calcium | -9 | zero | T100 探索 3 | 0/5 | 3/5 |
| individual | direct | calcium | -9 | zero | B1 | 0/1 | 0/1 |
| individual | gated | calcium | -8 | nearest | T100 探索 1 | 4/5 | 5/5 |
| individual | gated | calcium | -8 | nearest | T100 探索 2 | 5/5 | 5/5 |
| individual | gated | calcium | -8 | nearest | T100 探索 3 | 5/5 | 5/5 |
| individual | gated | calcium | -8 | nearest | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -8 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| individual | gated | calcium | -8 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| individual | gated | calcium | -8 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| individual | gated | calcium | -8 | pooled_train3 | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -8 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| individual | gated | calcium | -8 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| individual | gated | calcium | -8 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| individual | gated | calcium | -8 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -8 | interp | T100 探索 1 | 5/5 | 4/5 |
| individual | gated | calcium | -8 | interp | T100 探索 2 | 5/5 | 5/5 |
| individual | gated | calcium | -8 | interp | T100 探索 3 | 5/5 | 5/5 |
| individual | gated | calcium | -8 | interp | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -8 | zero | T100 探索 1 | 0/5 | 3/5 |
| individual | gated | calcium | -8 | zero | T100 探索 2 | 1/5 | 5/5 |
| individual | gated | calcium | -8 | zero | T100 探索 3 | 3/5 | 5/5 |
| individual | gated | calcium | -8 | zero | B1 | 0/1 | 1/1 |
| individual | direct | calcium | -8 | nearest | T100 探索 1 | 2/5 | 3/5 |
| individual | direct | calcium | -8 | nearest | T100 探索 2 | 1/5 | 3/5 |
| individual | direct | calcium | -8 | nearest | T100 探索 3 | 1/5 | 4/5 |
| individual | direct | calcium | -8 | nearest | B1 | 0/1 | 1/1 |
| individual | direct | calcium | -8 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| individual | direct | calcium | -8 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| individual | direct | calcium | -8 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| individual | direct | calcium | -8 | pooled_train3 | B1 | 1/1 | 1/1 |
| individual | direct | calcium | -8 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| individual | direct | calcium | -8 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| individual | direct | calcium | -8 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| individual | direct | calcium | -8 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| individual | direct | calcium | -8 | interp | T100 探索 1 | 3/5 | 0/5 |
| individual | direct | calcium | -8 | interp | T100 探索 2 | 1/5 | 1/5 |
| individual | direct | calcium | -8 | interp | T100 探索 3 | 4/5 | 1/5 |
| individual | direct | calcium | -8 | interp | B1 | 1/1 | 0/1 |
| individual | direct | calcium | -8 | zero | T100 探索 1 | 0/5 | 0/5 |
| individual | direct | calcium | -8 | zero | T100 探索 2 | 0/5 | 0/5 |
| individual | direct | calcium | -8 | zero | T100 探索 3 | 0/5 | 1/5 |
| individual | direct | calcium | -8 | zero | B1 | 0/1 | 0/1 |
| individual | gated | calcium | -6 | nearest | T100 探索 1 | 4/5 | 4/5 |
| individual | gated | calcium | -6 | nearest | T100 探索 2 | 5/5 | 5/5 |
| individual | gated | calcium | -6 | nearest | T100 探索 3 | 4/5 | 4/5 |
| individual | gated | calcium | -6 | nearest | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -6 | pooled_train3 | T100 探索 1 | 4/5 | 4/5 |
| individual | gated | calcium | -6 | pooled_train3 | T100 探索 2 | 4/5 | 5/5 |
| individual | gated | calcium | -6 | pooled_train3 | T100 探索 3 | 3/5 | 4/5 |
| individual | gated | calcium | -6 | pooled_train3 | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -6 | pooled_train3_individual | T100 探索 1 | 4/5 | 3/5 |
| individual | gated | calcium | -6 | pooled_train3_individual | T100 探索 2 | 3/5 | 4/5 |
| individual | gated | calcium | -6 | pooled_train3_individual | T100 探索 3 | 0/5 | 4/5 |
| individual | gated | calcium | -6 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -6 | interp | T100 探索 1 | 4/5 | 0/5 |
| individual | gated | calcium | -6 | interp | T100 探索 2 | 3/5 | 0/5 |
| individual | gated | calcium | -6 | interp | T100 探索 3 | 2/5 | 0/5 |
| individual | gated | calcium | -6 | interp | B1 | 1/1 | 0/1 |
| individual | gated | calcium | -6 | zero | T100 探索 1 | 5/5 | 5/5 |
| individual | gated | calcium | -6 | zero | T100 探索 2 | 5/5 | 5/5 |
| individual | gated | calcium | -6 | zero | T100 探索 3 | 5/5 | 5/5 |
| individual | gated | calcium | -6 | zero | B1 | 1/1 | 1/1 |
| individual | direct | calcium | -6 | nearest | T100 探索 1 | 5/5 | 5/5 |
| individual | direct | calcium | -6 | nearest | T100 探索 2 | 5/5 | 5/5 |
| individual | direct | calcium | -6 | nearest | T100 探索 3 | 5/5 | 5/5 |
| individual | direct | calcium | -6 | nearest | B1 | 1/1 | 1/1 |
| individual | direct | calcium | -6 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| individual | direct | calcium | -6 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| individual | direct | calcium | -6 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| individual | direct | calcium | -6 | pooled_train3 | B1 | 1/1 | 1/1 |
| individual | direct | calcium | -6 | pooled_train3_individual | T100 探索 1 | 2/5 | 5/5 |
| individual | direct | calcium | -6 | pooled_train3_individual | T100 探索 2 | 2/5 | 5/5 |
| individual | direct | calcium | -6 | pooled_train3_individual | T100 探索 3 | 1/5 | 5/5 |
| individual | direct | calcium | -6 | pooled_train3_individual | B1 | 0/1 | 1/1 |
| individual | direct | calcium | -6 | interp | T100 探索 1 | 4/5 | 1/5 |
| individual | direct | calcium | -6 | interp | T100 探索 2 | 5/5 | 0/5 |
| individual | direct | calcium | -6 | interp | T100 探索 3 | 4/5 | 0/5 |
| individual | direct | calcium | -6 | interp | B1 | 1/1 | 0/1 |
| individual | direct | calcium | -6 | zero | T100 探索 1 | 5/5 | 5/5 |
| individual | direct | calcium | -6 | zero | T100 探索 2 | 5/5 | 5/5 |
| individual | direct | calcium | -6 | zero | T100 探索 3 | 5/5 | 5/5 |
| individual | direct | calcium | -6 | zero | B1 | 1/1 | 1/1 |
| individual | gated | calcium | -5 | nearest | T100 探索 1 | 0/5 | 2/5 |
| individual | gated | calcium | -5 | nearest | T100 探索 2 | 0/5 | 4/5 |
| individual | gated | calcium | -5 | nearest | T100 探索 3 | 0/5 | 5/5 |
| individual | gated | calcium | -5 | nearest | B1 | 0/1 | 1/1 |
| individual | gated | calcium | -5 | pooled_train3 | T100 探索 1 | 0/5 | 5/5 |
| individual | gated | calcium | -5 | pooled_train3 | T100 探索 2 | 1/5 | 5/5 |
| individual | gated | calcium | -5 | pooled_train3 | T100 探索 3 | 4/5 | 5/5 |
| individual | gated | calcium | -5 | pooled_train3 | B1 | 0/1 | 1/1 |
| individual | gated | calcium | -5 | pooled_train3_individual | T100 探索 1 | 0/5 | 5/5 |
| individual | gated | calcium | -5 | pooled_train3_individual | T100 探索 2 | 1/5 | 5/5 |
| individual | gated | calcium | -5 | pooled_train3_individual | T100 探索 3 | 4/5 | 5/5 |
| individual | gated | calcium | -5 | pooled_train3_individual | B1 | 0/1 | 1/1 |
| individual | gated | calcium | -5 | zero | T100 探索 1 | 3/5 | 5/5 |
| individual | gated | calcium | -5 | zero | T100 探索 2 | 5/5 | 5/5 |
| individual | gated | calcium | -5 | zero | T100 探索 3 | 5/5 | 5/5 |
| individual | gated | calcium | -5 | zero | B1 | 1/1 | 1/1 |
| individual | direct | calcium | -5 | nearest | T100 探索 1 | 0/5 | 5/5 |
| individual | direct | calcium | -5 | nearest | T100 探索 2 | 0/5 | 5/5 |
| individual | direct | calcium | -5 | nearest | T100 探索 3 | 0/5 | 5/5 |
| individual | direct | calcium | -5 | nearest | B1 | 0/1 | 1/1 |
| individual | direct | calcium | -5 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| individual | direct | calcium | -5 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| individual | direct | calcium | -5 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| individual | direct | calcium | -5 | pooled_train3 | B1 | 1/1 | 1/1 |
| individual | direct | calcium | -5 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| individual | direct | calcium | -5 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| individual | direct | calcium | -5 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| individual | direct | calcium | -5 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| individual | direct | calcium | -5 | zero | T100 探索 1 | 5/5 | 5/5 |
| individual | direct | calcium | -5 | zero | T100 探索 2 | 5/5 | 5/5 |
| individual | direct | calcium | -5 | zero | T100 探索 3 | 5/5 | 5/5 |
| individual | direct | calcium | -5 | zero | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -9 | nearest | T100 探索 1 | 5/5 | 4/5 |
| concentration | gated | calcium | -9 | nearest | T100 探索 2 | 5/5 | 4/5 |
| concentration | gated | calcium | -9 | nearest | T100 探索 3 | 5/5 | 5/5 |
| concentration | gated | calcium | -9 | nearest | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -9 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| concentration | gated | calcium | -9 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| concentration | gated | calcium | -9 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| concentration | gated | calcium | -9 | pooled_train3 | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -9 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| concentration | gated | calcium | -9 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| concentration | gated | calcium | -9 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| concentration | gated | calcium | -9 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -9 | zero | T100 探索 1 | 0/5 | 3/5 |
| concentration | gated | calcium | -9 | zero | T100 探索 2 | 1/5 | 2/5 |
| concentration | gated | calcium | -9 | zero | T100 探索 3 | 1/5 | 4/5 |
| concentration | gated | calcium | -9 | zero | B1 | 0/1 | 1/1 |
| concentration | direct | calcium | -9 | nearest | T100 探索 1 | 0/5 | 3/5 |
| concentration | direct | calcium | -9 | nearest | T100 探索 2 | 0/5 | 1/5 |
| concentration | direct | calcium | -9 | nearest | T100 探索 3 | 0/5 | 4/5 |
| concentration | direct | calcium | -9 | nearest | B1 | 0/1 | 1/1 |
| concentration | direct | calcium | -9 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| concentration | direct | calcium | -9 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| concentration | direct | calcium | -9 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| concentration | direct | calcium | -9 | pooled_train3 | B1 | 1/1 | 1/1 |
| concentration | direct | calcium | -9 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| concentration | direct | calcium | -9 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| concentration | direct | calcium | -9 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| concentration | direct | calcium | -9 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| concentration | direct | calcium | -9 | zero | T100 探索 1 | 0/5 | 1/5 |
| concentration | direct | calcium | -9 | zero | T100 探索 2 | 0/5 | 0/5 |
| concentration | direct | calcium | -9 | zero | T100 探索 3 | 0/5 | 4/5 |
| concentration | direct | calcium | -9 | zero | B1 | 0/1 | 0/1 |
| concentration | gated | calcium | -8 | nearest | T100 探索 1 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | nearest | T100 探索 2 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | nearest | T100 探索 3 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | nearest | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -8 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | pooled_train3 | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -8 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -8 | interp | T100 探索 1 | 5/5 | 4/5 |
| concentration | gated | calcium | -8 | interp | T100 探索 2 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | interp | T100 探索 3 | 5/5 | 5/5 |
| concentration | gated | calcium | -8 | interp | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -8 | zero | T100 探索 1 | 0/5 | 4/5 |
| concentration | gated | calcium | -8 | zero | T100 探索 2 | 0/5 | 5/5 |
| concentration | gated | calcium | -8 | zero | T100 探索 3 | 2/5 | 5/5 |
| concentration | gated | calcium | -8 | zero | B1 | 0/1 | 1/1 |
| concentration | direct | calcium | -8 | nearest | T100 探索 1 | 1/5 | 3/5 |
| concentration | direct | calcium | -8 | nearest | T100 探索 2 | 1/5 | 2/5 |
| concentration | direct | calcium | -8 | nearest | T100 探索 3 | 1/5 | 5/5 |
| concentration | direct | calcium | -8 | nearest | B1 | 0/1 | 1/1 |
| concentration | direct | calcium | -8 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| concentration | direct | calcium | -8 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| concentration | direct | calcium | -8 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| concentration | direct | calcium | -8 | pooled_train3 | B1 | 1/1 | 1/1 |
| concentration | direct | calcium | -8 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| concentration | direct | calcium | -8 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| concentration | direct | calcium | -8 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| concentration | direct | calcium | -8 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| concentration | direct | calcium | -8 | interp | T100 探索 1 | 2/5 | 1/5 |
| concentration | direct | calcium | -8 | interp | T100 探索 2 | 1/5 | 1/5 |
| concentration | direct | calcium | -8 | interp | T100 探索 3 | 4/5 | 1/5 |
| concentration | direct | calcium | -8 | interp | B1 | 1/1 | 0/1 |
| concentration | direct | calcium | -8 | zero | T100 探索 1 | 0/5 | 0/5 |
| concentration | direct | calcium | -8 | zero | T100 探索 2 | 0/5 | 0/5 |
| concentration | direct | calcium | -8 | zero | T100 探索 3 | 0/5 | 1/5 |
| concentration | direct | calcium | -8 | zero | B1 | 0/1 | 0/1 |
| concentration | gated | calcium | -6 | nearest | T100 探索 1 | 5/5 | 5/5 |
| concentration | gated | calcium | -6 | nearest | T100 探索 2 | 5/5 | 5/5 |
| concentration | gated | calcium | -6 | nearest | T100 探索 3 | 4/5 | 4/5 |
| concentration | gated | calcium | -6 | nearest | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -6 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| concentration | gated | calcium | -6 | pooled_train3 | T100 探索 2 | 4/5 | 5/5 |
| concentration | gated | calcium | -6 | pooled_train3 | T100 探索 3 | 2/5 | 4/5 |
| concentration | gated | calcium | -6 | pooled_train3 | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -6 | pooled_train3_individual | T100 探索 1 | 4/5 | 4/5 |
| concentration | gated | calcium | -6 | pooled_train3_individual | T100 探索 2 | 0/5 | 3/5 |
| concentration | gated | calcium | -6 | pooled_train3_individual | T100 探索 3 | 0/5 | 4/5 |
| concentration | gated | calcium | -6 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -6 | interp | T100 探索 1 | 4/5 | 0/5 |
| concentration | gated | calcium | -6 | interp | T100 探索 2 | 3/5 | 0/5 |
| concentration | gated | calcium | -6 | interp | T100 探索 3 | 0/5 | 0/5 |
| concentration | gated | calcium | -6 | interp | B1 | 1/1 | 0/1 |
| concentration | gated | calcium | -6 | zero | T100 探索 1 | 5/5 | 5/5 |
| concentration | gated | calcium | -6 | zero | T100 探索 2 | 5/5 | 5/5 |
| concentration | gated | calcium | -6 | zero | T100 探索 3 | 5/5 | 5/5 |
| concentration | gated | calcium | -6 | zero | B1 | 1/1 | 1/1 |
| concentration | direct | calcium | -6 | nearest | T100 探索 1 | 5/5 | 5/5 |
| concentration | direct | calcium | -6 | nearest | T100 探索 2 | 5/5 | 5/5 |
| concentration | direct | calcium | -6 | nearest | T100 探索 3 | 5/5 | 5/5 |
| concentration | direct | calcium | -6 | nearest | B1 | 1/1 | 1/1 |
| concentration | direct | calcium | -6 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| concentration | direct | calcium | -6 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| concentration | direct | calcium | -6 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| concentration | direct | calcium | -6 | pooled_train3 | B1 | 1/1 | 1/1 |
| concentration | direct | calcium | -6 | pooled_train3_individual | T100 探索 1 | 1/5 | 5/5 |
| concentration | direct | calcium | -6 | pooled_train3_individual | T100 探索 2 | 2/5 | 5/5 |
| concentration | direct | calcium | -6 | pooled_train3_individual | T100 探索 3 | 1/5 | 5/5 |
| concentration | direct | calcium | -6 | pooled_train3_individual | B1 | 0/1 | 1/1 |
| concentration | direct | calcium | -6 | interp | T100 探索 1 | 4/5 | 0/5 |
| concentration | direct | calcium | -6 | interp | T100 探索 2 | 5/5 | 0/5 |
| concentration | direct | calcium | -6 | interp | T100 探索 3 | 4/5 | 0/5 |
| concentration | direct | calcium | -6 | interp | B1 | 1/1 | 0/1 |
| concentration | direct | calcium | -6 | zero | T100 探索 1 | 5/5 | 5/5 |
| concentration | direct | calcium | -6 | zero | T100 探索 2 | 5/5 | 5/5 |
| concentration | direct | calcium | -6 | zero | T100 探索 3 | 5/5 | 5/5 |
| concentration | direct | calcium | -6 | zero | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -5 | nearest | T100 探索 1 | 0/5 | 3/5 |
| concentration | gated | calcium | -5 | nearest | T100 探索 2 | 0/5 | 5/5 |
| concentration | gated | calcium | -5 | nearest | T100 探索 3 | 0/5 | 5/5 |
| concentration | gated | calcium | -5 | nearest | B1 | 0/1 | 1/1 |
| concentration | gated | calcium | -5 | pooled_train3 | T100 探索 1 | 0/5 | 5/5 |
| concentration | gated | calcium | -5 | pooled_train3 | T100 探索 2 | 3/5 | 5/5 |
| concentration | gated | calcium | -5 | pooled_train3 | T100 探索 3 | 4/5 | 5/5 |
| concentration | gated | calcium | -5 | pooled_train3 | B1 | 0/1 | 1/1 |
| concentration | gated | calcium | -5 | pooled_train3_individual | T100 探索 1 | 1/5 | 5/5 |
| concentration | gated | calcium | -5 | pooled_train3_individual | T100 探索 2 | 4/5 | 5/5 |
| concentration | gated | calcium | -5 | pooled_train3_individual | T100 探索 3 | 4/5 | 5/5 |
| concentration | gated | calcium | -5 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| concentration | gated | calcium | -5 | zero | T100 探索 1 | 3/5 | 5/5 |
| concentration | gated | calcium | -5 | zero | T100 探索 2 | 5/5 | 5/5 |
| concentration | gated | calcium | -5 | zero | T100 探索 3 | 5/5 | 5/5 |
| concentration | gated | calcium | -5 | zero | B1 | 1/1 | 1/1 |
| concentration | direct | calcium | -5 | nearest | T100 探索 1 | 0/5 | 5/5 |
| concentration | direct | calcium | -5 | nearest | T100 探索 2 | 0/5 | 5/5 |
| concentration | direct | calcium | -5 | nearest | T100 探索 3 | 0/5 | 5/5 |
| concentration | direct | calcium | -5 | nearest | B1 | 0/1 | 1/1 |
| concentration | direct | calcium | -5 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| concentration | direct | calcium | -5 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| concentration | direct | calcium | -5 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| concentration | direct | calcium | -5 | pooled_train3 | B1 | 1/1 | 1/1 |
| concentration | direct | calcium | -5 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| concentration | direct | calcium | -5 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| concentration | direct | calcium | -5 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| concentration | direct | calcium | -5 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| concentration | direct | calcium | -5 | zero | T100 探索 1 | 5/5 | 5/5 |
| concentration | direct | calcium | -5 | zero | T100 探索 2 | 5/5 | 5/5 |
| concentration | direct | calcium | -5 | zero | T100 探索 3 | 5/5 | 5/5 |
| concentration | direct | calcium | -5 | zero | B1 | 1/1 | 1/1 |
| none | none | voltage | -9 | nearest | T100 探索 1 | 2/5 | 5/5 |
| none | none | voltage | -9 | nearest | T100 探索 2 | 4/5 | 5/5 |
| none | none | voltage | -9 | nearest | T100 探索 3 | 1/5 | 5/5 |
| none | none | voltage | -9 | nearest | B1 | 0/1 | 1/1 |
| none | none | voltage | -9 | pooled_train3 | T100 探索 1 | 4/5 | 5/5 |
| none | none | voltage | -9 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| none | none | voltage | -9 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| none | none | voltage | -9 | pooled_train3 | B1 | 1/1 | 1/1 |
| none | none | voltage | -9 | pooled_train3_individual | T100 探索 1 | 4/5 | 5/5 |
| none | none | voltage | -9 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| none | none | voltage | -9 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| none | none | voltage | -9 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| none | none | voltage | -9 | zero | T100 探索 1 | 2/5 | 3/5 |
| none | none | voltage | -9 | zero | T100 探索 2 | 2/5 | 0/5 |
| none | none | voltage | -9 | zero | T100 探索 3 | 0/5 | 4/5 |
| none | none | voltage | -9 | zero | B1 | 0/1 | 1/1 |
| none | none | voltage | -8 | nearest | T100 探索 1 | 3/5 | 5/5 |
| none | none | voltage | -8 | nearest | T100 探索 2 | 5/5 | 5/5 |
| none | none | voltage | -8 | nearest | T100 探索 3 | 4/5 | 5/5 |
| none | none | voltage | -8 | nearest | B1 | 1/1 | 1/1 |
| none | none | voltage | -8 | pooled_train3 | T100 探索 1 | 5/5 | 5/5 |
| none | none | voltage | -8 | pooled_train3 | T100 探索 2 | 5/5 | 5/5 |
| none | none | voltage | -8 | pooled_train3 | T100 探索 3 | 5/5 | 5/5 |
| none | none | voltage | -8 | pooled_train3 | B1 | 1/1 | 1/1 |
| none | none | voltage | -8 | pooled_train3_individual | T100 探索 1 | 5/5 | 5/5 |
| none | none | voltage | -8 | pooled_train3_individual | T100 探索 2 | 5/5 | 5/5 |
| none | none | voltage | -8 | pooled_train3_individual | T100 探索 3 | 5/5 | 5/5 |
| none | none | voltage | -8 | pooled_train3_individual | B1 | 1/1 | 1/1 |
| none | none | voltage | -8 | interp | T100 探索 1 | 0/5 | 5/5 |
| none | none | voltage | -8 | interp | T100 探索 2 | 0/5 | 5/5 |
| none | none | voltage | -8 | interp | T100 探索 3 | 0/5 | 5/5 |
| none | none | voltage | -8 | interp | B1 | 0/1 | 1/1 |
| none | none | voltage | -8 | zero | T100 探索 1 | 0/5 | 5/5 |
| none | none | voltage | -8 | zero | T100 探索 2 | 0/5 | 5/5 |
| none | none | voltage | -8 | zero | T100 探索 3 | 0/5 | 5/5 |
| none | none | voltage | -8 | zero | B1 | 0/1 | 1/1 |
| none | none | voltage | -6 | nearest | T100 探索 1 | 5/5 | 5/5 |
| none | none | voltage | -6 | nearest | T100 探索 2 | 5/5 | 5/5 |
| none | none | voltage | -6 | nearest | T100 探索 3 | 5/5 | 5/5 |
| none | none | voltage | -6 | nearest | B1 | 1/1 | 1/1 |
| none | none | voltage | -6 | pooled_train3 | T100 探索 1 | 0/5 | 5/5 |
| none | none | voltage | -6 | pooled_train3 | T100 探索 2 | 0/5 | 5/5 |
| none | none | voltage | -6 | pooled_train3 | T100 探索 3 | 0/5 | 5/5 |
| none | none | voltage | -6 | pooled_train3 | B1 | 0/1 | 1/1 |
| none | none | voltage | -6 | pooled_train3_individual | T100 探索 1 | 0/5 | 5/5 |
| none | none | voltage | -6 | pooled_train3_individual | T100 探索 2 | 0/5 | 5/5 |
| none | none | voltage | -6 | pooled_train3_individual | T100 探索 3 | 0/5 | 5/5 |
| none | none | voltage | -6 | pooled_train3_individual | B1 | 0/1 | 1/1 |
| none | none | voltage | -6 | interp | T100 探索 1 | 2/5 | 5/5 |
| none | none | voltage | -6 | interp | T100 探索 2 | 0/5 | 5/5 |
| none | none | voltage | -6 | interp | T100 探索 3 | 0/5 | 5/5 |
| none | none | voltage | -6 | interp | B1 | 0/1 | 1/1 |
| none | none | voltage | -6 | zero | T100 探索 1 | 1/5 | 5/5 |
| none | none | voltage | -6 | zero | T100 探索 2 | 0/5 | 5/5 |
| none | none | voltage | -6 | zero | T100 探索 3 | 0/5 | 5/5 |
| none | none | voltage | -6 | zero | B1 | 0/1 | 1/1 |
| none | none | voltage | -5 | nearest | T100 探索 1 | 2/5 | 5/5 |
| none | none | voltage | -5 | nearest | T100 探索 2 | 5/5 | 5/5 |
| none | none | voltage | -5 | nearest | T100 探索 3 | 4/5 | 5/5 |
| none | none | voltage | -5 | nearest | B1 | 1/1 | 1/1 |
| none | none | voltage | -5 | pooled_train3 | T100 探索 1 | 0/5 | 5/5 |
| none | none | voltage | -5 | pooled_train3 | T100 探索 2 | 0/5 | 5/5 |
| none | none | voltage | -5 | pooled_train3 | T100 探索 3 | 0/5 | 5/5 |
| none | none | voltage | -5 | pooled_train3 | B1 | 0/1 | 1/1 |
| none | none | voltage | -5 | pooled_train3_individual | T100 探索 1 | 0/5 | 5/5 |
| none | none | voltage | -5 | pooled_train3_individual | T100 探索 2 | 0/5 | 5/5 |
| none | none | voltage | -5 | pooled_train3_individual | T100 探索 3 | 0/5 | 5/5 |
| none | none | voltage | -5 | pooled_train3_individual | B1 | 0/1 | 1/1 |
| none | none | voltage | -5 | zero | T100 探索 1 | 4/5 | 5/5 |
| none | none | voltage | -5 | zero | T100 探索 2 | 5/5 | 5/5 |
| none | none | voltage | -5 | zero | T100 探索 3 | 5/5 | 5/5 |
| none | none | voltage | -5 | zero | B1 | 1/1 | 1/1 |

## 8. 予測 ÷ 実測の peak の比（Fig5AB）の分布

| 元 | 重み | 候補（参照名） | チャネル | log10 c | 数 | 定義された数 | 中央値 | [最小, 最大] | 未定義の理由 |
|---|---|---|---|---|---|---|---|---|---|
| T100 全 15 設定 | individual | gated | calcium | -9 | 15 | 0 | — | [—, —] | {"low_response": 15} |
| T100 全 15 設定 | individual | direct | calcium | -9 | 15 | 0 | — | [—, —] | {"low_response": 15} |
| T100 全 15 設定 | individual | gated | calcium | -8 | 15 | 0 | — | [—, —] | {"low_response": 15} |
| T100 全 15 設定 | individual | direct | calcium | -8 | 15 | 0 | — | [—, —] | {"low_response": 15} |
| T100 全 15 設定 | individual | gated | calcium | -6 | 15 | 15 | 1.19 | [0.0119, 1.64] | {} |
| T100 全 15 設定 | individual | direct | calcium | -6 | 15 | 15 | 1.42 | [1.16, 1.56] | {} |
| T100 全 15 設定 | individual | gated | calcium | -5 | 15 | 15 | 2.12 | [1.32, 2.89] | {} |
| T100 全 15 設定 | individual | direct | calcium | -5 | 15 | 15 | 1.44 | [1.17, 1.88] | {} |
| T100 全 15 設定 | concentration | gated | calcium | -9 | 15 | 0 | — | [—, —] | {"low_response": 15} |
| T100 全 15 設定 | concentration | direct | calcium | -9 | 15 | 0 | — | [—, —] | {"low_response": 15} |
| T100 全 15 設定 | concentration | gated | calcium | -8 | 15 | 0 | — | [—, —] | {"low_response": 15} |
| T100 全 15 設定 | concentration | direct | calcium | -8 | 15 | 0 | — | [—, —] | {"low_response": 15} |
| T100 全 15 設定 | concentration | gated | calcium | -6 | 15 | 15 | 1.26 | [0.0362, 1.66] | {} |
| T100 全 15 設定 | concentration | direct | calcium | -6 | 15 | 15 | 1.41 | [1.18, 1.54] | {} |
| T100 全 15 設定 | concentration | gated | calcium | -5 | 15 | 15 | 1.99 | [1.3, 2.63] | {} |
| T100 全 15 設定 | concentration | direct | calcium | -5 | 15 | 15 | 1.45 | [1.2, 1.89] | {} |
| T100 全 15 設定 | none | none | voltage | -9 | 15 | 15 | 0.0968 | [-0.0105, 0.597] | {} |
| T100 全 15 設定 | none | none | voltage | -8 | 15 | 15 | 2.04 | [1.65, 2.33] | {} |
| T100 全 15 設定 | none | none | voltage | -6 | 15 | 15 | 1.71 | [1.61, 1.93] | {} |
| T100 全 15 設定 | none | none | voltage | -5 | 15 | 15 | 1.75 | [1.58, 1.98] | {} |
| train3 の参照 | none | nearest | voltage | -9 | 1 | 1 | 1.36 | [1.36, 1.36] | {} |
| train3 の参照 | none | pooled_train3 | voltage | -9 | 1 | 1 | 3.14 | [3.14, 3.14] | {} |
| train3 の参照 | none | pooled_train3_individual | voltage | -9 | 1 | 1 | 2.75 | [2.75, 2.75] | {} |
| train3 の参照 | none | zero | voltage | -9 | 1 | 1 | 0 | [0, 0] | {} |
| train3 の参照 | none | nearest | voltage | -8 | 1 | 1 | 0.151 | [0.151, 0.151] | {} |
| train3 の参照 | none | pooled_train3 | voltage | -8 | 1 | 1 | 4.21 | [4.21, 4.21] | {} |
| train3 の参照 | none | pooled_train3_individual | voltage | -8 | 1 | 1 | 4.4 | [4.4, 4.4] | {} |
| train3 の参照 | none | interp | voltage | -8 | 1 | 1 | 2.59 | [2.59, 2.59] | {} |
| train3 の参照 | none | zero | voltage | -8 | 1 | 1 | 0 | [0, 0] | {} |
| train3 の参照 | none | nearest | voltage | -6 | 1 | 1 | 2.46 | [2.46, 2.46] | {} |
| train3 の参照 | none | pooled_train3 | voltage | -6 | 1 | 1 | 0.972 | [0.972, 0.972] | {} |
| train3 の参照 | none | pooled_train3_individual | voltage | -6 | 1 | 1 | 1.15 | [1.15, 1.15] | {} |
| train3 の参照 | none | interp | voltage | -6 | 1 | 1 | 1.72 | [1.72, 1.72] | {} |
| train3 の参照 | none | zero | voltage | -6 | 1 | 1 | 0 | [0, 0] | {} |
| train3 の参照 | none | nearest | voltage | -5 | 1 | 1 | 2.44 | [2.44, 2.44] | {} |
| train3 の参照 | none | pooled_train3 | voltage | -5 | 1 | 1 | 0.955 | [0.955, 0.955] | {} |
| train3 の参照 | none | pooled_train3_individual | voltage | -5 | 1 | 1 | 0.849 | [0.849, 0.849] | {} |
| train3 の参照 | none | zero | voltage | -5 | 1 | 1 | 0 | [0, 0] | {} |
| train3 の参照 | none | nearest | calcium | -9 | 1 | 0 | — | [—, —] | {"low_response": 1} |
| train3 の参照 | none | pooled_train3 | calcium | -9 | 1 | 0 | — | [—, —] | {"low_response": 1} |
| train3 の参照 | none | pooled_train3_individual | calcium | -9 | 1 | 0 | — | [—, —] | {"low_response": 1} |
| train3 の参照 | none | zero | calcium | -9 | 1 | 0 | — | [—, —] | {"low_response": 1} |
| train3 の参照 | none | nearest | calcium | -8 | 1 | 0 | — | [—, —] | {"low_response": 1} |
| train3 の参照 | none | pooled_train3 | calcium | -8 | 1 | 0 | — | [—, —] | {"low_response": 1} |
| train3 の参照 | none | pooled_train3_individual | calcium | -8 | 1 | 0 | — | [—, —] | {"low_response": 1} |
| train3 の参照 | none | interp | calcium | -8 | 1 | 0 | — | [—, —] | {"low_response": 1} |
| train3 の参照 | none | zero | calcium | -8 | 1 | 0 | — | [—, —] | {"low_response": 1} |
| train3 の参照 | none | nearest | calcium | -6 | 1 | 1 | 2.11 | [2.11, 2.11] | {} |
| train3 の参照 | none | pooled_train3 | calcium | -6 | 1 | 1 | 0.751 | [0.751, 0.751] | {} |
| train3 の参照 | none | pooled_train3_individual | calcium | -6 | 1 | 1 | 0.905 | [0.905, 0.905] | {} |
| train3 の参照 | none | interp | calcium | -6 | 1 | 1 | 1.46 | [1.46, 1.46] | {} |
| train3 の参照 | none | zero | calcium | -6 | 1 | 1 | 0 | [0, 0] | {} |
| train3 の参照 | none | nearest | calcium | -5 | 1 | 1 | 1.4 | [1.4, 1.4] | {} |
| train3 の参照 | none | pooled_train3 | calcium | -5 | 1 | 1 | 0.502 | [0.502, 0.502] | {} |
| train3 の参照 | none | pooled_train3_individual | calcium | -5 | 1 | 1 | 0.406 | [0.406, 0.406] | {} |
| train3 の参照 | none | zero | calcium | -5 | 1 | 1 | 0 | [0, 0] | {} |

## 9. 経路差 direct − gated（T100 15 設定、符号タグ、大きさ）

| 重み | log10 c | Δ MSE Fig5 | Δ MSE Fig1D held | Δ Pearson Fig5 | Δ Pearson Fig1D held |
|---|---|---|---|---|---|
| individual | -9 | 2.85 [0.461, 8.21] | 0.463 [-0.733, 4.56] | 0.569 [0.196, 1.04] | -0.319 [-1.16, 0.739] |
| individual | -8 | 1.23 [0.057, 2.46] | 0.519 [0.0721, 1.66] | 0.0564 [-0.285, 0.258] | 0.0226 [-0.341, 0.0788] |
| individual | -6 | -0.0808 [-11.9, 0.82] | -2.31 [-20.1, -0.631] | 0.00111 [-0.0406, 0.0395] | 0.108 [0.0321, 0.153] |
| individual | -5 | -10.9 [-37.5, 0.0429] | -3.05 [-15.2, 1.11] | 0.121 [0.0316, 0.149] | 0.0503 [-0.00192, 0.0869] |
| concentration | -9 | 2.48 [0.425, 13.8] | 0.426 [-0.855, 8.42] | 0.577 [0.194, 1.05] | -0.326 [-1.26, 0.716] |
| concentration | -8 | 1.17 [0.267, 3.08] | 0.563 [0.162, 2.37] | 0.0486 [-0.248, 0.269] | 0.0186 [-0.324, 0.0873] |
| concentration | -6 | -0.41 [-10.7, 0.675] | -2.34 [-19.5, -0.979] | 0.00143 [-0.0468, 0.0377] | 0.109 [0.0321, 0.15] |
| concentration | -5 | -7.46 [-27.9, 0.00626] | -2.35 [-9.93, 0.711] | 0.121 [0.0423, 0.145] | 0.0528 [0.00908, 0.0843] |

符号タグ（前段と同じ定義。記述だけ）：

| 対 | log10 c | 負の数 | 正の数 | タグ |
|---|---|---|---|---|
| direct − gated（individual、Fig5AB） | -9 | 0 | 15 | 3 探索・seed で同じ符号 |
| direct − gated（individual、Fig5AB） | -8 | 0 | 15 | 3 探索・seed で同じ符号 |
| direct − gated（individual、Fig5AB） | -6 | 8 | 7 | 3 探索で同じ符号 |
| direct − gated（individual、Fig5AB） | -5 | 14 | 1 | 3 探索・seed で同じ符号 |
| direct − gated（individual、Fig1D） | -9 | 2 | 13 | 3 探索・seed で同じ符号 |
| direct − gated（individual、Fig1D） | -8 | 0 | 15 | 3 探索・seed で同じ符号 |
| direct − gated（individual、Fig1D） | -6 | 15 | 0 | 3 探索・seed で同じ符号 |
| direct − gated（individual、Fig1D） | -5 | 13 | 2 | 3 探索・seed で同じ符号 |
| direct − gated（concentration、Fig5AB） | -9 | 0 | 15 | 3 探索・seed で同じ符号 |
| direct − gated（concentration、Fig5AB） | -8 | 0 | 15 | 3 探索・seed で同じ符号 |
| direct − gated（concentration、Fig5AB） | -6 | 10 | 5 | 探索によって変わる |
| direct − gated（concentration、Fig5AB） | -5 | 14 | 1 | 3 探索・seed で同じ符号 |
| direct − gated（concentration、Fig1D） | -9 | 4 | 11 | 3 探索で同じ符号 |
| direct − gated（concentration、Fig1D） | -8 | 0 | 15 | 3 探索・seed で同じ符号 |
| direct − gated（concentration、Fig1D） | -6 | 15 | 0 | 3 探索・seed で同じ符号 |
| direct − gated（concentration、Fig1D） | -5 | 14 | 1 | 3 探索・seed で同じ符号 |

## 10. 限定

- 補助の検証（既存データでの間接比較）。Fig5AB の N2 は旧リポジトリで振幅の比などを見ており、前任者の学習用 JSON にも入っている。別パネル（別プロモータ、別の記録の組）である。
- 列が個体に由来すること、V と Ca の列の対応は、配布物からは確定していない。使うのは `Figure5A,B` の元の時系列だけ。
- 無調整の MSE は振幅の違いの影響を受ける。MSE の大小や順位は、形の良し悪しとは読まない。標本変動の目安（SEM² の時間平均）は、個体を独立と仮定したときの標本平均のばらつきの大きさの目安であり、予測誤差の基準ではない。

ファイル：check_*.csv、transfer_metrics.csv、references_fig5.csv、panel_control_fig5.csv、sampling_variation.csv、summary_settings.csv、summary_versus_reference.csv、ratio_distribution.csv、pathway_differences.csv、pathway_summary.csv、pathway_signs.csv、v_held_predictions.csv、figures/、plan.json。

実行：開始 2026-11-11 00:03:01、終了 2026-11-11 00:03:13（JST、12 s）
