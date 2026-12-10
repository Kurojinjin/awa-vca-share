# 結合モデルと比べる相手の本評価（第 2 段）

- 位置づけ：結合モデルと比べる相手の本評価（第 2 段。docs/coupled_evaluation_plan.md 2 節）。第 1 段の選択の点で、全 20 fold × 評価用の seed 5 個を当てはめて採点・保存する。判定の集計は含めない。共通の設定（SHARED）は第 1 段の config.json と同じでなければならない（実行の前に照合する）。 対応表は data/recordings.csv（v_ca_record_covariation.load が読む）。
- 結果フォルダ：results/2026-12-09/representative_rule_sensitivity/093744。設定：configs/coupled_evaluation.json（sha256 `eb9e1ce16352b6b16047879740ae9f0c447c7ec454544cb437860567d433b257`）、第 1 段：results/2026-12-03/coupled_search/121543、引数：processes 18、beta 0.0001、e_factor 2.0、h1_only False、smoke False。コードの sha256 は config.json。
- 仕事：2200 個（点 22 × fold 20 × seed 5）。seed [20261221, 20261222, 20261223, 20261224, 20261225]（第 1 段の seed [20261211, 20261212, 20261213] と重ならない）。全体の壁時計 3888 s（18 プロセス）。
- 条件：w の罰則 β = 0.0001、E = 2.0 × 学習側の V′ の濃度平均の窓の最大、開始点 4（Sobol）、max_nfev 400、継続 1 回、リッジの β は内側 3 fold で選ぶ（候補 35 点）。第 1 段の β = 0.0001、E の倍率 = 2.0。
- 採点：外側評価の濃度平均への J = (1/4) Σ_c MSE_c/d_c²（4 濃度、窓 200〜599、d は学習側、Ca は褪色を除いた目標）。判定の集計はこの結果に含めない。

## 使った点（第 1 段の選択）

| group | point |
|---|---|
| main_r20 | {"r": 20, "alpha": 0.1, "input_scale": 0.1} |
| oneway_r20 | {"r": 20, "alpha": 0.1, "input_scale": 0.03} |
| kq_zero_r20 | {"r": 20, "alpha": 0.1, "input_scale": 0.03} |
| g5_r20 | {"r": 20, "alpha": 0.1, "input_scale": 0.1} |
| direct_r20 | {"r": 20, "alpha": 0.1, "input_scale": 0.1} |
| main_r10 | {"r": 10, "alpha": 0.1, "input_scale": 0.03} |
| oneway_r10 | {"r": 10, "alpha": 0.3, "input_scale": 0.03} |
| kq_zero_r10 | {"r": 10, "alpha": 0.3, "input_scale": 0.03} |
| g5_r10 | {"r": 10, "alpha": 0.1, "input_scale": 0.03} |
| direct_r10 | {"r": 10, "alpha": 0.1, "input_scale": 0.03} |
| main_r5 | {"r": 5, "alpha": 0.03, "input_scale": 0.1} |
| oneway_r5 | {"r": 5, "alpha": 0.03, "input_scale": 0.03} |
| kq_zero_r5 | {"r": 5, "alpha": 0.1, "input_scale": 0.03} |
| g5_r5 | {"r": 5, "alpha": 0.03, "input_scale": 0.1} |
| direct_r5 | {"r": 5, "alpha": 0.03, "input_scale": 0.3} |
| main_r3 | {"r": 3, "alpha": 0.03, "input_scale": 0.1} |
| oneway_r3 | {"r": 3, "alpha": 0.1, "input_scale": 0.03} |
| kq_zero_r3 | {"r": 3, "alpha": 0.1, "input_scale": 0.03} |
| g5_r3 | {"r": 3, "alpha": 0.3, "input_scale": 0.03} |
| direct_r3 | {"r": 3, "alpha": 0.03, "input_scale": 0.03} |
| tandem | {"alpha_s": 0.1, "alpha_v": 0.3, "input_scale": 0.1, "inter_scale": 1.0} |
| filter | {"n_filters": 16} |

## モデルごと

| model | n_jobs | seconds_median | seconds_max | j_v_median | j_ca_median | met_fraction | at_bound_mean | nonfinite_evaluations | nonfinite_stops |
|---|---|---|---|---|---|---|---|---|---|
| main | 400 | 10.43 | 48.35 | 0.4525 | 0.3054 | 0.3625 | 3.288 | 0 | 0 |
| oneway | 400 | 7.107 | 46.63 | 0.492 | 0.3031 | 0.8975 | 2.625 | 0 | 0 |
| kq_zero | 400 | 8.166 | 91.04 | 0.4989 | 0.2989 | 0.96 | 3.283 | 0 | 0 |
| g5 | 400 | 47.49 | 417.5 | 0.4644 | 0.3122 | 0.4075 | 1.795 | 0 | 0 |
| direct | 400 | 27.67 | 642.5 | 0.4678 | 0.2886 | 0.2025 | 2.748 | 0 | 0 |
| tandem | 100 | 0.8022 | 1.962 | 0.4563 | 0.2931 | nan | nan | nan | nan |
| filter | 100 | 0.04733 | 0.1072 | 0.4844 | 0.3886 | nan | nan | nan | nan |

- seconds：1 仕事の壁時計（1 コア）。met_fraction：代表解が一次最適性の基準を満たした割合。at_bound_mean：境界に張り付いた自由な係数の数の平均。
- 仕事ごとの数値・係数・境界は jobs.csv、予測は predictions.npz（v_hat・ca_hat (仕事, 5, 600)、jobs.csv の行と同じ順）、fold ごとの評価側の濃度平均と分母は folds.npz。
