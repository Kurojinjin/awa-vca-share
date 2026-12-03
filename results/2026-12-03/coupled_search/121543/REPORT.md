# 結合モデルと比べる相手の探索（第 1 段）

- 位置づけ：結合モデルと比べる相手の探索（第 1 段。docs/coupled_evaluation_plan.md 2 節・6 節・6.1 節）。split_set 1 の 4 fold × 探索用の seed 3 個で、モデルと r ごとに、12 回の J_V + J_Ca の平均が最小の点を選ぶ。外側評価の V・Ca は採点にだけ使う。 対応表は data/recordings.csv（v_ca_record_covariation.load が読む）。
- 結果フォルダ：results/2026-12-03/coupled_search/121543。設定：configs/coupled_search.json（sha256 `32e9edda0d299261d3b9ec89558d11c1253b83b280814fb4fe56583639071d26`）、引数：processes 9、smoke False。コードの sha256 は config.json。
- 仕事：5784 個（fold ['1-1', '1-2', '1-3', '1-4']、seed [20261211, 20261212, 20261213]）。全体の壁時計 8947 s（9 プロセス）。
- リザバー：N = 128、density = 0.2、spectral_radius = 0.9。結合モデル：E = 2.0 × 学習側の V′ の濃度平均の窓の最大、β = 0.0001、τ_K = 0.4 s、χ_zm の上限 100、開始点 4（Sobol）、max_nfev 400、継続 1 回。
- 選択の規則：group（モデルと r）ごとに、12 回（fold × seed）の J_V + J_Ca の平均が最小の点。リッジの β は内側 3 fold で選ぶ（候補 35 点、configs/record_cv_outer.json の beta_main）。

## 選ばれた点

| group | point | model | mean_total | mean_j_v | mean_j_ca |
|---|---|---|---|---|---|
| main_r20 | {"r": 20, "alpha": 0.1, "input_scale": 0.1} | main | 0.8891 | 0.5384 | 0.3507 |
| oneway_r20 | {"r": 20, "alpha": 0.1, "input_scale": 0.03} | oneway | 0.885 | 0.5561 | 0.329 |
| kq_zero_r20 | {"r": 20, "alpha": 0.1, "input_scale": 0.03} | kq_zero | 0.8832 | 0.5533 | 0.3299 |
| g5_r20 | {"r": 20, "alpha": 0.1, "input_scale": 0.1} | g5 | 0.9135 | 0.5485 | 0.365 |
| direct_r20 | {"r": 20, "alpha": 0.1, "input_scale": 0.1} | direct | 0.8329 | 0.5486 | 0.2843 |
| main_r10 | {"r": 10, "alpha": 0.1, "input_scale": 0.03} | main | 0.884 | 0.5347 | 0.3493 |
| oneway_r10 | {"r": 10, "alpha": 0.3, "input_scale": 0.03} | oneway | 0.8806 | 0.5537 | 0.3269 |
| kq_zero_r10 | {"r": 10, "alpha": 0.3, "input_scale": 0.03} | kq_zero | 0.8816 | 0.5559 | 0.3257 |
| g5_r10 | {"r": 10, "alpha": 0.1, "input_scale": 0.03} | g5 | 0.9067 | 0.5426 | 0.3642 |
| direct_r10 | {"r": 10, "alpha": 0.1, "input_scale": 0.03} | direct | 0.8129 | 0.5266 | 0.2863 |
| main_r5 | {"r": 5, "alpha": 0.03, "input_scale": 0.1} | main | 0.8911 | 0.5452 | 0.3458 |
| oneway_r5 | {"r": 5, "alpha": 0.03, "input_scale": 0.03} | oneway | 0.9339 | 0.5838 | 0.3501 |
| kq_zero_r5 | {"r": 5, "alpha": 0.1, "input_scale": 0.03} | kq_zero | 0.9165 | 0.5903 | 0.3263 |
| g5_r5 | {"r": 5, "alpha": 0.03, "input_scale": 0.1} | g5 | 0.9125 | 0.5403 | 0.3722 |
| direct_r5 | {"r": 5, "alpha": 0.03, "input_scale": 0.3} | direct | 0.8201 | 0.5336 | 0.2865 |
| main_r3 | {"r": 3, "alpha": 0.03, "input_scale": 0.1} | main | 0.9023 | 0.5428 | 0.3595 |
| oneway_r3 | {"r": 3, "alpha": 0.1, "input_scale": 0.03} | oneway | 0.9407 | 0.5819 | 0.3588 |
| kq_zero_r3 | {"r": 3, "alpha": 0.1, "input_scale": 0.03} | kq_zero | 0.9322 | 0.5938 | 0.3384 |
| g5_r3 | {"r": 3, "alpha": 0.3, "input_scale": 0.03} | g5 | 0.9227 | 0.5535 | 0.3692 |
| direct_r3 | {"r": 3, "alpha": 0.03, "input_scale": 0.03} | direct | 0.8312 | 0.527 | 0.3042 |
| tandem | {"alpha_s": 0.1, "alpha_v": 0.3, "input_scale": 0.1, "inter_scale": 1.0} | tandem | 0.8142 | 0.5272 | 0.287 |
| filter | {"n_filters": 16} | filter | 0.9883 | 0.5497 | 0.4385 |

## モデルごと

| model | n_jobs | seconds_median | seconds_max | j_v_median | j_ca_median | met_fraction | at_bound_mean | nonfinite_evaluations |
|---|---|---|---|---|---|---|---|---|
| main | 960 | 6.418 | 50.67 | 0.5551 | 0.2572 | 0.6844 | 3.052 | 0 |
| oneway | 960 | 4.563 | 56.89 | 0.6589 | 0.2555 | 0.9635 | 2.786 | 0 |
| kq_zero | 960 | 4.609 | 51.77 | 0.6584 | 0.2562 | 0.9948 | 3.131 | 0 |
| g5 | 960 | 28.87 | 105.6 | 0.5497 | 0.2443 | 0.5208 | 2.091 | 0 |
| direct | 960 | 17.43 | 155.9 | 0.5271 | 0.1997 | 0.5719 | 3.169 | 0 |
| tandem | 972 | 0.4654 | 0.9414 | 0.5166 | 0.1851 | nan | nan | nan |
| filter | 12 | 0.03104 | 0.03173 | 0.5013 | 0.3629 | nan | nan | nan |

- seconds：1 仕事の壁時計（1 コア。当てはめ 2 段・Sobol 開始点を含む）。met_fraction：代表解が一次最適性の基準を満たした割合。at_bound_mean：境界に張り付いた自由な係数の数の平均。
- 全点の平均は point_means.csv、仕事ごとの数値・係数・境界は jobs.csv、予測は predictions.npz（v_hat・ca_hat (仕事, 5, 600)、jobs.csv の行と同じ順）。
