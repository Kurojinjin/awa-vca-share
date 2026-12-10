# Fig5AB の N2 での結合モデルと比べる相手の本評価（第 2 段、案 B）

- 位置づけ：Fig5AB の N2 での結合モデルと比べる相手の本評価（第 2 段。docs/fig5_coupled_plan.md 3 節）。第 1 段の選択の点（案 A は Fig1D の第 1 段、案 B は Fig5AB の第 1 段）の r = 3 の 5 モデルで、全 20 fold × 評価用の seed 5 個を当てはめて採点・保存する。判定の集計は含めない。共通の設定（SHARED、分割表を除く）は第 1 段の config.json と同じでなければならない（実行の前に照合する）。対応表は data/fig5_refit_recordings.csv（117 記録）。
- 結果フォルダ：results/2026-12-09/representative_rule_sensitivity/104858。設定：configs/fig5_coupled_evaluation.json（sha256 `79f2e6bf441c5c5b3ca0544668d07501d746e72f81a2ea04d089bbb15fd7ae40`）、第 1 段：results/2026-12-04/fig5_coupled_search/141606（data/fig5_record_cv/splits.csv）、引数：processes 18、case B、smoke False。コードの sha256 は config.json。
- データ：data/fig5_refit_recordings.csv（117 記録）、分割表 data/fig5_record_cv/splits.csv。元ファイルの sha256 は読む前に data/source_manifest.csv と照合した。
- 仕事：500 個（点 5 × fold 20 × seed 5）。seed [20261221, 20261222, 20261223, 20261224, 20261225]（第 1 段の seed [20261211, 20261212, 20261213] と重ならない）。全体の壁時計 400 s（18 プロセス）。
- 条件：w の罰則 β = 0.0001、E = 2.0 × 学習側の V′ の濃度平均の窓の最大、開始点 4（Sobol）、max_nfev 400、継続 1 回。
- 採点：外側評価の濃度平均への J = (1/4) Σ_c MSE_c/d_c²（4 濃度、窓 200〜599、d は学習側、Ca は褪色を除いた目標）。判定の集計はこの結果に含めない。

## 使った点（第 1 段の選択）

| group | point |
|---|---|
| main_r3 | {"r": 3, "alpha": 0.3, "input_scale": 0.1} |
| oneway_r3 | {"r": 3, "alpha": 0.3, "input_scale": 0.03} |
| kq_zero_r3 | {"r": 3, "alpha": 1.0, "input_scale": 0.03} |
| g5_r3 | {"r": 3, "alpha": 0.3, "input_scale": 1.0} |
| direct_r3 | {"r": 3, "alpha": 0.3, "input_scale": 0.03} |

## モデルごと

| model | n_jobs | seconds_median | seconds_max | j_v_median | j_ca_median | met_fraction | at_bound_mean | nonfinite_evaluations | nonfinite_stops |
|---|---|---|---|---|---|---|---|---|---|
| main | 100 | 11.28 | 56.8 | 2.057 | 0.4669 | 0.55 | 1.99 | 0 | 1 |
| oneway | 100 | 4.716 | 15.39 | 2.032 | 0.4617 | 0.87 | 2.44 | 0 | 0 |
| kq_zero | 100 | 6.63 | 13.89 | 2.07 | 0.4494 | 1 | 2.21 | 0 | 0 |
| g5 | 100 | 28.79 | 56.17 | 2.063 | 0.4608 | 0.72 | 1.15 | 0 | 0 |
| direct | 100 | 12.7 | 54.24 | 2.037 | 0.4639 | 0.55 | 3.17 | 0 | 1 |

- seconds：1 仕事の壁時計（1 コア）。met_fraction：代表解が一次最適性の基準を満たした割合。at_bound_mean：境界に張り付いた自由な係数の数の平均。
- 仕事ごとの数値・係数・境界は jobs.csv、予測は predictions.npz（v_hat・ca_hat (仕事, 5, 600)、jobs.csv の行と同じ順）、fold ごとの評価側の濃度平均と分母は folds.npz。

## Fig1D の第 2 段との違い

- データ：プロモーター（Fig1D は odr-10p、Fig5AB は gpa-4p）、記録数（64 と 117）、振幅（Fig5AB は V が 0.3〜0.6 倍、Ca が 0.5〜0.6 倍）、分割の seed。
- 分割の余り：Fig1D は記録数が 4・3 で割り切れて余りが出ない。Fig5AB は割り切れず、余りを先頭の fold から 1 本ずつ配る。fold の大きさ（外側学習 85〜90・外側評価 27〜32）と濃度の内訳が fold で少し違う。
- β：1e-4 は Fig1D の split_set 1 で決めた値で、Fig5AB では選び直さずに流用する（E の倍率 2.0、τ_K なども同じ）。
- 10⁻⁹ の関門：閾値 √(σ_9²/m_9) の m_9（評価側の 10⁻⁹ の記録数）が Fig1D は 2、Fig5AB は 4〜5。同じ規則でも Fig5AB の閾値は小さく（σ_9 が同じなら約 0.65 倍）、関門が厳しい。
- 評価平均の記録数：Fig5AB は 1 fold あたり約 29 本で、Fig1D の 16 本より揺れが小さい。
- 対象：r = 3 の 5 モデル（main・oneway・kq_zero・g5・direct）だけ。tandem・filter（H6）と r の感度は無い。
- Fig5AB の役割：補助評価として手つかずに残すのをやめ、当てはめに使った（docs/ca_record_cv_plan.md）。結果の読みは「Fig1D と同じ向きに出た／出なかった」にとどめる。
