# Fig5AB の N2 での結合モデルと比べる相手の探索（第 1 段、案 B）

- 位置づけ：Fig5AB の N2 での結合モデルと比べる相手の探索（第 1 段、案 B。docs/fig5_coupled_plan.md 3 節）。split_set 1 の 4 fold × 探索用の seed 3 個で、モデルごとに、12 回の J_V + J_Ca の平均が最小の点を選ぶ（r = 3 の 5 モデル）。外側評価の V・Ca は採点にだけ使う。対応表は data/fig5_refit_recordings.csv（117 記録）。
- 結果フォルダ：results/2026-12-04/fig5_coupled_search/141606。設定：configs/fig5_coupled_search.json（sha256 `391a00ce093efecafdc7c296023fc12772fe4542fdc5623dd31c240954bd09b6`）、引数：processes 9、smoke False。コードの sha256 は config.json。
- データ：data/fig5_refit_recordings.csv（117 記録）、分割表 data/fig5_record_cv/splits.csv。元ファイルの sha256 は読む前に data/source_manifest.csv と照合した。
- 仕事：1200 個（fold ['1-1', '1-2', '1-3', '1-4']、seed [20261211, 20261212, 20261213]）。全体の壁時計 1158 s（9 プロセス）。
- リザバー：N = 128、density = 0.2、spectral_radius = 0.9。結合モデル：E = 2.0 × 学習側の V′ の濃度平均の窓の最大、β = 0.0001、τ_K = 0.4 s、χ_zm の上限 100、開始点 4（Sobol）、max_nfev 400、継続 1 回。
- 選択の規則：モデルごとに、12 回（fold × seed）の J_V + J_Ca の平均が最小の点。

## 選ばれた点

| group | point | model | mean_total | mean_j_v | mean_j_ca |
|---|---|---|---|---|---|
| main_r3 | {"r": 3, "alpha": 0.3, "input_scale": 0.1} | main | 2.399 | 1.879 | 0.5193 |
| oneway_r3 | {"r": 3, "alpha": 0.3, "input_scale": 0.03} | oneway | 2.465 | 1.922 | 0.5427 |
| kq_zero_r3 | {"r": 3, "alpha": 1.0, "input_scale": 0.03} | kq_zero | 2.455 | 1.929 | 0.5255 |
| g5_r3 | {"r": 3, "alpha": 0.3, "input_scale": 1.0} | g5 | 2.484 | 1.912 | 0.5719 |
| direct_r3 | {"r": 3, "alpha": 0.3, "input_scale": 0.03} | direct | 2.456 | 1.908 | 0.5472 |

## モデルごと

| model | n_jobs | seconds_median | seconds_max | j_v_median | j_ca_median | met_fraction | at_bound_mean | nonfinite_evaluations |
|---|---|---|---|---|---|---|---|---|
| main | 240 | 5.371 | 28.43 | 2.038 | 0.4539 | 0.5833 | 2.654 | 0 |
| oneway | 240 | 2.661 | 21.29 | 2.079 | 0.544 | 0.9417 | 2.8 | 0 |
| kq_zero | 240 | 2.541 | 18.98 | 2.062 | 0.5408 | 0.9583 | 2.929 | 0 |
| g5 | 240 | 16.3 | 39.84 | 2.055 | 0.4754 | 0.7083 | 2.217 | 0 |
| direct | 240 | 9.744 | 44.27 | 2.036 | 0.4781 | 0.4667 | 3.438 | 0 |

- seconds：1 仕事の壁時計（1 コア）。met_fraction：代表解が一次最適性の基準を満たした割合。at_bound_mean：境界に張り付いた自由な係数の数の平均。
- 全点の平均は point_means.csv、仕事ごとの数値・係数・境界は jobs.csv、予測は predictions.npz（v_hat・ca_hat (仕事, 5, 600)、jobs.csv の行と同じ順）。

## Fig1D の第 1 段との違い

- データ：プロモーター（Fig1D は odr-10p、Fig5AB は gpa-4p）、記録数（64 と 117）、振幅（Fig5AB は V が 0.3〜0.6 倍、Ca が 0.5〜0.6 倍）、分割の seed。
- 分割の余り：Fig1D は記録数が 4・3 で割り切れて余りが出ない。Fig5AB は割り切れず、余りを先頭の fold から 1 本ずつ配る。fold の大きさ（外側学習 85〜90・外側評価 27〜32）と濃度の内訳が fold で少し違う。
- β：1e-4 は Fig1D の split_set 1 で決めた値で、Fig5AB では選び直さずに流用する（E の倍率 2.0、τ_K なども同じ）。
- 10⁻⁹ の関門：閾値 √(σ_9²/m_9) の m_9（評価側の 10⁻⁹ の記録数）が Fig1D は 2、Fig5AB は 4〜5。同じ規則でも Fig5AB の閾値は小さく（σ_9 が同じなら約 0.65 倍）、関門が厳しい。
- 評価平均の記録数：Fig5AB は 1 fold あたり約 29 本で、Fig1D の 16 本より揺れが小さい。
- 対象：r = 3 の 5 モデル（main・oneway・kq_zero・g5・direct）だけ。tandem・filter（H6）と r の感度は無い。
- Fig5AB の役割：補助評価として手つかずに残すのをやめ、当てはめに使った（docs/ca_record_cv_plan.md）。結果の読みは「Fig1D と同じ向きに出た／出なかった」にとどめる。
