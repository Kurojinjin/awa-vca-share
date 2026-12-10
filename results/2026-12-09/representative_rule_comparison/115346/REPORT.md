代表解の規則の感度：best_loss で当てはめ直した本評価に既存の判定を当て、元の判定と 4 段で比べる（docs/representative_rule_sensitivity_plan.md 第 4 版 7・8 節、2026-12-09）。

入力：representative_rule_sensitivity.py の結果フォルダ 3 つ（Fig1D、Fig5AB 案 A、案 B）。
手順：
1. 既存の判定のスクリプトを変えずに当てる（結果はこのフォルダの下の同名のフォルダに入る）：
   coupled_judgment（Fig1D）、fig5_coupled_judgment（案 A・B）、null_comparison（Fig1D の学習平均の帰無）、null_noise_comparison（3 評価 × 帰無 3 つ）。
2. 元の判定（014927、154015、100038、195204）と、比較ごとに 4 段で分類する（判定の split_set 2〜5 の列 *_judge）：
   向きの反転：ΔX の中央値の符号が変わった（どちらかが 0 なら反転としない）。
   同じ：分類が同じで、勝ち数の差 ≤ 2。
   小さな動き：分類が同じで勝ち数が 3 以上動いた。または分類が変わったが、元の判定が閾値の近く
     （勝ち・負けのどちらかが min_wins から 1 以内、または |ΔX の中央値 ± δ_P| ≤ 0.1 δ_P）。
   分類の変化：上のどれにも当たらない。
3. 代表解が入れ替わった仕事の数と、選ばれた解の q_opt・張り付きの数を、新旧・モデル別に出す（判定の split_set 2〜5）。
使い方（リポジトリの直下で）：python representative_rule_comparison.py <Fig1D の新> <案 A の新> <案 B の新>

## 4 段の数（評価 × 種類）

| panel | kind | 分類の変化 | 同じ | 向きの反転 | 小さな動き |
|---|---|---|---|---|---|
| fig1d | null_noise | 1 | 185 | 5 | 7 |
| fig1d | null_train_mean | 1 | 59 | 2 | 4 |
| fig1d | pair | 11 | 31 | 4 | 22 |
| fig5_a | null_noise | 1 | 44 | 0 | 0 |
| fig5_a | null_train_mean | 0 | 15 | 0 | 0 |
| fig5_a | pair | 2 | 9 | 2 | 1 |
| fig5_b | null_noise | 0 | 45 | 0 | 0 |
| fig5_b | null_train_mean | 0 | 15 | 0 | 0 |
| fig5_b | pair | 0 | 12 | 1 | 1 |

## 比較（r = 3、判定の split_set 2〜5）

| panel | kind | hypothesis | r | main | opponent | quantity | old_label | new_label | old_wins | new_wins | old_delta_med | new_delta_med | delta_p_old | delta_p_new | category | group | null |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fig1d | pair | H1 | 3 | main_r3 | oneway_r3 | J | 保留 | 支持 | 11 | 16 | -0.0216 | -0.0809 | 0.0594 | 0.0075 | 小さな動き | nan | nan |
| fig1d | pair | H1 | 3 | main_r3 | oneway_r3 | J_V | 支持 | 支持 | 15 | 16 | -0.0333 | -0.0554 | 0.0241 | 0.0063 | 同じ | nan | nan |
| fig1d | pair | H1 | 3 | main_r3 | oneway_r3 | J_Ca | 区別できない | 支持 | 8 | 12 | -0.0011 | -0.021 | 0.0238 | 0.0096 | 分類の変化 | nan | nan |
| fig1d | pair | H2 | 3 | main_r3 | kq_zero_r3 | J | 保留 | 支持 | 9 | 13 | -0.0015 | -0.0686 | 0.0807 | 0.0077 | 分類の変化 | nan | nan |
| fig1d | pair | H2 | 3 | main_r3 | kq_zero_r3 | J_V | 保留 | 支持 | 15 | 16 | -0.032 | -0.0668 | 0.0359 | 0.0079 | 分類の変化 | nan | nan |
| fig1d | pair | H2 | 3 | main_r3 | kq_zero_r3 | J_Ca | 区別できない | 区別できない | 2 | 5 | 0.025 | 0.0055 | 0.0291 | 0.007 | 小さな動き | nan | nan |
| fig1d | pair | H2 | 3 | main_r3 | kq_zero_r3 | peak | 保留 | 支持 | 16 | 16 | -0.44 | -1.29 | 1.32 | 0.212 | 分類の変化 | nan | nan |
| fig1d | pair | H5 | 3 | main_r3 | g5_r3 | J | 区別できない | 支持 | 8 | 13 | -0.01 | -0.0386 | 0.0675 | 0.0238 | 分類の変化 | nan | nan |
| fig1d | pair | H5 | 3 | main_r3 | g5_r3 | J_V | 区別できない | 支持 | 9 | 13 | -0.0085 | -0.0231 | 0.0473 | 0.0123 | 分類の変化 | nan | nan |
| fig1d | pair | H5 | 3 | main_r3 | g5_r3 | J_Ca | 保留 | 保留 | 9 | 12 | -0.0048 | -0.027 | 0.0425 | 0.0317 | 小さな動き | nan | nan |
| fig1d | pair | H5 | 3 | main_r3 | g5_r3 | post | 区別できない | 保留 | 8 | 11 | 0.0025 | -0.0168 | 0.0467 | 0.0162 | 向きの反転 | nan | nan |
| fig1d | pair | H6 | 3 | main_r3 | tandem | J | 悪い | 区別できない | 4 | 5 | 0.096 | 0.047 | 0.0706 | 0.0109 | 小さな動き | nan | nan |
| fig1d | pair | H6 | 3 | main_r3 | tandem | J_V | 区別できない | 区別できない | 2 | 7 | 0.0184 | 0.0042 | 0.0405 | 0.0239 | 小さな動き | nan | nan |
| fig1d | pair | H6 | 3 | main_r3 | tandem | J_Ca | 悪い | 悪い | 4 | 4 | 0.0758 | 0.0554 | 0.0277 | 0.0136 | 同じ | nan | nan |
| fig1d | pair | upstream | 3 | main_r3 | direct_r3 | J | 悪い | 悪い | 3 | 3 | 0.0683 | 0.0429 | 0.0408 | 0.0057 | 同じ | nan | nan |
| fig1d | pair | upstream | 3 | main_r3 | direct_r3 | J_V | 区別できない | 区別できない | 5 | 6 | 0.0042 | 0.0032 | 0.0245 | 0.0072 | 同じ | nan | nan |
| fig1d | pair | upstream | 3 | main_r3 | direct_r3 | J_Ca | 区別できない | 区別できない | 5 | 5 | 0.0573 | 0.0435 | 0.0211 | 0.0037 | 同じ | nan | nan |
| fig5_a | pair | H1 | 3 | main_r3 | oneway_r3 | J | 区別できない | 保留 | 8 | 10 | -0.0098 | -0.0283 | 0.0255 | 0.0223 | 分類の変化 | nan | nan |
| fig5_a | pair | H1 | 3 | main_r3 | oneway_r3 | J_V | 区別できない | 区別できない | 8 | 9 | -0.0014 | -0.0114 | 0.0215 | 0.0278 | 同じ | nan | nan |
| fig5_a | pair | H1 | 3 | main_r3 | oneway_r3 | J_Ca | 区別できない | 保留 | 8 | 10 | 0.0092 | -0.0136 | 0.0044 | 0.0034 | 向きの反転 | nan | nan |
| fig5_a | pair | H2 | 3 | main_r3 | kq_zero_r3 | J | 保留 | 保留 | 9 | 10 | -0.024 | -0.0283 | 0.021 | 0.0163 | 同じ | nan | nan |
| fig5_a | pair | H2 | 3 | main_r3 | kq_zero_r3 | J_V | 区別できない | 区別できない | 8 | 9 | -0.0014 | -0.0114 | 0.0207 | 0.0247 | 同じ | nan | nan |
| fig5_a | pair | H2 | 3 | main_r3 | kq_zero_r3 | J_Ca | 区別できない | 保留 | 8 | 10 | 0.009 | -0.0143 | 0.0046 | 0.0034 | 向きの反転 | nan | nan |
| fig5_a | pair | H2 | 3 | main_r3 | kq_zero_r3 | peak | 保留 | 保留 | 11 | 11 | -0.794 | -1.34 | 0.0568 | 0.0724 | 同じ | nan | nan |
| fig5_a | pair | H5 | 3 | main_r3 | g5_r3 | J | 区別できない | 保留 | 9 | 10 | -0.0127 | -0.0184 | 0.0222 | 0.0189 | 分類の変化 | nan | nan |
| fig5_a | pair | H5 | 3 | main_r3 | g5_r3 | J_V | 保留 | 保留 | 11 | 11 | -0.0229 | -0.0198 | 0.0222 | 0.0313 | 同じ | nan | nan |
| fig5_a | pair | H5 | 3 | main_r3 | g5_r3 | J_Ca | 保留 | 保留 | 10 | 11 | -0.0132 | -0.0108 | 0.0111 | 0.0103 | 同じ | nan | nan |
| fig5_a | pair | H5 | 3 | main_r3 | g5_r3 | post | 保留 | 保留 | 10 | 10 | -0.0419 | -0.0332 | 0.0317 | 0.0458 | 同じ | nan | nan |
| fig5_a | pair | upstream | 3 | main_r3 | direct_r3 | J | 保留 | 保留 | 9 | 12 | -0.018 | -0.0339 | 0.0286 | 0.0363 | 小さな動き | nan | nan |
| fig5_a | pair | upstream | 3 | main_r3 | direct_r3 | J_V | 保留 | 保留 | 8 | 8 | 0.0061 | 0.0021 | 0.0172 | 0.0254 | 同じ | nan | nan |
| fig5_a | pair | upstream | 3 | main_r3 | direct_r3 | J_Ca | 保留 | 保留 | 11 | 11 | -0.0244 | -0.0326 | 0.0054 | 0.007 | 同じ | nan | nan |
| fig5_b | pair | H1 | 3 | main_r3 | oneway_r3 | J | 保留 | 保留 | 9 | 10 | -0.0077 | -0.01 | 0.0532 | 0.0494 | 同じ | nan | nan |
| fig5_b | pair | H1 | 3 | main_r3 | oneway_r3 | J_V | 区別できない | 区別できない | 7 | 8 | 0.0121 | 0.0033 | 0.0358 | 0.0317 | 同じ | nan | nan |
| fig5_b | pair | H1 | 3 | main_r3 | oneway_r3 | J_Ca | 保留 | 保留 | 7 | 8 | 0.0062 | -0.0014 | 0.0167 | 0.0257 | 向きの反転 | nan | nan |
| fig5_b | pair | H2 | 3 | main_r3 | kq_zero_r3 | J | 保留 | 保留 | 12 | 12 | -0.0236 | -0.0236 | 0.122 | 0.112 | 同じ | nan | nan |
| fig5_b | pair | H2 | 3 | main_r3 | kq_zero_r3 | J_V | 保留 | 保留 | 11 | 11 | -0.0284 | -0.0284 | 0.112 | 0.0728 | 同じ | nan | nan |
| fig5_b | pair | H2 | 3 | main_r3 | kq_zero_r3 | J_Ca | 区別できない | 区別できない | 8 | 9 | -0.0004 | -0.0093 | 0.0169 | 0.018 | 同じ | nan | nan |
| fig5_b | pair | H2 | 3 | main_r3 | kq_zero_r3 | peak | 支持 | 支持 | 13 | 13 | -0.653 | -0.674 | 0.456 | 0.166 | 同じ | nan | nan |
| fig5_b | pair | H5 | 3 | main_r3 | g5_r3 | J | 保留 | 保留 | 10 | 11 | -0.0208 | -0.0285 | 0.0338 | 0.0427 | 同じ | nan | nan |
| fig5_b | pair | H5 | 3 | main_r3 | g5_r3 | J_V | 保留 | 保留 | 10 | 11 | -0.0189 | -0.0239 | 0.0187 | 0.0127 | 同じ | nan | nan |
| fig5_b | pair | H5 | 3 | main_r3 | g5_r3 | J_Ca | 保留 | 支持 | 11 | 13 | -0.0114 | -0.0114 | 0.0082 | 0.0111 | 小さな動き | nan | nan |
| fig5_b | pair | H5 | 3 | main_r3 | g5_r3 | post | 保留 | 保留 | 8 | 8 | -0.0167 | -0.0157 | 0.0757 | 0.0376 | 同じ | nan | nan |
| fig5_b | pair | upstream | 3 | main_r3 | direct_r3 | J | 保留 | 保留 | 12 | 12 | -0.0206 | -0.0223 | 0.0678 | 0.056 | 同じ | nan | nan |
| fig5_b | pair | upstream | 3 | main_r3 | direct_r3 | J_V | 保留 | 保留 | 9 | 10 | -0.0022 | -0.0029 | 0.0618 | 0.053 | 同じ | nan | nan |
| fig5_b | pair | upstream | 3 | main_r3 | direct_r3 | J_Ca | 保留 | 保留 | 11 | 11 | -0.0124 | -0.0175 | 0.0177 | 0.0094 | 同じ | nan | nan |

## 最終の判定（関門・H1 の条件を含む）

| panel | hypothesis | r | main | opponent | primary | old_label | new_label |
|---|---|---|---|---|---|---|---|
| fig1d | H1 | 3 | main_r3 | oneway_r3 | True | 保留 | 支持 |
| fig1d | H1 | 5 | main_r5 | oneway_r5 | False | 保留 | 支持 |
| fig1d | H1 | 10 | main_r10 | oneway_r10 | False | 区別できない | 保留 |
| fig1d | H1 | 20 | main_r20 | oneway_r20 | False | 区別できない | 区別できない |
| fig1d | H2 | 3 | main_r3 | kq_zero_r3 | True | 保留 | 支持 |
| fig1d | H2 | 5 | main_r5 | kq_zero_r5 | False | 保留 | 支持 |
| fig1d | H2 | 10 | main_r10 | kq_zero_r10 | False | 保留 | 支持 |
| fig1d | H2 | 20 | main_r20 | kq_zero_r20 | False | 支持 | 支持 |
| fig1d | H5 | 3 | main_r3 | g5_r3 | True | 区別できない | 保留 |
| fig1d | H5 | 5 | main_r5 | g5_r5 | False | 保留 | 保留 |
| fig1d | H5 | 10 | main_r10 | g5_r10 | False | 保留 | 支持 |
| fig1d | H5 | 20 | main_r20 | g5_r20 | False | 区別できない | 区別できない |
| fig1d | H6 | 3 | main_r3 | tandem | True | 非劣性を満たさない | 非劣性を満たさない |
| fig1d | H6 | 5 | main_r5 | tandem | False | 非劣性を満たさない | 非劣性を満たさない |
| fig1d | H6 | 10 | main_r10 | tandem | False | 非劣性を満たさない | 非劣性を満たさない |
| fig1d | H6 | 20 | main_r20 | tandem | False | 非劣性を満たさない | 非劣性を満たさない |
| fig1d | upstream | 3 | main_r3 | direct_r3 | True | 保留（相手の 10⁻⁹ の関門） | 保留（相手の 10⁻⁹ の関門） |
| fig1d | upstream | 5 | main_r5 | direct_r5 | False | 悪い | 悪い |
| fig1d | upstream | 10 | main_r10 | direct_r10 | False | 悪い | 悪い |
| fig1d | upstream | 20 | main_r20 | direct_r20 | False | 保留（相手の 10⁻⁹ の関門） | 区別できない |
| fig5_a | H1 | 3 | main_r3 | oneway_r3 | True | 区別できない | 保留 |
| fig5_a | H2 | 3 | main_r3 | kq_zero_r3 | True | 保留 | 保留 |
| fig5_a | H5 | 3 | main_r3 | g5_r3 | True | 保留 | 保留 |
| fig5_a | upstream | 3 | main_r3 | direct_r3 | True | 保留 | 保留 |
| fig5_b | H1 | 3 | main_r3 | oneway_r3 | True | 保留 | 保留 |
| fig5_b | H2 | 3 | main_r3 | kq_zero_r3 | True | 支持 | 支持 |
| fig5_b | H5 | 3 | main_r3 | g5_r3 | True | 保留 | 保留 |
| fig5_b | upstream | 3 | main_r3 | direct_r3 | True | 保留 | 保留 |

## 代表解の入れ替わり（判定の仕事）

| group | n_jobs | n_swapped | max_gain | old_met | new_met | old_log10_q_median | new_log10_q_median | old_bound_mean | new_bound_mean | panel |
|---|---|---|---|---|---|---|---|---|---|---|
| direct_r10 | 80 | 11 | 0.478 | 0.338 | 0.2 | -3.47 | -2.93 | 2.95 | 2.9 | fig1d |
| direct_r20 | 80 | 12 | 0.168 | 0.2 | 0.05 | -0.895 | -0.745 | 2.99 | 2.77 | fig1d |
| direct_r3 | 80 | 2 | 0.527 | 0.5 | 0.362 | -5.95 | -5.34 | 2.75 | 2.69 | fig1d |
| direct_r5 | 80 | 6 | 0.421 | 0.238 | 0.15 | -3.87 | -3.66 | 2.65 | 2.65 | fig1d |
| g5_r10 | 80 | 13 | 0.126 | 0.562 | 0.25 | -6.02 | -4.52 | 2.23 | 2 | fig1d |
| g5_r20 | 80 | 7 | 0.093 | 0.725 | 0.6 | -6.06 | -6.03 | 2.12 | 2.02 | fig1d |
| g5_r3 | 80 | 3 | 0.164 | 0.8 | 0.475 | -6.12 | -5.87 | 2.09 | 2.06 | fig1d |
| g5_r5 | 80 | 25 | 0.203 | 0.65 | 0.238 | -6.04 | -4.81 | 1.71 | 1.09 | fig1d |
| kq_zero_r10 | 80 | 0 | 0 | 0.988 | 0.962 | -6.27 | -6.27 | 3.39 | 3.39 | fig1d |
| kq_zero_r20 | 80 | 0 | 0 | 0.988 | 0.95 | -6.24 | -6.21 | 3.89 | 3.89 | fig1d |
| kq_zero_r3 | 80 | 0 | 0 | 1 | 0.962 | -6.34 | -6.32 | 3.01 | 3.01 | fig1d |
| kq_zero_r5 | 80 | 0 | 0 | 1 | 1 | -6.25 | -6.25 | 3.15 | 3.15 | fig1d |
| main_r10 | 80 | 25 | 0.217 | 0.838 | 0.5 | -6.11 | -5.91 | 3.85 | 3.67 | fig1d |
| main_r20 | 80 | 21 | 0.205 | 0.875 | 0.538 | -6.1 | -6.03 | 4.01 | 3.92 | fig1d |
| main_r3 | 80 | 33 | 0.358 | 0.775 | 0.25 | -6.16 | -4.74 | 3.23 | 2.69 | fig1d |
| main_r5 | 80 | 37 | 0.297 | 0.688 | 0.15 | -6.05 | -4.67 | 3.3 | 2.74 | fig1d |
| oneway_r10 | 80 | 0 | 0 | 0.988 | 0.9 | -6.25 | -6.22 | 2.83 | 2.83 | fig1d |
| oneway_r20 | 80 | 2 | 0.01 | 0.988 | 0.875 | -6.21 | -6.21 | 2.99 | 3 | fig1d |
| oneway_r3 | 80 | 0 | 0 | 0.962 | 0.912 | -6.25 | -6.23 | 2.39 | 2.39 | fig1d |
| oneway_r5 | 80 | 0 | 0 | 0.975 | 0.912 | -6.28 | -6.25 | 2.46 | 2.46 | fig1d |
| direct_r3 | 80 | 4 | 0.191 | 0.35 | 0.288 | -3.5 | -3.01 | 3.7 | 3.67 | fig5_a |
| g5_r3 | 80 | 23 | 0.153 | 0.788 | 0.438 | -6.14 | -5.51 | 2.36 | 1.93 | fig5_a |
| kq_zero_r3 | 80 | 12 | 0.018 | 0.875 | 0.662 | -6.18 | -6.09 | 3.44 | 3.33 | fig5_a |
| main_r3 | 80 | 15 | 0.151 | 0.738 | 0.55 | -6.13 | -6.03 | 3.4 | 3.3 | fig5_a |
| oneway_r3 | 80 | 8 | 0.017 | 0.9 | 0.675 | -6.27 | -6.15 | 2.67 | 2.6 | fig5_a |
| direct_r3 | 80 | 4 | 0.067 | 0.6 | 0.538 | -6.07 | -6.02 | 3.2 | 3.2 | fig5_b |
| g5_r3 | 80 | 5 | 0.097 | 0.95 | 0.712 | -6.23 | -6.12 | 1.18 | 1.16 | fig5_b |
| kq_zero_r3 | 80 | 0 | 0 | 1 | 1 | -6.25 | -6.25 | 2.2 | 2.2 | fig5_b |
| main_r3 | 80 | 6 | 0.094 | 0.7 | 0.562 | -6.06 | -6.02 | 2.05 | 2.09 | fig5_b |
| oneway_r3 | 80 | 1 | 0.01 | 0.95 | 0.862 | -6.24 | -6.22 | 2.46 | 2.46 | fig5_b |
