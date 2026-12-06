# 第 1 段：データに現れる性質の確認（記述。方針 C）

- 計画：docs/data_properties_plan.md 第 4 版（関門 2 承認 2026-12-07）。設定は config.json。採否のラベルは付けない。
- データ：Fig1D の N2 64 記録（10⁻⁷ を含む。すでに見たデータで、独立な評価ではない）、Fig5AB の N2 117 記録（すでに探索・解析した別のパネルに同じ手順を当てたもの）。
- 窓・k・S_c の目安・±0.25 s は、データを見たあとに決めた。結論は全体として探索的。

## 応答の大きさ S_c（strength.csv）

| panel | signal | bleach | -9 | -8 | -7 | -6 | -5 |
|---|---|---|---|---|---|---|---|
| Fig1D | Ca | median | 1.6 | 17.5 | 27.5 | 75.9 | 14.5 |
| Fig1D | Ca | record | 4.68 | 17.6 | 34.7 | 83.5 | 57.4 |
| Fig1D | V | none | 0.95 | 3.2 | 2.03 | 6.28 | 3.41 |
| Fig5AB | Ca | median | 2.15 | 4.19 | 10.3 | 45.2 | 49.9 |
| Fig5AB | Ca | record | 7.13 | 4.39 | 12.4 | 54.5 | 53.2 |
| Fig5AB | V | none | 0.72 | 1.48 | 1.46 | 2.35 | 5.18 |

## 問い 1：形の差 D₊（shape.csv）

between = 2 つの濃度から k 本ずつの平均の D₊、within = 同じ濃度の k 本ずつの平均の D₊（2,000 回）。position = 揺れやすいほうの within の分布で、between の中央値以下の割合。

| panel | signal | bleach | pair | k | d_plus_full | loo_min | loo_max | between_median | within1_median | within1_q95 | within2_median | within2_q95 | between_position | included_s2 | included_s3 | included_s5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fig1D | V | none | -8/-7 | 8 | 0.0878 | 0.0765 | 0.106 | 0.159 | 0.206 | 0.311 | 0.115 | 0.17 | 0.119 | True | False | False |
| Fig1D | V | none | -7/-6 | 4 | 0.177 | 0.123 | 0.216 | 0.235 | 0.199 | 0.306 | 0.133 | 0.183 | 0.726 | True | False | False |
| Fig1D | V | none | -6/-5 | 4 | 0.0805 | 0.0698 | 0.116 | 0.187 | 0.133 | 0.183 | 0.213 | 0.414 | 0.389 | True | True | False |
| Fig1D | Ca | median | -8/-7 | 8 | 0.0558 | 0.0439 | 0.0842 | 0.0597 | 0.0374 | 0.149 | 0.0161 | 0.0542 | 0.675 | True | True | True |
| Fig1D | Ca | median | -7/-6 | 4 | 0.0087 | 0.0077 | 0.0116 | 0.0277 | 0.0392 | 0.123 | 0.0238 | 0.0614 | 0.334 | True | True | True |
| Fig1D | Ca | median | -6/-5 | 4 | 0.0232 | 0.0189 | 0.0317 | 0.0425 | 0.0238 | 0.0738 | 0.0411 | 0.117 | 0.52 | True | True | True |
| Fig1D | Ca | record | -8/-7 | 8 | 0.0331 | 0.03 | 0.0523 | 0.0539 | 0.0561 | 0.217 | 0.0274 | 0.0581 | 0.482 | True | True | True |
| Fig1D | Ca | record | -7/-6 | 4 | 0.0092 | 0.0081 | 0.0142 | 0.0291 | 0.0464 | 0.119 | 0.025 | 0.0871 | 0.269 | True | True | True |
| Fig1D | Ca | record | -6/-5 | 4 | 0.0111 | 0.0082 | 0.0212 | 0.0333 | 0.0261 | 0.0871 | 0.0446 | 0.128 | 0.348 | True | True | True |
| Fig5AB | V | none | -8/-7 | 10 | 0.506 | 0.413 | 0.704 | 0.766 | 0.987 | 1.31 | 0.704 | 1.07 | 0.106 | False | False | False |
| Fig5AB | V | none | -7/-6 | 10 | 0.357 | 0.298 | 0.427 | 0.529 | 0.722 | 1.07 | 0.289 | 0.586 | 0.111 | False | False | False |
| Fig5AB | V | none | -6/-5 | 9 | 0.108 | 0.09 | 0.161 | 0.252 | 0.31 | 0.658 | 0.194 | 0.406 | 0.32 | True | False | False |
| Fig5AB | Ca | median | -8/-7 | 10 | 0.0699 | 0.0442 | 0.111 | 0.182 | 0.481 | 1.65 | 0.0362 | 0.105 | 0.136 | True | True | False |
| Fig5AB | Ca | median | -7/-6 | 10 | 0.0308 | 0.021 | 0.0428 | 0.0446 | 0.036 | 0.107 | 0.0272 | 0.11 | 0.633 | True | True | True |
| Fig5AB | Ca | median | -6/-5 | 9 | 0.0242 | 0.0187 | 0.0321 | 0.036 | 0.0301 | 0.138 | 0.0186 | 0.0691 | 0.572 | True | True | True |
| Fig5AB | Ca | record | -8/-7 | 10 | 0.218 | 0.0872 | 0.382 | 0.523 | 1.1 | 1.94 | 0.377 | 1.38 | 0.356 | True | True | False |
| Fig5AB | Ca | record | -7/-6 | 10 | 0.0307 | 0.0105 | 0.107 | 0.0809 | 0.357 | 1.34 | 0.0325 | 0.187 | 0.183 | True | True | True |
| Fig5AB | Ca | record | -6/-5 | 9 | 0.0153 | 0.0112 | 0.0209 | 0.0336 | 0.0379 | 0.197 | 0.0291 | 0.0987 | 0.463 | True | True | True |

## 問い 2：共変動（covariation.csv、pooled = 10⁻⁸〜10⁻⁵ の濃度の中の順位。列の対応を仮定した探索的な結果）

| panel | bleach | window | kind | baseline_mode | n | rho | perm_median | perm_q05 | perm_q95 | perm_position | loo_min | loo_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fig1D | median | onset | response | local | 56 | 0.516 | 0 | -0.224 | 0.223 | 1 | 0.482 | 0.569 |
| Fig1D | median | onset | response | linear | 56 | 0.528 | 0.006 | -0.229 | 0.225 | 1 | 0.497 | 0.566 |
| Fig1D | median | sustained | response | local | 56 | 0.05 | -0.002 | -0.231 | 0.228 | 0.652 | -0.006 | 0.086 |
| Fig1D | median | sustained | response | linear | 56 | 0.112 | -0.001 | -0.226 | 0.227 | 0.799 | 0.059 | 0.149 |
| Fig1D | median | fake_onset_1 | fake | local | 56 | 0.491 | 0.004 | -0.229 | 0.234 | 1 | 0.455 | 0.556 |
| Fig1D | median | fake_onset_1 | fake | linear | 56 | 0.576 | 0.004 | -0.226 | 0.231 | 1 | 0.551 | 0.635 |
| Fig1D | median | fake_onset_2 | fake | local | 56 | 0.526 | -0.006 | -0.231 | 0.231 | 1 | 0.5 | 0.561 |
| Fig1D | median | fake_onset_2 | fake | linear | 56 | 0.719 | -0.004 | -0.225 | 0.219 | 1 | 0.701 | 0.76 |
| Fig1D | median | fake_onset_3 | fake | local | 56 | 0.655 | 0.001 | -0.222 | 0.243 | 1 | 0.636 | 0.709 |
| Fig1D | median | fake_onset_3 | fake | linear | 56 | 0.624 | 0.004 | -0.224 | 0.235 | 1 | 0.605 | 0.7 |
| Fig1D | median | fake_sustained | fake | local | 56 | 0.38 | 0.001 | -0.22 | 0.225 | 0.997 | 0.343 | 0.429 |
| Fig1D | median | fake_sustained | fake | linear | 56 | 0.661 | 0.001 | -0.221 | 0.223 | 1 | 0.642 | 0.722 |
| Fig1D | record | onset | response | local | 56 | 0.56 | 0.003 | -0.226 | 0.239 | 1 | 0.532 | 0.605 |
| Fig1D | record | onset | response | linear | 56 | 0.528 | 0.003 | -0.225 | 0.225 | 1 | 0.497 | 0.566 |
| Fig1D | record | sustained | response | local | 56 | 0.167 | 0.003 | -0.228 | 0.237 | 0.874 | 0.116 | 0.207 |
| Fig1D | record | sustained | response | linear | 56 | 0.112 | 0.002 | -0.224 | 0.231 | 0.788 | 0.059 | 0.149 |
| Fig1D | record | fake_onset_1 | fake | local | 56 | 0.603 | 0.002 | -0.232 | 0.231 | 1 | 0.575 | 0.66 |
| Fig1D | record | fake_onset_1 | fake | linear | 56 | 0.574 | -0.005 | -0.236 | 0.234 | 1 | 0.549 | 0.633 |
| Fig1D | record | fake_onset_2 | fake | local | 56 | 0.613 | -0.002 | -0.233 | 0.217 | 1 | 0.591 | 0.655 |
| Fig1D | record | fake_onset_2 | fake | linear | 56 | 0.719 | -0.007 | -0.221 | 0.225 | 1 | 0.701 | 0.76 |
| Fig1D | record | fake_onset_3 | fake | local | 56 | 0.532 | 0.004 | -0.236 | 0.223 | 1 | 0.504 | 0.601 |
| Fig1D | record | fake_onset_3 | fake | linear | 56 | 0.624 | -0.001 | -0.226 | 0.224 | 1 | 0.605 | 0.7 |
| Fig1D | record | fake_sustained | fake | local | 56 | 0.279 | -0.004 | -0.232 | 0.224 | 0.979 | 0.237 | 0.332 |
| Fig1D | record | fake_sustained | fake | linear | 56 | 0.663 | -0.001 | -0.217 | 0.23 | 1 | 0.644 | 0.724 |
| Fig5AB | median | onset | response | local | 99 | 0.691 | -0.001 | -0.169 | 0.168 | 1 | 0.675 | 0.714 |
| Fig5AB | median | onset | response | linear | 99 | 0.703 | 0.006 | -0.171 | 0.167 | 1 | 0.694 | 0.732 |
| Fig5AB | median | sustained | response | local | 99 | 0.357 | -0.001 | -0.174 | 0.169 | 1 | 0.324 | 0.393 |
| Fig5AB | median | sustained | response | linear | 99 | 0.624 | -0.002 | -0.17 | 0.17 | 1 | 0.609 | 0.65 |
| Fig5AB | median | fake_onset_1 | fake | local | 99 | 0.401 | -0 | -0.165 | 0.165 | 1 | 0.384 | 0.446 |
| Fig5AB | median | fake_onset_1 | fake | linear | 99 | 0.491 | 0.002 | -0.169 | 0.171 | 1 | 0.469 | 0.518 |
| Fig5AB | median | fake_onset_2 | fake | local | 99 | 0.448 | 0.001 | -0.167 | 0.174 | 1 | 0.426 | 0.483 |
| Fig5AB | median | fake_onset_2 | fake | linear | 99 | 0.332 | -0 | -0.166 | 0.171 | 1 | 0.308 | 0.358 |
| Fig5AB | median | fake_onset_3 | fake | local | 99 | 0.597 | 0 | -0.168 | 0.174 | 1 | 0.581 | 0.621 |
| Fig5AB | median | fake_onset_3 | fake | linear | 99 | 0.587 | 0.002 | -0.16 | 0.167 | 1 | 0.572 | 0.627 |
| Fig5AB | median | fake_sustained | fake | local | 99 | 0.39 | -0.001 | -0.175 | 0.172 | 1 | 0.368 | 0.424 |
| Fig5AB | median | fake_sustained | fake | linear | 99 | 0.453 | -0.003 | -0.159 | 0.171 | 1 | 0.427 | 0.48 |
| Fig5AB | record | onset | response | local | 99 | 0.635 | 0.002 | -0.165 | 0.162 | 1 | 0.622 | 0.672 |
| Fig5AB | record | onset | response | linear | 99 | 0.703 | 0.002 | -0.164 | 0.166 | 1 | 0.694 | 0.732 |
| Fig5AB | record | sustained | response | local | 99 | 0.385 | -0 | -0.172 | 0.163 | 1 | 0.352 | 0.422 |
| Fig5AB | record | sustained | response | linear | 99 | 0.624 | -0 | -0.172 | 0.174 | 1 | 0.609 | 0.65 |
| Fig5AB | record | fake_onset_1 | fake | local | 99 | 0.349 | 0.002 | -0.168 | 0.169 | 1 | 0.329 | 0.377 |
| Fig5AB | record | fake_onset_1 | fake | linear | 99 | 0.486 | -0 | -0.162 | 0.157 | 1 | 0.464 | 0.514 |
| Fig5AB | record | fake_onset_2 | fake | local | 99 | 0.45 | -0.003 | -0.163 | 0.169 | 1 | 0.428 | 0.493 |
| Fig5AB | record | fake_onset_2 | fake | linear | 99 | 0.334 | -0.003 | -0.167 | 0.17 | 1 | 0.31 | 0.36 |
| Fig5AB | record | fake_onset_3 | fake | local | 99 | 0.505 | -0 | -0.172 | 0.166 | 1 | 0.486 | 0.537 |
| Fig5AB | record | fake_onset_3 | fake | linear | 99 | 0.589 | 0.008 | -0.164 | 0.171 | 1 | 0.575 | 0.63 |
| Fig5AB | record | fake_sustained | fake | local | 99 | 0.11 | 0.003 | -0.168 | 0.172 | 0.844 | 0.08 | 0.144 |
| Fig5AB | record | fake_sustained | fake | linear | 99 | 0.453 | 0.002 | -0.166 | 0.172 | 1 | 0.427 | 0.48 |

## 問い 3：時間（timing.csv、正なら Ca の信号が遅い。対象は V・Ca とも S_c ≥ 2 の濃度。eligible_s3・s5 の列で目安を変えたときの対象）

dt_mean = 平均波形の t50 の差、dt_median_difference = 各信号で振幅の条件を満たし t50 を算出できた記録の集合での中央値の差（V と Ca で集合は違いうる。n_v・n_ca・n_both を併記）、dt_paired_median = 両方で算出できた列の差の中央値（同じ列番号を同じ個体と仮定）。

| panel | bleach | c | version | dt_mean | half_q05 | half_q95 | dt_median_difference | n_v | n_ca | n_both | dt_paired_median | count_v_boundary | count_ca_boundary | count_v_low_amplitude | count_ca_low_amplitude | eligible_s3 | eligible_s5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fig1D | median | -8 | none | 0.341 | 0.111 | 0.923 | 0.58 | 6 | 9 | 3 | 0.543 | 0 | 0 | 10 | 7 | True | False |
| Fig1D | median | -8 | sigma0.1 | 0.325 | 0.047 | 0.918 | 0.583 | 5 | 9 | 2 | 0.448 | 1 | 0 | 10 | 7 | True | False |
| Fig1D | median | -8 | sigma0.25 | 0.315 | -0.021 | 0.938 | 0.728 | 5 | 9 | 2 | 0.479 | 1 | 0 | 10 | 7 | True | False |
| Fig1D | median | -7 | none | 0.182 | -0.335 | 0.669 | 0.256 | 12 | 16 | 12 | 0.355 | 0 | 0 | 4 | 0 | False | False |
| Fig1D | median | -7 | sigma0.1 | 0.186 | -0.325 | 0.605 | 0.222 | 12 | 16 | 12 | 0.322 | 0 | 0 | 4 | 0 | False | False |
| Fig1D | median | -7 | sigma0.25 | 0.163 | -0.271 | 0.568 | 0.197 | 12 | 16 | 12 | 0.3 | 0 | 0 | 4 | 0 | False | False |
| Fig1D | median | -6 | none | 0.302 | 0.114 | 0.512 | 0.374 | 8 | 8 | 8 | 0.325 | 0 | 0 | 0 | 0 | True | True |
| Fig1D | median | -6 | sigma0.1 | 0.299 | 0.109 | 0.517 | 0.35 | 8 | 8 | 8 | 0.314 | 0 | 0 | 0 | 0 | True | True |
| Fig1D | median | -6 | sigma0.25 | 0.317 | 0.126 | 0.507 | 0.358 | 8 | 8 | 8 | 0.305 | 0 | 0 | 0 | 0 | True | True |
| Fig1D | median | -5 | none | 0.478 | 0.243 | 0.971 | 0.333 | 12 | 15 | 12 | 0.326 | 0 | 0 | 4 | 1 | True | False |
| Fig1D | median | -5 | sigma0.1 | 0.48 | 0.266 | 0.95 | 0.315 | 12 | 15 | 12 | 0.312 | 0 | 0 | 4 | 1 | True | False |
| Fig1D | median | -5 | sigma0.25 | 0.532 | 0.29 | 0.919 | 0.339 | 12 | 15 | 12 | 0.314 | 0 | 0 | 4 | 1 | True | False |
| Fig1D | record | -8 | none | 0.345 | 0.102 | 1.06 | 0.584 | 6 | 8 | 3 | 0.399 | 0 | 0 | 10 | 8 | True | False |
| Fig1D | record | -8 | sigma0.1 | 0.338 | 0.051 | 1.11 | 0.777 | 5 | 8 | 2 | 0.374 | 1 | 0 | 10 | 8 | True | False |
| Fig1D | record | -8 | sigma0.25 | 0.329 | -0.036 | 1.15 | 0.844 | 5 | 8 | 2 | 0.409 | 1 | 0 | 10 | 8 | True | False |
| Fig1D | record | -7 | none | 0.178 | -0.329 | 0.64 | 0.258 | 12 | 16 | 12 | 0.368 | 0 | 0 | 4 | 0 | False | False |
| Fig1D | record | -7 | sigma0.1 | 0.178 | -0.337 | 0.632 | 0.225 | 12 | 16 | 12 | 0.326 | 0 | 0 | 4 | 0 | False | False |
| Fig1D | record | -7 | sigma0.25 | 0.154 | -0.258 | 0.559 | 0.202 | 12 | 16 | 12 | 0.307 | 0 | 0 | 4 | 0 | False | False |
| Fig1D | record | -6 | none | 0.301 | 0.117 | 0.494 | 0.381 | 8 | 8 | 8 | 0.33 | 0 | 0 | 0 | 0 | True | True |
| Fig1D | record | -6 | sigma0.1 | 0.298 | 0.119 | 0.513 | 0.358 | 8 | 8 | 8 | 0.324 | 0 | 0 | 0 | 0 | True | True |
| Fig1D | record | -6 | sigma0.25 | 0.315 | 0.119 | 0.523 | 0.367 | 8 | 8 | 8 | 0.316 | 0 | 0 | 0 | 0 | True | True |
| Fig1D | record | -5 | none | 0.454 | 0.224 | 0.904 | 0.321 | 12 | 16 | 12 | 0.315 | 0 | 0 | 4 | 0 | True | False |
| Fig1D | record | -5 | sigma0.1 | 0.452 | 0.241 | 0.879 | 0.298 | 12 | 16 | 12 | 0.297 | 0 | 0 | 4 | 0 | True | False |
| Fig1D | record | -5 | sigma0.25 | 0.498 | 0.242 | 0.878 | 0.31 | 12 | 16 | 12 | 0.3 | 0 | 0 | 4 | 0 | True | False |
| Fig5AB | median | -6 | none | 0.39 | 0.136 | 0.567 | 0.257 | 9 | 21 | 9 | 0.418 | 0 | 0 | 20 | 8 | False | False |
| Fig5AB | median | -6 | sigma0.1 | 0.345 | 0.108 | 0.561 | 0.248 | 9 | 21 | 9 | 0.331 | 0 | 0 | 20 | 8 | False | False |
| Fig5AB | median | -6 | sigma0.25 | 0.329 | 0.075 | 0.546 | 0.262 | 9 | 21 | 9 | 0.415 | 0 | 0 | 20 | 8 | False | False |
| Fig5AB | median | -5 | none | 0.375 | 0.175 | 0.564 | 0.484 | 7 | 18 | 7 | 0.431 | 0 | 0 | 12 | 1 | True | True |
| Fig5AB | median | -5 | sigma0.1 | 0.321 | 0.167 | 0.501 | 0.383 | 7 | 18 | 7 | 0.437 | 0 | 0 | 12 | 1 | True | True |
| Fig5AB | median | -5 | sigma0.25 | 0.301 | 0.159 | 0.473 | 0.341 | 7 | 18 | 7 | 0.468 | 0 | 0 | 12 | 1 | True | True |
| Fig5AB | record | -6 | none | 0.385 | 0.123 | 0.558 | 0.11 | 9 | 26 | 9 | 0.423 | 0 | 0 | 20 | 3 | False | False |
| Fig5AB | record | -6 | sigma0.1 | 0.339 | 0.11 | 0.549 | 0.278 | 9 | 26 | 9 | 0.332 | 0 | 0 | 20 | 3 | False | False |
| Fig5AB | record | -6 | sigma0.25 | 0.323 | 0.078 | 0.552 | 0.29 | 9 | 26 | 9 | 0.417 | 0 | 0 | 20 | 3 | False | False |
| Fig5AB | record | -5 | none | 0.379 | 0.176 | 0.575 | 0.503 | 7 | 18 | 7 | 0.462 | 0 | 0 | 12 | 1 | True | True |
| Fig5AB | record | -5 | sigma0.1 | 0.325 | 0.16 | 0.498 | 0.4 | 7 | 18 | 7 | 0.431 | 0 | 0 | 12 | 1 | True | True |
| Fig5AB | record | -5 | sigma0.25 | 0.305 | 0.17 | 0.498 | 0.381 | 7 | 18 | 7 | 0.487 | 0 | 0 | 12 | 1 | True | True |

## 合成した変化に対する感度確認（synthetic.csv。元の状態からの変化として読む。e_r は記録ごとの形の違いと雑音を含む残差）

| kind | signal | c | level | true_d_plus | median | q05 | q95 | onset_median | onset_q05 | onset_q95 | sustained_median | sustained_q05 | sustained_q95 | dt_mean | dt_median_difference | half_median | half_q05 | half_q95 | panel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| peak | V | -8 | 0 | 0 | 0.2 | 0.152 | 0.317 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -8 | 0.25 | 0.0034 | 0.205 | 0.141 | 0.297 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -8 | 0.5 | 0.0126 | 0.198 | 0.14 | 0.293 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -8 | 1 | 0.0415 | 0.214 | 0.122 | 0.318 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | V | -8 | 0.5 | 0 | 0.381 | 0.231 | 0.675 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | V | -8 | 2 | 0 | 0.123 | 0.0758 | 0.212 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -6 | 0 | 0 | 0.128 | 0.0967 | 0.169 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -6 | 0.25 | 0.0057 | 0.123 | 0.0921 | 0.166 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -6 | 0.5 | 0.0183 | 0.121 | 0.0882 | 0.173 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -6 | 1 | 0.049 | 0.134 | 0.0818 | 0.184 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | V | -6 | 0.5 | 0 | 0.25 | 0.173 | 0.443 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | V | -6 | 2 | 0 | 0.0799 | 0.0551 | 0.118 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -5 | 0 | 0 | 0.126 | 0.0708 | 0.221 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -5 | 0.25 | 0.0056 | 0.118 | 0.0677 | 0.205 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -5 | 0.5 | 0.0184 | 0.117 | 0.0585 | 0.194 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | V | -5 | 1 | 0.0517 | 0.139 | 0.0748 | 0.216 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | V | -5 | 0.5 | 0 | 0.249 | 0.149 | 0.5 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | V | -5 | 2 | 0 | 0.0729 | 0.0366 | 0.132 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -8 | 0 | 0 | 0.0402 | 0.0074 | 0.124 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -8 | 0.25 | 0.0013 | 0.03 | 0.0072 | 0.137 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -8 | 0.5 | 0.005 | 0.0323 | 0.0078 | 0.166 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -8 | 1 | 0.0185 | 0.0517 | 0.0137 | 0.165 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | Ca | -8 | 0.5 | 0 | 0.0914 | 0.0171 | 0.492 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | Ca | -8 | 2 | 0 | 0.0214 | 0.0041 | 0.0779 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -6 | 0 | 0 | 0.0261 | 0.0089 | 0.0738 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -6 | 0.25 | 0.0037 | 0.0251 | 0.0112 | 0.076 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -6 | 0.5 | 0.0133 | 0.0383 | 0.0137 | 0.101 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -6 | 1 | 0.0429 | 0.0584 | 0.024 | 0.137 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | Ca | -6 | 0.5 | 0 | 0.0584 | 0.0205 | 0.211 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | Ca | -6 | 2 | 0 | 0.0152 | 0.0054 | 0.0397 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -5 | 0 | 0 | 0.0205 | 0.0046 | 0.0588 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -5 | 0.25 | 0.0035 | 0.0175 | 0.0038 | 0.0699 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -5 | 0.5 | 0.0127 | 0.0269 | 0.0057 | 0.0917 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| peak | Ca | -5 | 1 | 0.0413 | 0.0468 | 0.01 | 0.144 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | Ca | -5 | 0.5 | 0 | 0.0396 | 0.0113 | 0.228 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| scale | Ca | -5 | 2 | 0 | 0.0108 | 0.0024 | 0.0302 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig1D |
| common | V+Ca | pooled_-8_to_-5 | 0 | nan | nan | nan | nan | 0.516 | 0.516 | 0.516 | 0.0502 | 0.0502 | 0.0502 | nan | nan | nan | nan | nan | Fig1D |
| common | V+Ca | pooled_-8_to_-5 | 0.1 | nan | nan | nan | nan | 0.519 | 0.471 | 0.556 | 0.0935 | 0.0289 | 0.156 | nan | nan | nan | nan | nan | Fig1D |
| common | V+Ca | pooled_-8_to_-5 | 0.25 | nan | nan | nan | nan | 0.524 | 0.435 | 0.606 | 0.173 | 0.056 | 0.272 | nan | nan | nan | nan | nan | Fig1D |
| common | V+Ca | pooled_-8_to_-5 | 0.5 | nan | nan | nan | nan | 0.608 | 0.493 | 0.703 | 0.344 | 0.181 | 0.463 | nan | nan | nan | nan | nan | Fig1D |
| shift | none | -8 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.341 | 0.58 | 0.366 | 0.109 | 0.885 | Fig1D |
| shift | none | -8 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.439 | 0.686 | 0.453 | 0.204 | 1.1 | Fig1D |
| shift | none | -8 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.634 | 0.867 | 0.65 | 0.413 | 1.25 | Fig1D |
| shift | sigma0.1 | -8 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.325 | 0.583 | 0.315 | 0.0596 | 0.837 | Fig1D |
| shift | sigma0.1 | -8 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.421 | 0.668 | 0.412 | 0.12 | 0.944 | Fig1D |
| shift | sigma0.1 | -8 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.609 | 0.832 | 0.638 | 0.311 | 1.11 | Fig1D |
| shift | sigma0.25 | -8 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.315 | 0.728 | 0.313 | -0.0713 | 0.943 | Fig1D |
| shift | sigma0.25 | -8 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.41 | 0.745 | 0.405 | 0.0518 | 0.974 | Fig1D |
| shift | sigma0.25 | -8 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.596 | 0.932 | 0.605 | 0.241 | 1.18 | Fig1D |
| shift | none | -6 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.302 | 0.374 | 0.289 | 0.107 | 0.545 | Fig1D |
| shift | none | -6 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.402 | 0.474 | 0.385 | 0.204 | 0.586 | Fig1D |
| shift | none | -6 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.602 | 0.674 | 0.595 | 0.403 | 0.78 | Fig1D |
| shift | sigma0.1 | -6 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.299 | 0.35 | 0.296 | 0.112 | 0.505 | Fig1D |
| shift | sigma0.1 | -6 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.399 | 0.45 | 0.394 | 0.233 | 0.599 | Fig1D |
| shift | sigma0.1 | -6 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.599 | 0.65 | 0.626 | 0.459 | 0.803 | Fig1D |
| shift | sigma0.25 | -6 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.317 | 0.358 | 0.316 | 0.134 | 0.5 | Fig1D |
| shift | sigma0.25 | -6 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.417 | 0.458 | 0.421 | 0.242 | 0.597 | Fig1D |
| shift | sigma0.25 | -6 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.617 | 0.658 | 0.605 | 0.411 | 0.818 | Fig1D |
| shift | none | -5 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.478 | 0.333 | 0.464 | 0.245 | 0.862 | Fig1D |
| shift | none | -5 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.578 | 0.433 | 0.606 | 0.377 | 1.03 | Fig1D |
| shift | none | -5 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.778 | 0.633 | 0.767 | 0.569 | 1.28 | Fig1D |
| shift | sigma0.1 | -5 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.48 | 0.315 | 0.489 | 0.265 | 0.961 | Fig1D |
| shift | sigma0.1 | -5 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.58 | 0.415 | 0.566 | 0.364 | 0.961 | Fig1D |
| shift | sigma0.1 | -5 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.78 | 0.615 | 0.756 | 0.564 | 1.22 | Fig1D |
| shift | sigma0.25 | -5 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.532 | 0.339 | 0.536 | 0.263 | 0.898 | Fig1D |
| shift | sigma0.25 | -5 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.632 | 0.439 | 0.652 | 0.42 | 1.03 | Fig1D |
| shift | sigma0.25 | -5 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.832 | 0.639 | 0.814 | 0.578 | 1.13 | Fig1D |
| peak | V | -5 | 0 | 0 | 0.19 | 0.126 | 0.397 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| peak | V | -5 | 0.25 | 0.0055 | 0.198 | 0.117 | 0.428 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| peak | V | -5 | 0.5 | 0.0184 | 0.211 | 0.114 | 0.379 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| peak | V | -5 | 1 | 0.0518 | 0.192 | 0.107 | 0.354 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| scale | V | -5 | 0.5 | 0 | 0.461 | 0.189 | 1.18 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| scale | V | -5 | 2 | 0 | 0.113 | 0.0573 | 0.299 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| peak | Ca | -5 | 0 | 0 | 0.0187 | 0.0037 | 0.0717 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| peak | Ca | -5 | 0.25 | 0.003 | 0.0232 | 0.0037 | 0.0798 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| peak | Ca | -5 | 0.5 | 0.011 | 0.024 | 0.0051 | 0.0911 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| peak | Ca | -5 | 1 | 0.0375 | 0.0477 | 0.0125 | 0.164 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| scale | Ca | -5 | 0.5 | 0 | 0.0459 | 0.0078 | 0.216 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| scale | Ca | -5 | 2 | 0 | 0.0119 | 0.0021 | 0.043 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | Fig5AB |
| common | V+Ca | pooled_-8_to_-5 | 0 | nan | nan | nan | nan | 0.691 | 0.691 | 0.691 | 0.357 | 0.357 | 0.357 | nan | nan | nan | nan | nan | Fig5AB |
| common | V+Ca | pooled_-8_to_-5 | 0.1 | nan | nan | nan | nan | 0.693 | 0.674 | 0.71 | 0.369 | 0.345 | 0.394 | nan | nan | nan | nan | nan | Fig5AB |
| common | V+Ca | pooled_-8_to_-5 | 0.25 | nan | nan | nan | nan | 0.701 | 0.672 | 0.732 | 0.394 | 0.358 | 0.437 | nan | nan | nan | nan | nan | Fig5AB |
| common | V+Ca | pooled_-8_to_-5 | 0.5 | nan | nan | nan | nan | 0.709 | 0.666 | 0.75 | 0.424 | 0.367 | 0.472 | nan | nan | nan | nan | nan | Fig5AB |
| shift | none | -5 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.375 | 0.484 | 0.362 | 0.177 | 0.553 | Fig5AB |
| shift | none | -5 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.475 | 0.584 | 0.474 | 0.295 | 0.711 | Fig5AB |
| shift | none | -5 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.675 | 0.784 | 0.653 | 0.475 | 0.887 | Fig5AB |
| shift | sigma0.1 | -5 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.321 | 0.383 | 0.311 | 0.17 | 0.494 | Fig5AB |
| shift | sigma0.1 | -5 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.421 | 0.483 | 0.415 | 0.268 | 0.596 | Fig5AB |
| shift | sigma0.1 | -5 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.621 | 0.683 | 0.61 | 0.443 | 0.806 | Fig5AB |
| shift | sigma0.25 | -5 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.301 | 0.341 | 0.305 | 0.176 | 0.452 | Fig5AB |
| shift | sigma0.25 | -5 | 0.1 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.401 | 0.441 | 0.393 | 0.266 | 0.546 | Fig5AB |
| shift | sigma0.25 | -5 | 0.3 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | 0.601 | 0.637 | 0.599 | 0.459 | 0.79 | Fig5AB |

## 読み（2026-12-07、critic 1 体を通したあとに追記。材料は docs/data_properties_result_critic_brief.md）

ここより上の表は、解釈の追記の前の版（コミット 80cf57b4）から変えていない。この節は、上の CSV の数値だけから書いた。新しい解析は加えていない。窓・k・S_c の目安・±0.25 s はデータを見たあとに決めたので、どの読みも探索的である。10⁻⁷ を含む Fig1D と Fig5AB は、どちらも独立な評価ではない。

### 要約

- **問い 1（形）**
  - Ca は、濃度の間の D₊ が、同じ濃度の中の分割の D₊ と同じ程度だった。ただしこの方法では、早い山の増加にあたる本当の D₊ 0.04〜0.05 の差も、分割の揺れに埋もれる。読みは「D₊ が 0.05 程度より大きい形の濃度依存は見えなかった。それより小さい差は除けない」までになる。
  - V は、本当の D₊ 0.04〜0.05 の合成した変化でも D₊ がほとんど動かなかった。形の濃度依存は決められない。
  - D₊ は形を保つ倍率の変更でも大きく動く。そのため、濃度の間の D₊ の差を「形の差」とは読めない。
- **問い 2（共変動）**
  - 立ち上がりの窓の ρ（0.52・0.69）は、刺激前の偽の窓（0.33〜0.72）と同程度だった。言えるのは「応答の窓で記録の間の共変動がある」までである。「刺激に特有の共変動」とは言えない。
  - 合成した共通の成分を足しても、立ち上がりの窓の ρ はほとんど動かなかった。
- **問い 3（時間）**
  - 観測した蛍光の t50 は、評価できた条件のすべてで Ca が V より遅かった。平均波形の差は 0.30〜0.53 s である。
  - ただし、条件と記録の数は少ない。この大きさは、文献値の GCaMP6f の応答の遅れ（0.06〜0.48 s）と重なる。そのため「観測信号の時間差」であり、「生理的な順序」とは言えない。

### 問い 1：形の差が小さいのではなく、この方法で差を捉えにくい

結論に使える組は、主の目安（S_c ≥ 3、両方の濃度）を満たす組だけである。

- Ca：Fig1D の 3 組と、Fig5AB の −7/−6・−6/−5。Fig5AB の −8/−7 は下で述べる理由で外す。
- V：Fig1D の −6/−5 だけ。
- 上の表の included_s3 が False の組（V の残りすべて）は、「比べられなかった」組として扱う。その位置（0.11〜0.73）は読まない。

critic の指摘 2 は、材料の表がこの区別を示していなかったことによる。結果の作り方は計画どおりである。

**Ca の濃度の間の D₊（中央値 0.028〜0.060）は、同じ濃度の中の分割の分布の中ほどにある**（位置 0.33〜0.68、褪色の主の扱い）。

- 褪色を記録ごとの直線で除いた版でも、Fig1D は同じ位置にある（0.27〜0.48）。
- ただし、合成した早い山の増加（10〜12 s）の結果を見ると、この方法の感度は低い。Fig1D −6 では、k = 1（本当の D₊ 0.043）を足すと半分どうしの D₊ の中央値は 0.026 から 0.058 に動いた。この値は、k = 0 の 5〜95 %（0.009〜0.074）の中にある。Fig1D −5（本当の D₊ 0.041）、Fig5AB −5（0.038）も同じだった。
- Fig1D −8 では、k = 1 でも本当の D₊ は 0.019 しかない。材料の「0.04〜0.05」は、この濃度には当てはまらない。
- したがって、書けるのは「D₊ が 0.05 程度より大きい形の濃度依存は Ca では見えなかった」までである。「形の差が小さい」とは書かない。
- 感度は早い山の増加でしか確かめていない。持続部の形や時間のずれによる形の変化への感度は、確かめていない。

**V の D₊ は、この残差のもとでは、合成した形の変化に応じなかった。**

- 本当の D₊ は、Fig1D −6 で 0.049、Fig1D −5 で 0.052、Fig5AB −5 で 0.052 である（材料に無かった V の値。critic の指摘 3）。
- それでも、半分どうしの D₊ の中央値は 0.128 → 0.133、0.126 → 0.139、0.190 → 0.191 にしか動かなかった。
- V の形の濃度依存は、この方法では決められない。

**D₊ は形の差と信号残差比の差を分けない**（critic の指摘 6）。

- 形を変えない倍率の変更でも、D₊ は動く。Fig1D −6 では、a = 0.5 で Ca が 0.026 → 0.058（k = 1 と同じ大きさ）、V が 0.128 → 0.25 になった。a = 2 では下がった。
- S_c は濃度によって 1.6〜76 と違う。そのため、濃度の間の D₊ が大きくても「形が違う」とは言えない。小さくても「正の倍率だけで説明できる」とは言えない。

**Fig5AB の Ca −8/−7 は、褪色の扱いで値が大きく変わるので、結論に使わない**（critic の指摘 7）。

- 主の扱い：全記録の D₊ 0.070、位置 0.14。
- 記録ごとの直線：全記録の D₊ 0.22、同じ濃度の中 0.52/1.10。
- 揺れの大きい側は −8（S_c 4.2）で、同じ濃度の中の分割の D₊ の中央値が 0.48 と不安定だった。

### 問い 2：応答の窓の共変動はあるが、刺激に特有の共変動とは言えない

**立ち上がりの窓（10〜13 s）の ρ は、刺激前の偽の窓と同程度だった。**

| 窓 | Fig1D local | Fig1D linear | Fig5AB local | Fig5AB linear |
|---|---|---|---|---|
| 立ち上がりの窓の ρ | 0.52 | 0.53 | 0.69 | 0.70 |
| 偽の窓 3 つの ρ | 0.49〜0.66 | 0.58〜0.72 | 0.40〜0.60 | 0.33〜0.59 |

- 入れ替えの範囲（±0.23・±0.17）よりは大きい。
- ただし、刺激の無い窓でも同じ程度の値が出る。
- したがって、言えるのは「応答の窓で、V と Ca の窓の値が記録の間で共変動する」までである。「刺激に特有の共変動」「V と Ca の応答が連動する」とは言えない。
- 偽の窓の値は、基線の側の記録ごとの揺らぎ（ドリフトなど）を共有していることと整合する。ただし、その成分を特定したわけではない。

**立ち上がりの窓は、合成した共通の成分に対する感度が低い**（critic の指摘 10）。

- 共通の成分 s = 0.5 を足しても、ρ は Fig1D で 0.52 → 0.61、Fig5AB で 0.69 → 0.71 にしか動かなかった。
- 持続の窓（13〜20 s）は、Fig1D で 0.05 → 0.34 と動いた。こちらには感度がある。
- しかし、Fig1D の観測の 0.05 は入れ替えの範囲の内側にある。窓は後づけで、列の対応も仮定である。そのため「共有ゲインが無い」とは言えない。
- Fig5AB の持続の窓は 0.36（linear 0.62）で、基線の扱いで変わる。

**列の対応の仮定は、計画 3.1 のとおり非対称に効く。**

- ρ が高い場合：対応が一部合っていることと整合するが、その証拠としては使わない（循環になるため）。
- ρ が低い場合（Fig1D の持続の窓）：対応の誤りでも同じ値になる。そのため「共変動が無い」とは言えない。

### 問い 3：観測信号の時間差であり、生理的な順序ではない

**評価した条件のすべてで、平均波形の t50 の差は正（Ca の蛍光が遅い）だった。**

- 主の目安 S_c ≥ 3 で評価できた条件は、Fig1D −8・−6・−5 と Fig5AB −5 の 4 つ。平均波形の差は 0.30〜0.53 s で、3 つの平滑化の版と 2 つの褪色の扱いで変わらなかった。
- S_c ≥ 2 で加わる Fig1D −7 は 0.16〜0.19 s で、半分の再標本の範囲が 0 を含む（−0.33〜0.67）。Fig5AB −6 は 0.33〜0.39 s。
- S_c ≥ 5 では、Fig1D −6（0.30〜0.32）と Fig5AB −5（0.30〜0.37）だけが残る。

**0.3〜0.5 s の大きさは、決められる精度に無い。**

- 半分の再標本の 5〜95 % の下端は −0.02〜0.29（Fig1D −8 は 0.11・0.05・−0.02、それ以外は 0.11〜0.29）、上端は 0.47〜0.97 である。
- Fig1D −8 は、2,000 回のうち 108 回（平滑化なし）で t50 が決まらなかった（half_undefined。材料に無かった数）。
- ±0.25 s の目安を超えるかどうかは、決められない。
- ずらした分だけ差が増えるという合成の結果（+0.10・+0.30 s）は、量が加算的に動くことの確認にとどまり、検出の限界を示すものではない（critic の指摘 15）。検出の限界は、上の範囲の幅（0.4〜0.8 s）で述べる。

**時間差の集計は、採用した記録の数と集合で変わる。**

- 中央値の差（V と Ca で採用した記録が違う）は、褪色の主の扱いで 0.20〜0.73 s（記録ごとの直線では 0.11〜0.84 s）。Fig1D −8 は n_v 5〜6・n_ca 9 しかなく、0.58〜0.73 と外れている。
- 記録ごとの差の中央値（列の対応を仮定する補助）は 0.30〜0.54 s。Fig1D −8 は n_both 2〜3 しかないので読まない。
- 記録ごとの t50 は、山の最大が刺激前の SD の 3 倍を超える記録だけで取った。応答の大きい記録に偏っている。
- 外れた記録の数（平滑化なし、褪色は主の扱い）：

| 濃度の範囲 | V（Fig1D） | Ca（Fig1D） | V（Fig5AB） | Ca（Fig5AB） |
|---|---|---|---|---|
| S_c ≥ 3 | 14/40 | 8/40 | 12/19 | 1/19 |
| S_c ≥ 2 | 18/56 | 8/56 | 32/48 | 9/48 |

- 材料の数は S_c ≥ 2 の範囲だった（critic の指摘 1）。主の範囲での数は上の表の 1 行目である。
- 境界例は、Fig1D の平滑化した V の 1 件だった。

**この大きさは、指示薬の応答の遅れと分けられない**（critic の指摘 12）。

- GCaMP6f の文献値（立ち上がり 80 ms・減衰 400 ms）を、二重指数の核 e^(−t/0.4) − e^(−t/0.08) として計算した（データを使わない計算）。
  - 立ち上がりの時定数だけの一次の遅れだと、階段入力の半値は 0.055 s 遅れる。
  - 二重指数の核だと、階段入力の半値は 0.36 s 遅れる。
  - ゆっくり変わる入力に対しては、核の平均の遅れ 0.48 s に近づく。
- 観測の差 0.30〜0.53 s は、この範囲（0.06〜0.48 s）と重なる。
- ただし、t50 は 10〜15 s の最大に対する割合なので、この計算は大きさの目安にとどまる。
- 計画で選んだ ±0.25 s の目安は、立ち上がりの 80 ms をもとにしたもので、減衰の時定数を含む遅れとは別である。

**V の雑音が閾値を早く越えさせる偏りは、確かめていない**（critic の指摘 13）。

- 平均波形の差は、平滑化なし・σ 0.1 s・σ 0.25 s の版でほとんど変わらなかった（例：Fig1D −6 は 0.30・0.30・0.32）。これは、平均波形での偏りが大きくないことと整合する。
- 雑音の大きい V（S_c 3.2〜3.4）の濃度と S_c 6.3 の濃度で、差は一貫した向きに並ばない。
- この偏りを直接確かめる合成（Ca の平均波形に V の刺激前の雑音を足す）は、していない。

したがって、言えるのは次までである。

- 書けること：「観測した蛍光の t50 は、評価した 4 条件（Fig1D 3 濃度、Fig5AB 1 濃度）のすべてで Ca が V より遅い。大きさは 0.1〜0.9 s の範囲で決まらない。この差は、指示薬の文献値から見込まれる遅れと重なる」。
- 書かないこと：「Ca が V より 0.3 s 遅れて上がる」「V が先に動き、Ca が後に続く」。

### 支持すること・支持しないこと

| | 支持する（この条件の範囲で） | 支持しない・決められない |
|---|---|---|
| 問い 1 | Ca：D₊ ≳ 0.05 の早い山の形の濃度依存は見えない | Ca の小さい形の差の有無。V の形の濃度依存。「正の倍率だけで説明できる」 |
| 問い 2 | 応答の窓で V と Ca の窓の値が記録の間で共変動する | 刺激に特有の共変動。共有ゲインの有無。Fig1D の持続の窓で「共変動が無い」 |
| 問い 3 | 観測した蛍光の t50 の差は 4 条件すべてで正 | 差の大きさ（0.25 s を超えるか）。生理的な順序（V → Ca）。指示薬の遅れと雑音の偏りからの分離 |

### critic の指摘と対応

| 番号 | 程度 | 指摘 | 対応 |
|---|---|---|---|
| 1 | 中 | 外れた記録の数が S_c ≥ 2 の範囲 | データで確認。主の範囲（S_c ≥ 3）の数を上の表に加えた |
| 2 | 中 | 目安を満たさない組が表に並ぶ | 計算は計画どおり（included_s3 の列あり）。読みでは「比べられなかった」として除いた |
| 3 | 軽微 | V の本当の D₊ が無い | synthetic.csv にあった（0.049〜0.052）。読みに加えた |
| 4〜6 | 重大 | V は感度が無い／Ca は「捉えにくい」／倍率で D₊ が動く | 数値で確認し、そのとおり書いた。Ca −8 の本当の D₊ が 0.019 であることも加えた |
| 7 | 中 | Fig5AB Ca −8/−7 の褪色依存 | 結論に使わない |
| 8 | 軽微 | 感度は早い山の増加だけ | 限定して書いた |
| 9〜11 | 重大・中 | 立ち上がりの窓と偽の窓が同程度、感度が無い、列の対応の効き方 | そのとおり書いた |
| 12 | 重大 | 指示薬の遅れで 0.3〜0.5 s が出うる | 文献値からの計算（0.06〜0.48 s）を加えた。畳み込みによる確認はしていない |
| 13 | 重大 | V の雑音で閾値を早く越える偏り | 平滑化の版での一致だけを述べ、未確認と書いた |
| 14 | 重大 | 0.25 s 超は安定しない | 再標本の範囲と決まらなかった回数（108 回）を加えて、決められないと書いた |
| 15 | 中 | ずらす合成は自明 | 加算性の確認にとどめた |
| 16 | 中 | 条件が少ない、採用記録の偏り | S_c 2・5 の結果（timing.csv の eligible 列）を加え、Fig1D −8 の記録ごとの差は読まない |
| 17 | 軽微 | 集計の前提の違い | 明記した |

critic の指摘のうち、次の 2 つは新しい解析にあたるので、していない。第 2 段の計画の段階で、必要かどうかを利用者が判断する。

- 指示薬の核を V の平均波形に畳み込む（12）。
- Ca に V の雑音を足して t50 を取り直す（13）。
