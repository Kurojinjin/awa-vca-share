# 外側の評価（128 ノードの本探索の 480 snapshot）

- 探索：results/2026-11-11/153312_structure_search_128。凍結：results/2026-11-12/005716_outer_freeze_manifest/manifest.csv（照合済み）。仕様：docs/outer_evaluation_128_spec.md。実時間 51.3 s。
- 主：Ē = 反復 3 × 評価用 seed 5 の 600 フレーム MSE の平均。Δ = Ē_構造 − Ē_S128（fold ごと、負なら誤差が小さい）。主比較は tpe・512。
- 文言は事前に固定した fold_phrase。4/4 でも「統計的に確証」「一般に優れる」とは言わない。

## S128 との差（fold ごと）

```
 series search_method  budget structure_a structure_b   comparison        role  n_negative  n_positive  n_zero                      phrase  equal_weight_mean  interpolation_mean  extrapolation_mean  delta_fold0  delta_fold1  delta_fold2  delta_fold3
current         sobol     256        S128        S256 main_vs_S128 sensitivity           2           2       0              fold により向きが異なる          -0.000905           -0.002627            0.000818     0.000134    -0.001633    -0.003621     0.001501
current         sobol     256        S128        T128 main_vs_S128 sensitivity           4           0       0           4 fold すべてで誤差が小さい          -0.015363           -0.001328           -0.029398    -0.021369    -0.000396    -0.002260    -0.037427
current         sobol     256        S128   T128-both main_vs_S128 sensitivity           4           0       0           4 fold すべてで誤差が小さい          -0.008242           -0.000952           -0.015532    -0.012550    -0.000173    -0.001731    -0.018513
current         sobol     256        S128   T128-tied main_vs_S128 sensitivity           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.003200           -0.002421           -0.003979    -0.000130     0.001169    -0.006012    -0.007828
current         sobol     512        S128        S256 main_vs_S128 sensitivity           2           2       0              fold により向きが異なる          -0.000477           -0.002583            0.001629     0.000256    -0.002029    -0.003136     0.003002
current         sobol     512        S128        T128 main_vs_S128 sensitivity           4           0       0           4 fold すべてで誤差が小さい          -0.019747           -0.004086           -0.035407    -0.035162    -0.003927    -0.004245    -0.035651
current         sobol     512        S128   T128-both main_vs_S128 sensitivity           4           0       0           4 fold すべてで誤差が小さい          -0.017470           -0.004651           -0.030289    -0.024995    -0.004132    -0.005170    -0.035583
current         sobol     512        S128   T128-tied main_vs_S128 sensitivity           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.003018           -0.001903           -0.004133    -0.000345     0.001622    -0.005428    -0.007921
current           tpe     256        S128        S256 main_vs_S128 sensitivity           2           2       0              fold により向きが異なる           0.001271           -0.002392            0.004934     0.000331    -0.001395    -0.003389     0.009536
current           tpe     256        S128        T128 main_vs_S128 sensitivity           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.013949           -0.002506           -0.025393    -0.011868     0.001384    -0.006395    -0.038918
current           tpe     256        S128   T128-both main_vs_S128 sensitivity           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.010875           -0.001056           -0.020695    -0.013241     0.000962    -0.003075    -0.028149
current           tpe     256        S128   T128-tied main_vs_S128 sensitivity           2           2       0              fold により向きが異なる          -0.000812           -0.001891            0.000267    -0.000549     0.002182    -0.005965     0.001083
current           tpe     512        S128        S256 main_vs_S128     primary           2           2       0              fold により向きが異なる           0.002512           -0.001848            0.006872     0.000351    -0.000479    -0.003217     0.013393
current           tpe     512        S128        T128 main_vs_S128     primary           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.013119           -0.001856           -0.024382    -0.009998     0.001046    -0.004757    -0.038767
current           tpe     512        S128   T128-both main_vs_S128     primary           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.010263           -0.000870           -0.019657    -0.012725     0.001115    -0.002854    -0.026589
current           tpe     512        S128   T128-tied main_vs_S128     primary           2           2       0              fold により向きが異なる          -0.000626           -0.001643            0.000391    -0.000451     0.001942    -0.005228     0.001233
   wide         sobol     256        S128        S256 main_vs_S128 sensitivity           2           2       0              fold により向きが異なる          -0.000081           -0.000049           -0.000113     0.000399     0.001395    -0.001494    -0.000624
   wide         sobol     256        S128        T128 main_vs_S128 sensitivity           4           0       0           4 fold すべてで誤差が小さい          -0.024556           -0.011334           -0.037778    -0.022455    -0.002697    -0.019971    -0.053101
   wide         sobol     256        S128   T128-both main_vs_S128 sensitivity           4           0       0           4 fold すべてで誤差が小さい          -0.018522           -0.005272           -0.031773    -0.010027    -0.000251    -0.010292    -0.053519
   wide         sobol     256        S128   T128-tied main_vs_S128 sensitivity           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.013275           -0.001673           -0.024877    -0.000876     0.001553    -0.004899    -0.048877
   wide         sobol     512        S128        S256 main_vs_S128 sensitivity           2           2       0              fold により向きが異なる          -0.000632           -0.001228           -0.000036     0.000552     0.000216    -0.002672    -0.000624
   wide         sobol     512        S128        T128 main_vs_S128 sensitivity           4           0       0           4 fold すべてで誤差が小さい          -0.021184           -0.010597           -0.031772    -0.010822    -0.003578    -0.017615    -0.052721
   wide         sobol     512        S128   T128-both main_vs_S128 sensitivity           4           0       0           4 fold すべてで誤差が小さい          -0.019285           -0.006411           -0.032160    -0.011428    -0.001131    -0.011691    -0.052892
   wide         sobol     512        S128   T128-tied main_vs_S128 sensitivity           2           2       0              fold により向きが異なる          -0.014510           -0.002846           -0.026173     0.000056     0.000672    -0.006365    -0.052402
   wide           tpe     256        S128        S256 main_vs_S128 sensitivity           2           2       0              fold により向きが異なる          -0.001097           -0.000955           -0.001238     0.000053     0.000946    -0.002857    -0.002529
   wide           tpe     256        S128        T128 main_vs_S128 sensitivity           2           2       0              fold により向きが異なる          -0.015010           -0.003674           -0.026346     0.000139     0.001291    -0.008639    -0.052831
   wide           tpe     256        S128   T128-both main_vs_S128 sensitivity           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.006983           -0.003019           -0.010947    -0.001277     0.000248    -0.006286    -0.020617
   wide           tpe     256        S128   T128-tied main_vs_S128 sensitivity           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.012057           -0.001853           -0.022261    -0.000695     0.001254    -0.004961    -0.043827
   wide           tpe     512        S128        S256 main_vs_S128     primary           2           2       0              fold により向きが異なる          -0.001074           -0.001082           -0.001066     0.000397     0.000942    -0.003105    -0.002529
   wide           tpe     512        S128        T128 main_vs_S128     primary           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.015913           -0.004204           -0.027621    -0.000498     0.001268    -0.009676    -0.054745
   wide           tpe     512        S128   T128-both main_vs_S128     primary           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.010543           -0.002515           -0.018571    -0.000373     0.000985    -0.006015    -0.036769
   wide           tpe     512        S128   T128-tied main_vs_S128     primary           3           1       0 4 fold 中 3 fold で小さいが、例外がある          -0.013864           -0.002099           -0.025629    -0.000571     0.001241    -0.005440    -0.050686
```

## 範囲・方法・予算の間の符号の一覧（等重みの平均の符号）

```
structure_b  current・sobol・256  current・sobol・512  current・tpe・256  current・tpe・512  wide・sobol・256  wide・sobol・512  wide・tpe・256  wide・tpe・512
       S256                 -1                 -1                1                1              -1              -1            -1            -1
       T128                 -1                 -1               -1               -1              -1              -1            -1            -1
  T128-both                 -1                 -1               -1               -1              -1              -1            -1            -1
  T128-tied                 -1                 -1               -1               -1              -1              -1            -1            -1
```

## 基準の予測（fold ごと）

```
   baseline  fold  held_out  mse_all  mse_pre  mse_stim  mse_post
       zero     0      -9.0 0.036102 0.038403  0.045383  0.024522
train3_mean     0      -9.0 0.288576 0.041298  0.769213  0.055217
       zero     1      -8.0 0.069231 0.009682  0.166765  0.031246
train3_mean     1      -8.0 0.043158 0.017579  0.081092  0.030802
       zero     2      -6.0 0.306183 0.013527  0.799822  0.105201
train3_mean     2      -6.0 0.134468 0.035100  0.319062  0.049241
       zero     3      -5.0 0.307928 0.043677  0.777781  0.102328
train3_mean     3      -5.0 0.129059 0.037921  0.312474  0.036781
```

表：outer_mse_seed.csv、predictions.npz、rep_all・fold_mse・fold_mse_intervals・fold_delta・delta_summary・condition_overview・fold_delta_intervals・baselines・baseline_compare・inner_outer_agreement.csv。
