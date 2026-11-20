# V の構造比較のレポート（再現波形・選択済みのパラメータ）

- 探索：results/2026-11-12/155550_v_search。再採点：results/2026-11-13/000239_v_search_rescore。10⁻⁷：results/2026-11-13/020144_v_final_eval（凍結 003609、manifest 6f7e7e6d…）。
- LOCO の波形：h*・β* を固定し、選択用の行列 seed 10 個で作り直した。J_N・濃度別 N0 は記録と相対差 1e-12 以内で一致（reproduction.csv）。
- 10⁻⁷ の波形：保存済みの予測（主条件 β*、最終評価用 seed 5 個、train 4 濃度で再適合）。10⁻⁷ は既知データで、独立なテストではない。
- 解釈と限界は docs/v_validation_conclusion.md（第 3 版）による。このレポートは新しい主張を足さない。
- near_edge：探索範囲の端から対数の単位区間で 0.05 以内（記述だけ）。

## 選択済みのパラメータ

```
 series structure   parameter      value   low  high        z  near_edge
current      S128       alpha   0.055310 0.010   1.0 0.371402      False
current      S128 input_scale   0.511656 0.010   1.0 0.854489      False
current      S128        beta   3.162278   NaN   NaN      NaN      False
current      S256       alpha   0.108769 0.010   1.0 0.518253      False
current      S256 input_scale   0.246266 0.010   1.0 0.695702      False
current      S256        beta   1.000000   NaN   NaN      NaN      False
current T128-tied       alpha   0.118406 0.010   1.0 0.536687      False
current T128-tied input_scale   0.075665 0.010   1.0 0.439448      False
current T128-tied inter_scale   0.997222 0.030   1.0 0.999207       True
current T128-tied        beta  31.622777   NaN   NaN      NaN      False
current      T128     alpha_s   0.040083 0.010   1.0 0.301483      False
current      T128     alpha_v   0.303937 0.010   1.0 0.741392      False
current      T128 input_scale   0.262055 0.010   1.0 0.709196      False
current      T128 inter_scale   0.464023 0.030   1.0 0.781033      False
current      T128        beta 100.000000   NaN   NaN      NaN      False
current T128-both     alpha_s   0.046305 0.010   1.0 0.332814      False
current T128-both     alpha_v   0.220148 0.010   1.0 0.671357      False
current T128-both input_scale   0.267718 0.010   1.0 0.713839      False
current T128-both inter_scale   0.408191 0.030   1.0 0.744473      False
current T128-both        beta  31.622777   NaN   NaN      NaN      False
   wide      S128       alpha   0.053152 0.001   1.0 0.575173      False
   wide      S128 input_scale   0.539498 0.001  10.0 0.682997      False
   wide      S128        beta   3.162278   NaN   NaN      NaN      False
   wide      S256       alpha   0.107552 0.001   1.0 0.677206      False
   wide      S256 input_scale   0.253267 0.001  10.0 0.600894      False
   wide      S256        beta   1.000000   NaN   NaN      NaN      False
   wide T128-tied       alpha   0.113152 0.001   1.0 0.684554      False
   wide T128-tied input_scale   0.035596 0.001  10.0 0.387849      False
   wide T128-tied inter_scale   3.619509 0.001  10.0 0.889662      False
   wide T128-tied        beta 316.227766   NaN   NaN      NaN      False
   wide      T128     alpha_s   0.091315 0.001   1.0 0.653515      False
   wide      T128     alpha_v   0.662465 0.001   1.0 0.940388      False
   wide      T128 input_scale   0.093290 0.001  10.0 0.492459      False
   wide      T128 inter_scale   0.667783 0.001  10.0 0.706159      False
   wide      T128        beta  31.622777   NaN   NaN      NaN      False
   wide T128-both     alpha_s   0.081889 0.001   1.0 0.637742      False
   wide T128-both     alpha_v   0.724132 0.001   1.0 0.953273       True
   wide T128-both input_scale   0.096539 0.001  10.0 0.496175      False
   wide T128-both inter_scale   0.856128 0.001  10.0 0.733135      False
   wide T128-both        beta  31.622777   NaN   NaN      NaN      False
```

## 段階別の N0

```
 series structure   stage        j   n0_c-9   n0_c-8   n0_c-6   n0_c-5   n0_c_7
current      S128  select 0.637210 1.206042 0.595844 0.425369 0.321586      NaN
current      S128 rescore 0.659040 1.268955 0.624056 0.426069 0.317079      NaN
current      S128  minus7      NaN      NaN      NaN      NaN      NaN 0.417824
current      S256  select 0.616204 1.144331 0.649376 0.381897 0.289213      NaN
current      S256 rescore 0.637130 1.203931 0.670585 0.390096 0.283906      NaN
current      S256  minus7      NaN      NaN      NaN      NaN      NaN 0.366972
current T128-tied  select 0.602460 1.249325 0.533294 0.367834 0.259387      NaN
current T128-tied rescore 0.659192 1.421142 0.580890 0.376279 0.258457      NaN
current T128-tied  minus7      NaN      NaN      NaN      NaN      NaN 0.396337
current      T128  select 0.563960 1.131949 0.469643 0.396603 0.257646      NaN
current      T128 rescore 0.605410 1.319570 0.454262 0.394999 0.252808      NaN
current      T128  minus7      NaN      NaN      NaN      NaN      NaN 0.381311
current T128-both  select 0.556198 1.136252 0.464218 0.377309 0.247013      NaN
current T128-both rescore 0.606590 1.329201 0.469694 0.378090 0.249376      NaN
current T128-both  minus7      NaN      NaN      NaN      NaN      NaN 0.381746
   wide      S128  select 0.638421 1.194119 0.593185 0.430616 0.335764      NaN
   wide      S128 rescore 0.665196 1.276374 0.623722 0.431613 0.329074      NaN
   wide      S128  minus7      NaN      NaN      NaN      NaN      NaN 0.418501
   wide      S256  select 0.616227 1.143662 0.650968 0.381246 0.289032      NaN
   wide      S256 rescore 0.632469 1.191411 0.666578 0.388590 0.283295      NaN
   wide      S256  minus7      NaN      NaN      NaN      NaN      NaN 0.365744
   wide T128-tied  select 0.600301 1.226675 0.518196 0.387866 0.268466      NaN
   wide T128-tied rescore 0.621545 1.296739 0.529836 0.392502 0.267101      NaN
   wide T128-tied  minus7      NaN      NaN      NaN      NaN      NaN 0.400663
   wide      T128  select 0.579895 1.218927 0.495291 0.366155 0.239209      NaN
   wide      T128 rescore 0.603715 1.295508 0.506088 0.372461 0.240805      NaN
   wide      T128  minus7      NaN      NaN      NaN      NaN      NaN 0.378813
   wide T128-both  select 0.587297 1.248776 0.485087 0.365256 0.250070      NaN
   wide T128-both rescore 0.609727 1.285855 0.521259 0.373276 0.258519      NaN
   wide T128-both  minus7      NaN      NaN      NaN      NaN      NaN 0.373364
```

## 再現の照合

```
 series structure   j_rel_diff  n0_c-9_rel_diff  n0_c-8_rel_diff  n0_c-6_rel_diff  n0_c-5_rel_diff
current      S128 1.742318e-16              0.0              0.0              0.0              0.0
current      S256 1.801713e-16              0.0              0.0              0.0              0.0
current T128-tied 1.842816e-16              0.0              0.0              0.0              0.0
current      T128 0.000000e+00              0.0              0.0              0.0              0.0
current T128-both 1.996094e-16              0.0              0.0              0.0              0.0
   wide      S128 0.000000e+00              0.0              0.0              0.0              0.0
   wide      S256 1.801647e-16              0.0              0.0              0.0              0.0
   wide T128-tied 1.849445e-16              0.0              0.0              0.0              0.0
   wide      T128 0.000000e+00              0.0              0.0              0.0              0.0
   wide T128-both 0.000000e+00              0.0              0.0              0.0              0.0
```

## 図

- waveforms_by_concentration.png：範囲 × 濃度。観測の平均 ± SD と 5 構造の予測（seed 平均）
- waveforms_seed_spread.png：候補 × 濃度。seed ごとの予測
- parameter_positions.png：探索範囲の中の位置
