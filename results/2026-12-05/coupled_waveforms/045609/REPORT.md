# Fig5AB の N2 での当てはめ直しの再現波形の列挙（記述）

- 入力：案 A results/2026-12-04/fig5_coupled_evaluation/152645、案 B results/2026-12-04/fig5_coupled_evaluation/153303。判定の 16 fold（split_set 2〜5）。当てはめはしていない。判定には使わない。
- Fig1D の図（results/2026-12-04/coupled_waveforms/101657）と同じ形。段 = モデル（r = 3）、列 = 濃度。黒 = 外側評価の濃度平均の fold 中央値、灰の破線 = 外側学習の濃度平均（帰無）の fold 中央値、色 = 予測（seed 平均）の fold 中央値と 10〜90 % の幅。Ca は褪色を除いた目標の形。
- 縦軸は図ごと（V・Ca）に全パネルでそろえている。Fig1D の図とは縦軸の範囲が違う（Fig5AB は振幅が V 0.3〜0.6 倍、Ca 0.5〜0.6 倍）。
- fold 中央値は時刻ごとに取るので、どの fold の波形とも一致しない形になりうる。

## 案 A（Fig1D の点の流用）

![](case_a/waveforms_v.png)
![](case_a/waveforms_ca.png)

## 案 B（Fig5AB の split_set 1 で探索した点。主）

![](case_b/waveforms_v.png)
![](case_b/waveforms_ca.png)
