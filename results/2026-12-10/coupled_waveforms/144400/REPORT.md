# 64 開始点の探索の代表解の再現波形の列挙（記述）

- 入力：64 開始点の探索（search_coverage_check）の best_loss/（主）と best_met/。判定の 16 fold（split_set 2〜5）。当てはめはしていない。判定には使わない。
- 4 開始点の図と同じ形。段 = モデル（r = 3）、列 = 濃度。黒 = 外側評価の濃度平均の fold 中央値、灰の破線 = 外側学習の濃度平均（帰無）の fold 中央値、色 = 予測（seed 平均）の fold 中央値と 10〜90 % の幅。Ca は褪色を除いた目標の形。縦軸は図ごとに全パネルでそろえている。
- fold 中央値は時刻ごとに取るので、どの fold の波形とも一致しない形になりうる。

## Fig1D（results/2026-12-09/search_coverage_check/214527。4 開始点の図：results/2026-12-04/coupled_waveforms/101657）

### best_loss（fold 16）

![](fig1d/best_loss/waveforms_v.png)
![](fig1d/best_loss/waveforms_ca.png)

### best_met（fold 16）

![](fig1d/best_met/waveforms_v.png)
![](fig1d/best_met/waveforms_ca.png)

## Fig5AB 案 A（results/2026-12-09/search_coverage_check/225619。4 開始点の図：results/2026-12-05/coupled_waveforms/045609/case_a）

### best_loss（fold 16）

![](fig5_a/best_loss/waveforms_v.png)
![](fig5_a/best_loss/waveforms_ca.png)

### best_met（fold 16）

![](fig5_a/best_met/waveforms_v.png)
![](fig5_a/best_met/waveforms_ca.png)

## Fig5AB 案 B（results/2026-12-10/search_coverage_check/001203。4 開始点の図：results/2026-12-05/coupled_waveforms/045609/case_b）

### best_loss（fold 16）

![](fig5_b/best_loss/waveforms_v.png)
![](fig5_b/best_loss/waveforms_ca.png)

### best_met（fold 16）

![](fig5_b/best_met/waveforms_v.png)
![](fig5_b/best_met/waveforms_ca.png)
