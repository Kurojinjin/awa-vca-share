# 結合モデルの本評価の再現波形の列挙（記述）

- 入力：results/2026-12-03/coupled_evaluation/231132。判定の 16 fold（split_set 2〜5）。当てはめはしていない。判定には使わない。
- 段 = モデル（r = 3 と tandem・filter）、列 = 濃度。黒 = 外側評価の濃度平均の fold 中央値、灰の破線 = 外側学習の濃度平均（帰無）の fold 中央値、色 = 予測（seed 平均）の fold 中央値と 10〜90 % の幅。Ca は褪色を除いた目標の形。
- fold 中央値は時刻ごとに取るので、どの fold の波形とも一致しない形になりうる。

![](waveforms_v.png)
![](waveforms_ca.png)
