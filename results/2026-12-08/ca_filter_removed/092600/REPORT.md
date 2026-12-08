ca_filter_removed の保存波形の別の描き方 2 つ（記述。新しい順伝播・当てはめ・判定はしない。利用者の依頼 2026-12-08）。

入力：results/2026-12-08/ca_filter_removed/082717/waveforms.npz（観測 (F, 5, 600)、フィルタあり・なし (F, S, 5, 600)。F = 16 fold、S = 5 seed）。
図 1（fold_lines_<panel>.png）：時刻ごとの中央値を取らず、16 fold の線をそのまま重ねる。行 = 観測・フィルタあり・フィルタなし、列 = 濃度。
    予測は fold ごとの seed 平均。予測の行には、観測の 16 本を薄い灰色で重ねる。
図 2（mean_waveforms.png）：16 fold の平均（予測は fold × seed の平均）。
    各記録は 16 fold のうちちょうど 4 回ずつ評価側に入るので、観測の fold 平均の平均は全記録の平均にほぼ一致する
    （Fig1D は fold の濃度ごとの記録数が一定なので、fold ごとの褪色の補正 ρ の違いを除いて一致。Fig5AB は記録数が 4〜8 本で変わるので近似）。
使い方（リポジトリの直下で）：python ca_filter_removed_views.py

## 図

![](fold_lines_Fig1D.png)

![](fold_lines_Fig5AB_case_b.png)

![](mean_waveforms.png)

フィルタなしの線は、フィルタありで当てはめた係数から z を読んだもので、当てはめ直したモデルの予測ではない。
