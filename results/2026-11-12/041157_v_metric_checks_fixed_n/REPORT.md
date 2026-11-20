# 合成試験の N の固定分母での計算し直し

- 実行：`metric_checks_fixed_n.py configs/v_metric_checks.json results/2026-11-12/040117_v_metric_checks`（実時間 30 s）。利用者の選択 ②（docs/v_metric_plan.md 13.3 節）。この REPORT は実行の後に CSV と config.json から書いた。
- 変えたもの：合成試験の N の分母だけ。d_case = max(RMS_W(y_true), a_floor) を、各ケースの全描画・正しい予測と欠陥の予測・欠陥の大きさ・σ で共通に使う。
- 変えないもの：合成の型、変動の描画（同じ設定 sha256 2b4db404…・同じ乱数 seed で再生成）、閾値、目標の差、σ の候補、M、実データの表。元の 040117 の結果は変更なし（描画ごとの分母の N は参考結果として残る）。

## 結果
- 再生成した M は、元の CSV と完全に一致（curves 1,280 行、single_cases 24 行、mdd 40 行。`pandas.testing.assert_frame_equal`、check_exact）。
- 固定分母の N と M の比較（m_vs_n_fixed.csv、1,304 行）：検出の判定が違う行 0、検出の割合の差の最大 0.0。分位点の線形補間と平方根の順序による境界の違いは、この描画では 0 件だった。
- 分母（case_denominators.csv）：平坦 0.1026（= a_floor）、大 0.645、中 0.669、小 0.272。
- 採用の規則（adoption_n_fixed.csv）：N も M と同じく、σ = 0 を含む全候補で条件 1 が不合格。条件 2 は σ = 0・0.05・0.1 が合格、0.25 が不合格。採否（平滑化は不採用）は変わらない。
- 固定分母の N の平坦なケースの分布（flat_case_n_fixed.csv）：σ = 0 で中央値 1.002、95 パーセンタイル 1.602（描画ごとの分母では 1.000 に張り付いていた）。
