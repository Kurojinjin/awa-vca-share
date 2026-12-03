# 20 fold の観測と予測の波形（記述的な可視化）

**位置づけ**：全得点（20 fold の採点・集計）を見た後の記述的な可視化。モデル選択・設定の調整・主張の追加には使わない。学習・再採点・検定はしていない。
既存の結果・図は上書きしていない。

## 条件
- 計画：2026-11-27 に利用者と合意（範囲・縦軸・照合・記録の条件）。
- 予測：各 fold の凍結 frozen/predictions.npz（sha256 を freeze_manifest.json と照合）。分母：frozen/preprocessing.npz。Q_c：各 fold の scores.csv（再計算しない）。
- 観測：外側評価 16 ペアの V を、採点と同じ関数（rd.read_voltage・rs.concentration_means）で読み直した濃度別平均。data/source/ は読むだけ。
- 平滑化なし。10⁻⁹ の列だけ縦軸を拡大。

## 照合（全 20 fold、描く前にまとめて実施。許容差 1e-12、緩めない）

| 照合 | 行数 | 最大の相対差 | 判定 |
|---|---|---|---|
| M_c＝scores.csv | 1200 | 4.61e-15 | 一致 |
| d＝preprocessing | 100 | 6.69e-16 | 一致 |
| 記録の平均＝観測平均 | 100 | 0 | 一致 |

相対差の定義：記録の平均は max_t|差|/max_t|観測平均|、M_c は |差|/|scores.csv の m|、d は |差|/|preprocessing の d|。全行は checks.csv。

## 出力

- 主図 20 枚、補足図 20 枚、概観図 1 枚（各 svg・pdf・png）。
- waveforms_by_fold.csv：行 = (分割セット, fold, 濃度, フレーム)、列 = 観測と 12 系列（%ΔF/F₀）。
- records_by_fold.csv：個々の評価記録（long）。scales_by_fold.csv：d・a・a_floor・下限の有無。q_by_fold.csv：scores.csv の Q_c・M_c・d の写し。
- captions_ja.md：図注案と d_c^T の表。inputs.json：入力・コードの sha256 と読んだ V の列。

## 支持すること・支持しないこと

- この出力は、保存済みの予測と観測の波形を同じ図の上で見比べられるようにしただけで、新しい比較結果ではない。
- 図の見た目から、モデルの優劣・機構・構造の要不要を結論しない。件数・平均差は 115611・140450 の集計を正とする。
- 生成コード：v_waveform_comparison.py（sha256 2a2b727ea932c42c5f18b2444e6ee43405ef081a2426e5c2ff17c805d41801e3）。
