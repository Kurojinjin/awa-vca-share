# 段階 0.5：時間測定

- fold 1-1、V̂_A だけ。上限 300.0 s、読み込み 0.1 s、実行 302.1 s。上限に達して止めた。終わった処理の数 81。
- max_nfev = None（null は scipy の既定）。境界は作っていない。

## 候補ごとの終点の数・nfev・時間
| candidate | endpoints | nfev_total | seconds_total | nfev_median_per_endpoint | fraction_met |
|---|---|---|---|---|---|
| gated | 1354 | 62606 | 196 | 9 | 0.754 |
| linear | 5604 | 58858 | 105 | 8 | 0.903 |

終わった処理の名前は timing.json の units_done。

## 基線のずれ（Ca、外側学習側）
| fold | records | max_180_199 | median_180_199 | max_179_198 | max_181_200 | max_percent | a_floor_percent | max_over_a_floor |
|---|---|---|---|---|---|---|---|---|
| 1-1 | 48 | 0.000285 | 7.16e-05 | 0.000359 | 0.00111 | 0.0285 | 0.583 | 0.049 |

ずれは F/F0 の単位（max_percent だけ %ΔF/F0）。a_floor^T は学習側の Ca の濃度別平均の刺激前 RMS の 5 濃度の中央値（%ΔF/F0）。
