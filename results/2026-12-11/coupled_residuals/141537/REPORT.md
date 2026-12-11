# 64 開始点の探索の代表解の fold ごとの残差の図（記述）

## 入力

- 64 開始点の探索（search_coverage_check）の best_loss/（主）と best_met/。判定の 16 fold（split_set 2〜5）。保存済みの予測 predictions.npz と評価平均だけを使い、当てはめはしていない。判定には使わない。
- Fig1D：results/2026-12-09/search_coverage_check/214527
- Fig5AB 案 A：results/2026-12-09/search_coverage_check/225619
- Fig5AB 案 B：results/2026-12-10/search_coverage_check/001203

## 図の定義

段 = モデル（r = 3 の 5 つ）、列 = 濃度（10⁻⁹〜10⁻⁵）。縦軸はパネルごと（パネルの中ではモデルと帰無が同じ軸）。薄い網 = 採点の窓（フレーム 200〜599）。色 = モデルの fold 中央値と 10〜90 % の幅、灰（破線 = 中央値）= 帰無（外側学習の濃度平均）。

- 図 a（residual_v・residual_ca）：r_f(k) = ŷ_f(k) − ȳ_f(k)。ŷ_f = seed 平均の予測、ȳ_f = 評価平均。帰無は 学習平均 − ȳ_f。単位 %ΔF/F0（Ca は褪色を除いた目標）。y = 0 の線あり。
- 図 b（squared_error_v・squared_error_ca）：e_f(k) = (1/S) Σ_s (ŷ_{f,s}(k) − ȳ_f(k))² / d_{f,c}²（seed ごとに二乗してから seed で平均）。帰無は (学習平均 − ȳ_f)² / d²。無次元。
- 図 c（band_v・band_ca）：太線 = 予測（seed 平均）の fold 中央値、帯 = その ± σ/√m の fold 中央値、細い灰 = fold ごとの評価平均（16 本）。σ_{f,c}(k) = その fold の外側学習の濃度 c の記録の時刻 k の標準偏差（ddof = 1。評価側の記録は使わない）、m_{f,c} = 評価側の濃度 c の記録数（2〜5 本程度）。帯は「m 本の評価平均が、個体のばらつきだけならおよそ収まる範囲」（±1 SD 相当）。予測は fold で少し違うので、帯は中央値で代表させた近似。縦軸はパネルごと。
- 図 d（standardized_v・standardized_ca）：z_f(k) = (ŷ_f(k) − ȳ_f(k)) / (σ_{f,c}(k)/√m_{f,c})（無次元、fold ごとに正確に計算）。帰無は (学習平均 − ȳ_f)/(σ/√m)。±1（点線）・±2（破線）。縦軸は全パネル共通。z_exceedance.csv は窓 W の (fold, フレーム) のうち |z| > 2 の割合（σ を少数の記録から推定するので、揺らぎだけでも 5 % より多くなる。帰無と並べて読む）。10⁻⁷ などの刺激前の区間は σ が小さく z が大きく振れるが、採点の窓の外。σ には 4.5 Hz の成分も含まれる（補正・除外はしない）。
- 数値は residual_summary.csv（data, rule, signal, kind, group（帰無は null）, concentration, frame, median, q10, q90）。

## 読み方の注意

- 曲線は時刻ごとの fold 中央値と 10〜90 % で、どの fold の曲線とも一致しない。
- 符号つきの残差（図 a）は fold 間で打ち消しうる。誤差の大きさは図 b で読む。
- 図 a・b・c は 2 版：縦軸がパネルごとの版（パネルの間で高さを比べてはいけない）と、共通の縦軸の版（ファイル名の末尾 _shared。モデル・濃度の間で大きさを比べられるが、小さい濃度の形はつぶれる。図 b の _shared は採点の 4 濃度だけで共通にし、10⁻⁹ の列は 10⁻⁹ どうしで別の範囲：10⁻⁹ は分母が小さく値が 40 近くまで振れ、含めると 4 濃度がつぶれるため、2026-12-11 利用者の指示）。図 d は共通の縦軸だけ。
- 10⁻⁹ は採点の外（J は 10⁻⁸〜10⁻⁵ の 4 濃度）。図 b の 10⁻⁹ の分母は inputs の d5 の 10⁻⁹ の値。10⁻⁸〜10⁻⁵ は run の d（J と同じ）。
- results/2026-12-10/coupled_waveforms/144400 の図は時刻ごとの中央値で、観測と帰無は fold 平均で一致するため当てはまりを良く見せる（Fig1D・V で中央値の曲線どうしの J_V 0.126 に対し、判定の量 0.459）。この図はそれを補う記述であり、判定は変えない。

## 検査

- 図 b の量を窓 W で平均し 4 濃度で平均した値が、jobs.csv の j_v・j_ca の seed 平均と相対 1e-09 以内（全 20 fold、モデル 5 つ × V・Ca）。帰無は inputs の train_j_v・train_j_ca と同じ基準。通らなければ ValueError で止まる設計で、全て通った。

| データ | 規則 | fold（描画） | 図 b の検査の最大の相対差 |
|---|---|---|---|
| Fig1D | best_loss | 16 | 5.13e-16 |
| Fig1D | best_met | 16 | 5.61e-16 |
| Fig5AB 案 A | best_loss | 16 | 6.07e-16 |
| Fig5AB 案 A | best_met | 16 | 4.55e-16 |
| Fig5AB 案 B | best_loss | 16 | 3.89e-16 |
| Fig5AB 案 B | best_met | 16 | 4.15e-16 |

## 10⁻⁹ の分母と d5・d の差（記録。検査ではない）

10⁻⁹ の分母は既存の j5 と同じ d5（5 濃度で決めた下限 a_floor を含む。analyses/coupled_fig1d/judgment.py の 5 濃度の誤差の分母）。4 濃度の d は 4 濃度で決めた下限なので、d5 の 10⁻⁸〜10⁻⁵ とは下限が効く濃度で違う。図 b の 4 濃度は J と一致させるため run の d を使う（判定には影響しない）。下の表は、20 fold のうち d5 の 4 濃度分が run の d と相対 1e-09 を超えて違う fold の数と、最大の相対差。

| データ | 規則 | 信号 | 違う fold（/20） | 最大の相対差 |
|---|---|---|---|---|
| Fig1D | best_loss | v | 0 | 0 |
| Fig1D | best_loss | ca | 0 | 0 |
| Fig1D | best_met | v | 0 | 0 |
| Fig1D | best_met | ca | 0 | 0 |
| Fig5AB 案 A | best_loss | v | 4 | 0.174 |
| Fig5AB 案 A | best_loss | ca | 0 | 0 |
| Fig5AB 案 A | best_met | v | 4 | 0.174 |
| Fig5AB 案 A | best_met | ca | 0 | 0 |
| Fig5AB 案 B | best_loss | v | 4 | 0.174 |
| Fig5AB 案 B | best_loss | ca | 0 | 0 |
| Fig5AB 案 B | best_met | v | 4 | 0.174 |
| Fig5AB 案 B | best_met | ca | 0 | 0 |

## Fig1D

### best_loss

![](fig1d/best_loss/band_v.png)
![](fig1d/best_loss/band_v_shared.png)
![](fig1d/best_loss/standardized_v.png)
![](fig1d/best_loss/residual_v.png)
![](fig1d/best_loss/residual_v_shared.png)
![](fig1d/best_loss/squared_error_v.png)
![](fig1d/best_loss/squared_error_v_shared.png)
![](fig1d/best_loss/band_ca.png)
![](fig1d/best_loss/band_ca_shared.png)
![](fig1d/best_loss/standardized_ca.png)
![](fig1d/best_loss/residual_ca.png)
![](fig1d/best_loss/residual_ca_shared.png)
![](fig1d/best_loss/squared_error_ca.png)
![](fig1d/best_loss/squared_error_ca_shared.png)

### best_met

![](fig1d/best_met/band_v.png)
![](fig1d/best_met/band_v_shared.png)
![](fig1d/best_met/standardized_v.png)
![](fig1d/best_met/residual_v.png)
![](fig1d/best_met/residual_v_shared.png)
![](fig1d/best_met/squared_error_v.png)
![](fig1d/best_met/squared_error_v_shared.png)
![](fig1d/best_met/band_ca.png)
![](fig1d/best_met/band_ca_shared.png)
![](fig1d/best_met/standardized_ca.png)
![](fig1d/best_met/residual_ca.png)
![](fig1d/best_met/residual_ca_shared.png)
![](fig1d/best_met/squared_error_ca.png)
![](fig1d/best_met/squared_error_ca_shared.png)

## Fig5AB 案 A

### best_loss

![](fig5_a/best_loss/band_v.png)
![](fig5_a/best_loss/band_v_shared.png)
![](fig5_a/best_loss/standardized_v.png)
![](fig5_a/best_loss/residual_v.png)
![](fig5_a/best_loss/residual_v_shared.png)
![](fig5_a/best_loss/squared_error_v.png)
![](fig5_a/best_loss/squared_error_v_shared.png)
![](fig5_a/best_loss/band_ca.png)
![](fig5_a/best_loss/band_ca_shared.png)
![](fig5_a/best_loss/standardized_ca.png)
![](fig5_a/best_loss/residual_ca.png)
![](fig5_a/best_loss/residual_ca_shared.png)
![](fig5_a/best_loss/squared_error_ca.png)
![](fig5_a/best_loss/squared_error_ca_shared.png)

### best_met

![](fig5_a/best_met/band_v.png)
![](fig5_a/best_met/band_v_shared.png)
![](fig5_a/best_met/standardized_v.png)
![](fig5_a/best_met/residual_v.png)
![](fig5_a/best_met/residual_v_shared.png)
![](fig5_a/best_met/squared_error_v.png)
![](fig5_a/best_met/squared_error_v_shared.png)
![](fig5_a/best_met/band_ca.png)
![](fig5_a/best_met/band_ca_shared.png)
![](fig5_a/best_met/standardized_ca.png)
![](fig5_a/best_met/residual_ca.png)
![](fig5_a/best_met/residual_ca_shared.png)
![](fig5_a/best_met/squared_error_ca.png)
![](fig5_a/best_met/squared_error_ca_shared.png)

## Fig5AB 案 B

### best_loss

![](fig5_b/best_loss/band_v.png)
![](fig5_b/best_loss/band_v_shared.png)
![](fig5_b/best_loss/standardized_v.png)
![](fig5_b/best_loss/residual_v.png)
![](fig5_b/best_loss/residual_v_shared.png)
![](fig5_b/best_loss/squared_error_v.png)
![](fig5_b/best_loss/squared_error_v_shared.png)
![](fig5_b/best_loss/band_ca.png)
![](fig5_b/best_loss/band_ca_shared.png)
![](fig5_b/best_loss/standardized_ca.png)
![](fig5_b/best_loss/residual_ca.png)
![](fig5_b/best_loss/residual_ca_shared.png)
![](fig5_b/best_loss/squared_error_ca.png)
![](fig5_b/best_loss/squared_error_ca_shared.png)

### best_met

![](fig5_b/best_met/band_v.png)
![](fig5_b/best_met/band_v_shared.png)
![](fig5_b/best_met/standardized_v.png)
![](fig5_b/best_met/residual_v.png)
![](fig5_b/best_met/residual_v_shared.png)
![](fig5_b/best_met/squared_error_v.png)
![](fig5_b/best_met/squared_error_v_shared.png)
![](fig5_b/best_met/band_ca.png)
![](fig5_b/best_met/band_ca_shared.png)
![](fig5_b/best_met/standardized_ca.png)
![](fig5_b/best_met/residual_ca.png)
![](fig5_b/best_met/residual_ca_shared.png)
![](fig5_b/best_met/squared_error_ca.png)
![](fig5_b/best_met/squared_error_ca_shared.png)

## ファイルの sha256

- analyses/search_checks/residual_waveforms.py：1db0a2929f342edfc97485584265ce62f75c6ee2a5313492296e430be5c5536f
- awa_vca/figures/waveforms.py：3eec8b3528dd66894bfbcdfded6be406e56d656265e914eb4bfc87aa5f8d293a
- configs/coupled_judgment.json：81edbee9a3a36a408498b0bad3233f782bcf3d0715565a1831834dc70daed83a
- results/2026-12-09/search_coverage_check/214527/best_loss/jobs.csv：ca5fac870f70fe151c67e6e4d5782dc26bfd62e322a3ad4383797939056d54d0
- results/2026-12-09/search_coverage_check/214527/best_met/jobs.csv：ce1a2852ca80fc5c7997dda99e308b9539dad2b817533b1f788d01109288eb53
- configs/fig5_coupled_judgment.json：2f02e25a3557aed1fc7d9dcabd46f98701922eb9837af976c455daaa225529c7
- results/2026-12-09/search_coverage_check/225619/best_loss/jobs.csv：6475d7ace8110dfe3d4724beab966f5a76719d7bd92bf7bcb9b78c79ef28af76
- results/2026-12-09/search_coverage_check/225619/best_met/jobs.csv：f183e2fb708ae38bd8bb69c6bb723123f62996105d7f394b4faf77aadb794440
- results/2026-12-10/search_coverage_check/001203/best_loss/jobs.csv：c24382bb41235a51d16d1562ffae777d4b0c6a0c78b72e6719e9286566e65fd7
- results/2026-12-10/search_coverage_check/001203/best_met/jobs.csv：c69095393a6af9a799092d25f608298cd599cb201c1c7bf807d9f110ec09e192

## |z| > 2 の割合（best_loss、窓 W、判定の 16 fold、採点の 4 濃度で平均）

0.05（揺らぎだけで正規の場合）は目安にならない：σ を学習側の少数の記録（濃度あたり 3〜20 本程度）から推定するので裾が重く、フレーム間にも相関がある。帰無（null）の値（学習平均自体の揺れも含む）と並べて、モデルが帰無より少ないかで読む。濃度ごと・best_met は z_exceedance.csv。

| data | signal | main_r3 | oneway_r3 | kq_zero_r3 | g5_r3 | direct_r3 | null |
|---|---|---|---|---|---|---|---|
| Fig1D | v | 0.122 | 0.132 | 0.131 | 0.121 | 0.124 | 0.139 |
| Fig1D | ca | 0.134 | 0.143 | 0.133 | 0.139 | 0.123 | 0.131 |
| Fig5AB 案 A | v | 0.132 | 0.134 | 0.134 | 0.131 | 0.132 | 0.152 |
| Fig5AB 案 A | ca | 0.081 | 0.073 | 0.075 | 0.085 | 0.091 | 0.079 |
| Fig5AB 案 B | v | 0.131 | 0.132 | 0.133 | 0.134 | 0.132 | 0.152 |
| Fig5AB 案 B | ca | 0.084 | 0.067 | 0.067 | 0.083 | 0.090 | 0.079 |
