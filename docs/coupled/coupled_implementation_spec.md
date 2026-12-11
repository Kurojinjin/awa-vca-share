# 結合モデルと比較モデルの実装：詳細設計（2026-12-03 時点）

- **位置づけ**：2026-12-02〜03 に実装した、結合モデル（spec A）、比較モデル、探索（第 1 段）、本評価（第 2 段）の詳細設計。コードと設定から書き起こした記述で、判断や解釈は含めない。
- **正とする文書**：モデルの式は `docs/coupled/coupled_update_spec.md` の A 節、評価の方針と判定は `docs/coupled/coupled_evaluation_plan.md`（第 3 版、6・6.1 節を含む）。この文書と食い違う場合はコードが実際の動作で、食い違い自体を記録の対象にする。
- **状態**：探索（第 1 段）の本番は `results/2026-12-03/coupled_search/103010/` で実行中（2026-12-03 10:30 開始）。本評価（第 2 段）と判定の集計は未実行。判定の集計のスクリプトは未作成。

---

## 1. ファイルの一覧

| 種類 | パス | 中身 |
|---|---|---|
| モデル | `awa_vca/coupled_update.py` | 主のモデル（spec A.3）。一方向・k_q = 0 もここで、係数を物理の値で固定して作る |
| モデル | `awa_vca/coupled_voltage_brake.py` | G5（電位の遅い成分 v̄ によるブレーキ） |
| モデル | `awa_vca/coupled_direct.py` | 直接の経路（主成分 → z の線形項） |
| 特徴 | `awa_vca/tandem_readout.py` | 二段のリザバーの行列と状態（読み出しは含まない） |
| 特徴 | `awa_vca/filter_readout.py` | 線形フィルタの特徴（読み出しは含まない） |
| 実行 | `coupled_stage0_timing.py` | 第 0 段（1 fold・1 seed の時間の測定） |
| 実行 | `coupled_search.py` | 第 1 段（探索）。共通の関数（データ、特徴、当てはめ、採点、保存）もここにある |
| 実行 | `coupled_evaluation.py` | 第 2 段（本評価）。`coupled_search.py` の関数を import する |
| 確認 | `beta_scale_check.py` | 主成分の RMS 化と、β の目安の確認。`inner_curve`・`BETAS`・`features` を探索が再利用する |
| 設定 | `configs/coupled_stage0_timing.json`、`configs/coupled_search.json`、`configs/coupled_evaluation.json` | 2 節以降の値 |
| テスト | `tests/test_coupled_update.py`（5 本）、`tests/test_coupled_controls.py`（7 本） | 10 節 |

再利用している既存の関数：

- `awa_vca/ca_prior_sensitivity.py`（cps）：`Region`、`unit_to_x`、`residual_vector`、`sobol_unit`、`run_least_squares`、`fit_series`、`representative`
- `awa_vca/record_cv_objective.py`（ro）：`denominators`、`ridge_weights`、`amplitude_scale`
- `awa_vca/record_cv_scoring.py`（rs）：`concentration_means`、`window_mse`、`normalized_mse`、`fold_score`
- `awa_vca/single_reservoir.py`、`awa_vca/reservoir.py`（`_recurrent_matrix`）、`awa_vca/data.py`（`stimulus`）、`awa_vca/passive_voltage.py`（`decay`、`first_order_filter`）
- `v_ca_record_covariation.load`、`concentration_weight_check.py`（`FOUR`、`T`、`T_PRE`、`pre_slope`）

---

## 2. データと分割

- **記録**：`data/recordings.csv` に載った 64 記録（V と Ca の同時記録、5 濃度 10⁻⁹〜10⁻⁵）。`v_ca_record_covariation.load()` で、V′（基準補正済み）と Ca′（刺激前の平均を引いた Ca）を (64, 600) で読む。
- **時間**：600 フレーム、Δt = 0.05 s（20 Hz）。刺激はフレーム 200〜399（`data.stimulus`：u = (log10 c + 10)·1[200 ≤ k ≤ 399]）。
  - 採点の窓 W はフレーム 200〜599 の 400 フレーム。
  - 刺激前はフレーム 0〜199 で、その時刻の平均は t̄_pre = 4.975 s。
- **分割**：`data/record_cv/splits.csv`。5 組（split_set 1〜5）× 外側 4 fold で 20 fold。各 fold は外側学習 48 記録・外側評価 16 記録で、外側学習の中には内側 3 fold の番号（`inner_fold`）がある。
- **濃度の扱い**
  - 予測は 5 濃度（10⁻⁹ を含む）× 600 フレームで作り、保存する。
  - 学習と採点は 4 濃度（10⁻⁸〜10⁻⁵）だけ。外側学習のうち 10⁻⁹ の記録は学習に使わない（fold 1-1 では 48 のうち 42 記録が残る）。
- **外側評価の使い方**：濃度ごとの平均（5 濃度、(5, 600)）を作り、採点にだけ使う。当てはめ、β の選択、E・ρ・d の計算には使わない。

---

## 3. fold ごとに学習側だけから決める量（`coupled_search.fold_data`）

| 量 | 定義 | 単位 |
|---|---|---|
| ρ（褪色の傾き） | 外側学習の**全** 48 記録（10⁻⁹ を含む）それぞれの Ca′ の刺激前（0〜199）の直線の傾きの、中央値 | 1/s（%ΔF/F0 毎秒） |
| Ca の目標 | Ca′ − ρ(t − t̄_pre)。学習側・評価側の両方から同じ ρ で除く | %ΔF/F0 |
| 濃度平均 ȳ_c | 学習側の 4 濃度ごとの記録の平均 (4, 600)。V と Ca（褪色を除いたもの）で別々 | %ΔF/F0 |
| d_c（分母） | `ro.denominators`：a_c = 窓 W での ȳ_c の RMS、a_floor = 濃度平均の刺激前 RMS の中央値、d_c = max(a_c, a_floor)。4 濃度では a_floor は効かない | %ΔF/F0 |
| A_T | `ro.amplitude_scale`：学習側の V の濃度平均の窓での max\|ȳ_c(t)\| | %ΔF/F0 |
| E（Ca の平衡電位、固定） | e_factor × 学習側の V の濃度平均の窓での最大値（max ȳ_c(t)）。e_factor の主は 2.0 | %ΔF/F0 |

- `ro.denominators` の引数 w2_coefficient = 0.5 と w3_ratio = 100 は警告にしか効かず、計算は変えない。
- fold 1-1 の値（第 0 段で記録）：ρ = −0.0841 /s、A_T = 2.685、E = 5.370。

---

## 4. 特徴（入力側）

### 4.1 単一のリザバー（結合モデル 5 つが共有する）

- x_k = (1 − α) x_{k−1} + α tanh(W x_{k−1} + W_in u_k)。x_{−1} = 0 で、バイアスはない（u = 0 なら x = 0 が固定点）。
- 行列は `single_reservoir.make_matrices(seed, N = 128, density = 0.2, spectral_radius = 0.9, input_scale)`。
  - `SeedSequence(seed).spawn(2)` の 0 番目から W を、1 番目から W_in を作る。
  - W は一様 (−1, 1) を確率 0.2 で残し、最大固有値の絶対値を 0.9 にそろえる。W_in は一様 (−input_scale, input_scale)。
- 状態 X は 5 濃度の刺激で計算する：(5, 600, 128)。観測は使わない。

### 4.2 主成分と RMS 化（`coupled_search.rms_components`）

1. X を (5·600, 128) に並べ、**中心化せずに**特異値分解する。右特異ベクトルの上位 r 本を P_r (128, r) とする。
2. F = X P_r (5, 600, r)。
3. 各成分を、刺激だけ（5 濃度 × 600 フレーム）での RMS で割る：ξ = F / RMS(F)。RMS が 0 なら止める。
4. 中心化しないので、静止状態は ξ = 0 のまま。

- `beta_scale_check.features(...)["rms"]` と差 0 で一致することを確かめた（implementer の確認、結果は保存していない）。
- 学習には ξ の 4 濃度の部分 (4, 600, r)、予測には 5 濃度すべてを使う。

### 4.3 二段のリザバー（`awa_vca/tandem_readout.py`）

- 1 段目：x_S,k = (1 − α_S) x_S,k−1 + α_S tanh(W x_S,k−1 + W_in u_k)。W・W_in は 4.1 と**同じ行列**（同じ seed・N・density・spectral_radius・input_scale なら一致する）。
- 2 段目：x_V,k = (1 − α_V) x_V,k−1 + α_V tanh(W_V x_V,k−1 + W_VS x_S,k)。同じフレームの x_S,k を受け取る。
  - W_V と W_VS は `SeedSequence(seed).spawn(4)` の 2 番目と 3 番目の子（0 始まり）から作る。1 段目が使う 0・1 番目とは重ならない。
  - W_V は `reservoir._recurrent_matrix`（1 段目と同じ作り方）。W_VS は一様 (−inter_scale, inter_scale) の (128, 128) で密。
- 読み出しには x_V (5, 600, 128) をそのまま使う。RMS 化はせず、切片も置かない。

### 4.4 線形フィルタ（`awa_vca/filter_readout.py`）

- 時定数 τ_j は 0.05〜50 s の対数の間隔で 16 個（`np.geomspace`）。
- y_j[k] = a_j y_j[k−1] + (1 − a_j) u[k]、a_j = exp(−Δt/τ_j)、y_j[−1] = 0。特徴は (5, 600, 16)。
- 乱数は使わない。切片は置かない。

---

## 5. モデル

### 5.1 主のモデル（`awa_vca/coupled_update.py`、spec A.3）

**状態と初期値**（k = 0）：v = 0、m = m_rest、q = 0、z = 0、z̃ = 0。フレーム 1〜599 を更新する。

**1 フレームの更新**（この順に計算する）：

```
I_k  = ξ_k · w
h    = 1 / (1 + c_zm · max(z_{k−1}, 0))
m_k  = a_m m_{k−1} + (1 − a_m) · σ((v_{k−1} − θ)/s) · h
q_k  = (E − v_{k−1}) · (m_k − m_rest)                 （g_q = 1）
v_k  = a_v v_{k−1} + (1 − a_v) · (I_k + k_q q_k − g_z z_{k−1})
z_k  = a_z z_{k−1} + (1 − a_z) · τ_z q_k
z̃_k  = a_K z̃_{k−1} + (1 − a_K) z_k
V̂_k  = v_k、  Ĉa_k = b_C z̃_k
```

- 記号：a_τ = exp(−Δt/τ)、σ はロジスティック関数、θ = s·ln((1 − m_rest)/m_rest)（m_rest を学習し、θ はそこから導く）。
- τ_K = 0.4 s に固定（指示薬のフィルタ）。
- 2 本のブレーキは、どちらも前のフレームの z_{k−1} を使う。
- Ĉa は褪色を除いた形。観測の式 ŷ_C = b_C z̃ + ρ(t − t̄_pre) と Ca′ を比べることは、両辺から ρ(t − t̄_pre) を除いて比べることと同じ。
- 実装：600 フレームのループは numba の `run_frames`（`@njit(cache=True)`、濃度ごとのスカラーのループ）。numpy の照合用の版 `simulate_reference`（`step` を 1 フレームずつ呼ぶ）を残し、全フレームで 10⁻¹² 以内の一致をテストで確かめている。
- 発散したときの非有限値は置き換えない。

**係数と範囲**（座標 u ∈ [0, 1]。対数の係数は log の範囲で線形に写す）

| 係数 | 意味 | 範囲 | 座標 |
|---|---|---|---|
| τ_v | 膜電位の時定数 | [0.01, 10] s | log |
| τ_m | ゲートの時定数 | [0.05, 10] s | log |
| s | ゲートの立ち上がりの幅 | [0.05·A_T, 2·A_T] | log |
| m_rest | 静止時のゲートの開き | [10⁻³, 0.5] | log |
| κ_q = k_q E | 流入が膜電位を押し上げる強さ | [10⁻³, 10] | log |
| τ_z | 潜在 Ca の時定数 | [0.1, 30] s | log |
| γ_z = g_z E τ_z | Ca が膜電位を引き下げる強さ | [0, 10] | 線形 |
| χ_zm = c_zm E τ_z | Ca がゲートを閉じる強さ | [0, 100] | 線形 |
| b_C | 観測 Ca の倍率 | [10⁻³, 10³] | log |
| w (r) | 主成分の読み出し | [−10·A_T, 10·A_T] | 線形 |

- 係数の数：9 + r。
- E は範囲から外して固定する。κ_q・γ_z・χ_zm を k_q・g_z・c_zm に戻すときは、固定した E を使う。
- χ_zm の上限は、第 0 段で 10 に 4/4 の開始点が張り付いたため、引数 `chi_zm_high` にして 100 にした（利用者の判断。100 でも 4/4 が張り付き、境界解として記録する）。
- κ_q・γ_z・χ_zm の箱は旧版（`coupled_model.py`）と同じ絶対値で、A_T に比例させていない（spec 10 節の 7 は未決のまま）。

**係数の物理の値での固定**（`physical`、`free_indices(..., fixed)`）

- `fixed = {係数名: 物理の値}` を受け取り、`unit_to_x` のあとで上書きする。その係数は自由な座標から外す。
- κ_q は対数の座標なので、座標では 0 にできない。そのため物理の値で上書きする。

### 5.2 一方向（H1 の相手）

- 主のモデルに `fixed = {kappa_q: 0, gamma_z: 0}`。k_q = g_z = 0 で、Ca → V の経路を切る。
- χ_zm（Ca がゲートを閉じる）は第 2 段で学習する。
- 係数の数：7 + r。

### 5.3 k_q = 0（H2 の相手）

- 主のモデルに `fixed = {kappa_q: 0}`。γ_z・χ_zm は第 2 段で学習する。
- 係数の数：8 + r。
- smoke では、r = 20 で一方向と同じ解になった（γ_z が下限 0 に行った）。

### 5.4 G5（H5 の相手、`awa_vca/coupled_voltage_brake.py`、spec A.6 ④ (a)）

主のモデルとの違いは、ブレーキを駆動するのが z ではなく電位の遅い成分 v̄ であることだけ。

```
h    = 1 / (1 + c_n · max(v̄_{k−1}, 0))
m_k  = a_m m_{k−1} + (1 − a_m) · σ((v_{k−1} − θ)/s) · h
q_k  = (E − v_{k−1}) · (m_k − m_rest)
v_k  = a_v v_{k−1} + (1 − a_v) · (I_k + k_q q_k − g_n v̄_{k−1})
z_k  = a_z z_{k−1} + (1 − a_z) · τ_z q_k              （観測のためだけ。z のブレーキはない）
z̃_k  = a_K z̃_{k−1} + (1 − a_K) z_k、  Ĉa = b_C z̃
v̄_k  = a_n v̄_{k−1} + (1 − a_n) v_k                   （初期値 v̄ = 0）
```

| 係数 | 範囲 | 座標 |
|---|---|---|
| τ_v・τ_m・s・m_rest・κ_q・τ_z・b_C | 主と同じ | 主と同じ |
| τ_n（v̄ の時定数） | [0.1, 30] s | log |
| γ_n = g_n | [0, 10] | 線形 |
| χ_n = c_n E | [0, 100] | 線形 |
| w (r) | [−10·A_T, 10·A_T] | 線形 |

- 係数の数：10 + r。τ_n を別に足したので、主より 1 個多い（利用者の判断。主に対して保守的な比較になる）。
- 当てはめの第 1 段は γ_n = χ_n = 0。τ_n は第 1 段では出力に効かず、Sobol の開始値のまま第 2 段へ進む。
- 損失は主と同じ。numba 版と numpy の照合用の版がある。
- 1 回の当てはめは主の約 7 倍の時間がかかる（r = 20 で約 100 s。主は約 14 s）。

### 5.5 直接の経路（`awa_vca/coupled_direct.py`）

- 主のモデルの z の式だけが違う：z_k = a_z z_{k−1} + (1 − a_z) τ_z q_k + (1 − a_z) w_zᵀξ_k。
  - この順に足すので、w_z = 0 なら主と同じ演算になり、値が完全に一致する（テストは `array_equal`）。
- w_z (r) は [−10·A_T, 10·A_T] の線形の座標で、初期値は 0（座標 0.5）。両方の段で自由。
- 罰則は β‖w‖² + β‖w_z‖²。
- 係数の数：9 + 2r。
- smoke（r = 20、1 点）では、学習側の損失が 0.150（主は 0.249）だった。

### 5.6 二段のリザバー（H6 の相手）と線形フィルタ

- 特徴（4.3 か 4.4）から V と Ca へ、**別々の**リッジで読み出す（`ridge_prediction`）。
- 重みは 4 濃度の 1/d²（`ro.ridge_weights`：濃度ごとに √ω_c を掛けた窓 W の行を縦に積む）。
- β は外側学習の内側 3 fold で選ぶ（`beta_scale_check.inner_curve`）。
  - 内側の fold k ごとに、残り 2 fold で分母と重みを作って解き、fold k の濃度平均で J を計算する。3 fold で平均する。
  - J が最小の β を選び、同値（rtol 10⁻⁹）なら大きい β を取る。
  - 候補は `configs/record_cv_outer.json` の `beta_main`（10⁻¹²〜10⁵、半桁刻みの 35 点）。
- 選んだ β で外側学習の全体（4 濃度）から解き直し、5 濃度の予測を作る。
- 線形フィルタは決定的。ただし仕事は (fold, seed) ごとに作るので、seed の間で同じ値が並ぶ。

---

## 6. 損失（結合モデル 5 つに共通、`coupled_update.residual_vector`）

- 残差 f = [f_V ⊕ f_Ca ⊕ √β w (⊕ √β w_z)]。
- ‖f‖² = J_V + J_Ca + β‖w‖²（直接の経路は + β‖w_z‖²）。λ = 1。
- J_X = (1/4) Σ_c mean_W (ŷ_c − ȳ_c)² / d_c²（`cps.residual_vector` と同じ形）。ȳ_c は学習側の 4 濃度の平均、d_c は 3 節。
- β = 10⁻⁴（利用者の判断。事前の規則の候補 3.16×10⁻⁸ からの逸脱として計画書に記録）。

---

## 7. 当てはめの手順（結合モデル 5 つに共通、`fit_model`）

1. **範囲**を作る（`make_region`）。A_T は fold ごと。
2. **開始点**
   - 動的な係数（第 1 段で自由なもの。主は 7 個）は、scrambled Sobol の 4 点（`cps.sobol_unit(dim, seed, 4)`、先頭の点も使う）。
   - w は Sobol で振らない。ξ（4 濃度）から学習側の V の濃度平均へのリッジ解（β = 10⁻⁴、重みは 1/d²）を、全開始点で同じ初期値にする。範囲の外なら止める。
     - 探索の全格子 960 セルで、初期座標は 0.47〜0.51 で、範囲の外は 0（implementer の確認）。
   - w_z（直接の経路）の初期値は 0。
3. **当てはめの第 1 段**：ブレーキ（主は γ_z・χ_zm、G5 は γ_n・χ_n）を 0 に固定して、各開始点から当てはめる。
4. **当てはめの第 2 段**：第 1 段の各開始点の最後の終点（継続があれば継続の終点）から、全係数を当てはめる。
   - 第 1 段で固定したブレーキの座標は 0 から始まる。
   - 無効な終点からは始めず、status −2 の記録として残す。
5. **1 つの開始点の当てはめ**（`cps.fit_series`）
   - `scipy.optimize.least_squares`。method = trf、bounds = [0, 1]、jac = 3-point（数値の中心差分）、x_scale = jac、ftol = xtol = 10⁻⁸、gtol = 10⁻⁶、max_nfev = 400。
   - 終点が有効で、一次最適性の基準に届かなければ、その終点から 1 回だけ継続する（ftol = xtol = None、gtol = 10⁻⁶、max_nfev = 400）。
   - q_opt = optimality / max(1, cost)。met = 有限 かつ q_opt ≤ 10⁻⁶。valid = cost・optimality・x がすべて有限。
6. **代表解**（`cps.representative`）：第 2 段の開始点ごとの最後の終点のうち、met を満たすものの中で損失が最小のもの。met が 1 つもなければ、有効なものの中で損失が最小のもの。有効な終点がなければ止める。
7. **境界の判定**：代表解の自由な係数のうち、座標が範囲の幅の相対 1 % 以内にあるもの（`係数:low` / `係数:high`）。
8. **予測**：代表解の係数で、5 濃度の ξ から V̂・Ĉa (5, 600) を作る。

- 開始点の数 4 と max_nfev 400 は、第 0 段の時間の測定のあと、利用者の判断で決めた。
- 非収束（met = False）と境界解は例外にせず、結果として保存する。
- 非有限の予測、有効な終点がない、形が合わない、のどれかが起きれば、例外で全体を止める。

---

## 8. 探索（第 1 段、`coupled_search.py`、`configs/coupled_search.json`）

- **目的**：モデルごとに、本評価に使う点を選ぶ。
- **データ**：split_set 1 の外側 4 fold × 探索用の seed 3 個（20261211、20261212、20261213）= 12 セル。seed は、リザバーの行列と Sobol の開始点の両方に使う。
- **格子**

| 対象 | 格子 | 点の数 |
|---|---|---|
| 主・一方向・k_q = 0・G5・直接の経路 | r ∈ {3, 5, 10, 20} × α ∈ {0.01, 0.03, 0.1, 0.3, 1.0} × input_scale ∈ {0.03, 0.1, 0.3, 1.0} | 各 80 |
| 二段のリザバー | α_S・α_V ∈ {0.03, 0.1, 0.3} × input_scale ∈ {0.03, 0.1, 0.3} × inter_scale ∈ {0.1, 0.3, 1.0} | 81 |
| 線形フィルタ | 設定なし | 1 |

- **仕事**：1 仕事 = (モデル, 格子の点, fold, seed)。合計 5 × 80 × 12 + 81 × 12 + 1 × 12 = 5784。
  - `multiprocessing.Pool` で並べる（`--processes`。本番は 9）。BLAS は 1 スレッド。
  - 結合モデルは r の大きいものから流す（重い仕事を先にする）。
- **採点**：外側評価の 4 濃度の濃度平均に対する J_V・J_Ca（d は学習側）。学習側の濃度平均に対する J（train_j_v・train_j_ca）も記録する。
- **選択の規則**（`select_points`）：group（主・一方向・k_q = 0・G5・直接の経路は「モデル × r」、二段のリザバーと線形フィルタは各 1 group）ごとに、12 セルの (J_V + J_Ca) の平均が最小の点を選ぶ。同値なら先の点。
  - group の数：5 × 4 + 1 + 1 = 22。
  - 点ごとの仕事の数が 12 でなければ止める。
- **保存**（`results/2026-12-03/coupled_search/<時刻>/`）

| ファイル | 中身 |
|---|---|
| `jobs.csv` | 仕事ごとの行（後述） |
| `predictions.npz` | v_hat・ca_hat (仕事, 5, 600)。jobs.csv と同じ順。Ĉa は褪色を除いた形 |
| `folds.csv`・`folds.npz` | csv：fold ごとの rho・peak（E = 倍率 × peak）・a_t。npz：評価側の濃度平均 eval_mean_v・eval_mean_ca (fold, 5, 600)、4 濃度の d_v・d_ca |
| `point_means.csv` | 全点の 12 セルの平均 |
| `selection.csv` | group ごとに選ばれた点 |
| `config.json` | 使った設定と、コードの sha256 |
| `REPORT.md` | 条件と数値だけ |

- **jobs.csv の列**
  - 共通：job、model、group、point（JSON）、split_set、outer_fold、seed、j_v、j_ca、train_j_v、train_j_ca、seconds
  - 結合モデル：fit_loss、met、q_opt、status、n_met・n_valid・n_starts、nfev_total、solver_warnings、evaluations、nonfinite_evaluations、n_at_bound、at_bound、start_losses（開始点ごとの損失、JSON）、coefficients（物理の値、JSON）、e
  - リッジの腕：beta_v、beta_ca
- **時間の見積もり**（implementer の測定。fold 1-1、α = 0.1、input_scale = 0.1、開始点 4、1 コア、1 点だけ）

| モデル | r = 3 | r = 20 |
|---|---|---|
| 主 | 5.1 s | 14.1 s |
| 一方向 | 4.3 s | 8.6 s |
| k_q = 0 | 4.2 s | 7.9 s |
| G5 | 29.8 s | 102.5 s |
| 直接の経路 | 15.4 s | 44.0 s |
| 二段のリザバー | 0.5 s | — |
| 線形フィルタ | 0.03 s | — |

  - 合計は 1 コアで約 28 時間。内訳は G5 が約 55 %、直接の経路が約 25 %。9 プロセスで 3〜4 時間の見込み。

---

## 9. 本評価（第 2 段、`coupled_evaluation.py`、`configs/coupled_evaluation.json`）

- **入力**：第 1 段の結果フォルダ（引数）の `selection.csv` と `config.json`。
- **照合**（実行の前に止める条件）
  - 共通の設定（splits、reservoir、濃度、tau_k、e_factor、beta、denominators、starts、fit、bounds、tolerances、filter）が第 1 段と違えば止める。
  - 評価用の seed が探索用の seed と重なれば止める。
- **データ**：全 20 fold（split_set 1〜5 × 外側 1〜4）× 評価用の seed 5 個（20261221〜20261225）。
- **仕事**：選ばれた 22 点 × 20 fold × 5 seed = 2200。
- **引数**
  - `--beta`：w の罰則。既定は 10⁻⁴、感度は 3.16×10⁻⁸ と 10⁻³。
  - `--e-factor`：E の倍率。既定は 2.0、感度は 1.5 と 4。
  - `--h1-only`：主の r = 3 と一方向の r = 3 の 2 group だけを走らせる（200 仕事）。感度はこれと組み合わせる。
  - `--processes`、`--smoke`。
- **保存**：第 1 段と同じ形（jobs.csv、predictions.npz、folds.csv・folds.npz、config.json、REPORT.md）。
- **含めないもの**：判定（ΔJ、δ_P、勝ち数、組ごとの向き、10⁻⁹ の関門、5 濃度の J、H2 の山の誤差、1 本抜き）。保存した予測から、別のスクリプトで後で作る（未作成）。
- **時間の見積もり**：選ばれる r によって、9〜18 プロセスで約 0.7〜1.5 時間。

---

## 10. テスト（すべて通過、主が再実行して確認）

| ファイル | テスト | 確かめること |
|---|---|---|
| `test_coupled_update.py` | `test_rest_state_is_fixed_point` | 静止状態（ξ = 0）が固定点（γ_z・χ_zm ≠ 0 でも） |
| | `test_no_feedback_z_does_not_reach_v_and_m` | c_zm = g_z = 0 なら、τ_z を変えても v・m・q が一致する |
| | `test_update_matches_hand_calculation` | 手で書いたスカラーの更新と、フレーム 1・2・3・300・599 で一致する |
| | `test_residual_norm_is_loss_plus_penalty` | ‖f‖² = J_V + J_Ca + β‖w‖²（`cps.window_loss` で独立に計算） |
| | `test_numba_matches_numpy_reference` | numba 版と numpy 版が全フレームで 10⁻¹² 以内 |
| `test_coupled_controls.py` | `test_rest_state_is_fixed_point` | G5・直接の経路で静止状態が固定点 |
| | `test_numba_matches_numpy_reference` | G5・直接の経路の numba 版と numpy 版が 10⁻¹² 以内 |
| | `test_direct_with_zero_wz_equals_main` | w_z = 0 で主のモデルと完全に一致する |
| | `test_g5_brake_acts_on_v_and_z_does_not` | G5 でブレーキが v̄ から効き、z からは効かない |
| | `test_one_way_fixed_keeps_ca_out_of_v` | 一方向の固定で、χ_zm を動かしても v の式に Ca が戻らない |
| | `test_tandem_first_stage_is_shared_and_second_follows_equation` | 二段のリザバーの 1 段目が `single_reservoir.run` と一致し、2 段目が式どおり |
| | `test_filter_bank_matches_hand_first_order_filter` | フィルタの出力が手で計算した 1 次のフィルタと一致する |

---

## 11. これまでの実行（結果フォルダ）

| フォルダ | 内容 | 主な数値 |
|---|---|---|
| `results/2026-12-02/beta_scale_check/202813/` | 主成分の RMS 化と β の目安（split_set 1 の外側学習の内側 3 fold、リッジ） | 内側の J は β = 10⁻¹⁰〜10⁻³ でほぼ平ら（最小から 1 % 以内のセルが 99 %）。β ≥ 3.2×10⁻³ で Ca が悪くなる |
| `results/2026-12-02/coupled_stage0_timing/224029/` | smoke（numpy） | 1 評価 0.022 s |
| `.../230627/` | 第 0 段（numpy、χ_zm ≤ 10） | 1027 s。3/4 の開始点が損失 0.260。境界：τ_m 下限、χ_zm 上限（4/4）、s 下限、κ_q 端 |
| `.../233442/` | 第 0 段（numpy、χ_zm ≤ 100） | 694 s。損失 0.238（3/4）。χ_zm 上限（4/4）、m_rest 下限（4/4）、τ_m 下限（3/4） |
| `.../235819/` | smoke（numba） | 1 評価 0.34 ms |
| `.../235830/` | 第 0 段（numba、χ_zm ≤ 100） | 12.4 s。233442 との損失の差は最大 1.8×10⁻⁸、境界は全終点で一致 |
| `results/2026-12-03/coupled_search/003953/`、`coupled_evaluation/003955/`・`003959/` | 探索・本評価の smoke | 完了（003937 は出力のパイプによる失敗、002900・002940 は設定を直す前） |
| `results/2026-12-03/coupled_search/103010/` | 第 1 段の本番 | 実行中 |

---

## 12. 解釈で決めた点（計画書・spec に明記がなかったもの）

1. 計画書の「第 1 段は c_zm = g_z = 0、第 2 段で両方を学習」を、当てはめの手順（ブレーキなし → 全係数の 2 段）として読んだ。
2. w は Sobol で振らず、V へのリッジ解を全開始点で同じ初期値にした。範囲は ±10·A_T。
3. フレーム 0 を初期値として、1〜599 を更新する（旧版は −1 から始めて 0 を更新していた。I はフレーム 200 まで 0 なので数値は変わらない）。
4. κ_q・γ_z・χ_zm の箱は旧版と同じ絶対値（A_T に比例させない）。
5. G5 の範囲：τ_n ∈ [0.1, 30]（τ_z と同じ）、γ_n = g_n ∈ [0, 10]、χ_n = c_n E ∈ [0, 100]（χ_zm と同じ上限）。
6. 直接の経路の w_z は z の式の中（(1 − a_z) をかけた入力）に入れた。範囲・罰則は w と同じ。
7. 二段のリザバーと線形フィルタの特徴は RMS 化せず、切片も置かない。
8. 二段のリザバーの 2 段目の行列は、`SeedSequence(seed).spawn(4)` の 2・3 番目の子から作る。
9. 第 0 段のスクリプトは、外側評価の列を読む前に止まる読み方（`rd.read_outer_train`・`cd.read_outer_train_calcium`）を使う。探索・本評価は `covariation.load()` で全記録を読み、fold ごとに分ける。fold 1-1 で両者は差 0 で一致した。
10. 10⁻⁹ を含む 5 濃度の J は、探索・本評価の中では計算しない。5 濃度では d の決まり方（a_floor）が変わるため。予測と評価平均は保存してある。

---

## 13. 未実装・未決

1. **判定の集計のスクリプト**（未作成）：ΔJ[f, s]、ΔJ̄[f]、ΔJ_med と δ_P（判定の 16 fold、split_set 2〜5）、勝ち数（12/16、感度 11/16・14/16）、組ごとの向き（4 組のうち 3 組）、20 fold の併記、V と Ca の内訳、10⁻⁹ の関門（20 fold で 18 以上）、5 濃度の J（報告だけ）、H2 の山の誤差 P[f, s]（10⁻⁶、フレーム 200〜239）、H5 の刺激後の区間（400〜599）の誤差、H6 の非劣性、H1 の 1 本抜きの頑健さ、δ の妥当性の確認（δ_Q、学習平均との差）。
2. **λ = 0 の診断**（V だけの損失）：計画書にはあるが、実行のスクリプトには引数がない。
3. **κ_q の上限**：第 0 段では 4 開始点のうち 1 つが上限に張り付いた。探索の結果で、張り付きが多ければ広げる（利用者の判断の規則）。
4. **範囲と係数の尺度**：κ_q・γ_z・χ_zm の箱を A_T に比例させるか（spec 10 節の 7）。
5. **一方向の感度**（c_zm も 0 にしたもの）：計画書の 1 節にあるが、実行のスクリプトにはまだ group がない。
6. **前の一方向のモデル**（H1 の副次の相手）：未実装。
7. **H3・H4**（時定数の固定・線形のゲート）：定性の比較で、モデルは未実装。
8. README と `docs/code_map` への登録は、まだしていない。

---

## 14. 精査で見つかった不足（2026-12-03、計画書第 3 版・spec A とコードの突き合わせ）

### 14.1 判定の前に、計画書で決めておく必要があるもの（未定義）

1. **H2・H5・H6・直接の経路で、主のモデルのどの r と比べるか**：H1 だけ「主は r = 3、r = 5・10・20 は感度」と決まっている。ほかの仮説は r が書かれていない。
2. **H1 の組の点をそろえるか**：主の r = 3 と一方向の r = 3 は、それぞれ別に α・input_scale を選ぶ。選ばれた点が違うと、同じ seed でもリザバーの状態（α）と W_in の大きさ（input_scale）が違い、「リザバーを共有して差をとる」前提（3 節）が弱くなる。
3. **H1 の「ΔJ_V・ΔJ_Ca のどちらも悪くない」に使う δ**：V と Ca で別々に δ_P を作るのか、合成の δ_P を使うのか。
4. **H5 の刺激後の区間（400〜599）の誤差の正規化と δ**：d を窓 200〜599 のものにするか、区間の RMS にするか。δ を同じ区間の差から作るか。
5. **直接の経路の「直接の項の大きさ」**：何で測るか（例：(1 − a_z)·w_zᵀξ と (1 − a_z)·τ_z q の窓の RMS の比）。
6. **κ_q の上限を広げる基準**：「上限側に張り付くことが多ければ」の閾値が数で決まっていない。広げるなら、探索をやり直すことになる。

### 14.2 計画書にあるが、実装されていないもの

1. 判定の集計のスクリプト（13 節の 1）。
2. λ = 0 の診断（V だけの損失）：実行のスクリプトに引数がない。
3. 一方向の感度（c_zm も 0）：group がない。`fixed = {kappa_q: 0, gamma_z: 0, chi_zm: 0}` で作れる。
4. 前の一方向のモデル（H1 の副次の相手）：未実装。
5. H3（時定数の固定）・H4（線形のゲート）のモデル：未実装。
6. 学習平均の対照の J（δ の妥当性の確認 ② と、spec A.7 の「比べる相手」に要る）：探索・本評価では計算していない。保存した評価平均と、データから計算し直せる。
7. 10⁻⁹ の関門の σ_9²（学習側の 10⁻⁹ の記録の窓の分散）と m_9：保存していない。判定のスクリプトで、データと分割表から計算し直す必要がある。
8. 1 本抜き：評価側の記録ごとの波形は保存していない（濃度平均だけ）。判定のスクリプトで、データと分割表から読み直す必要がある。

### 14.3 テストの不足

- 探索・本評価のスクリプトの部分（`fold_data`、`select_points`、`ridge_prediction`、E・ρ・A_T の計算）にはテストがない。
  - 特に、外側評価が分母・E・ρ・β の選択に入らないこと（漏れの検査）は、テストでは確かめていない（コードを読んで確かめただけ）。

### 14.4 文書の食い違い（直した）

- 計画書 1 節の G5 の行（「係数の数も同じ」）と、2 節の格子の表（線形フィルタ「β 20 通り」）が、6.1 節の決定と食い違っていた。2026-12-03 に、変更の経緯を添えて直した。
