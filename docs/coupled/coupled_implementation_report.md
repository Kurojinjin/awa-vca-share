# 結合モデルの検証の実装の報告（2026-12-05 時点）

- 読み手：利用者（実装の全体を見直すため、修論の方法の章の下書きの材料として）。
- 範囲：結合モデルの第 1 段の探索から、Fig5AB の当てはめ直し、帰無の比べ直し、境界の確認、再現波形までの実装。
- 結果の数値と解釈は docs/coupled/coupled_progress_report.md にある。この文書では、結果は確かめた事実として要点だけを書く。
- 式・関数名・ファイルは、2026-12-05 の作業ツリーのコードから写した。

## 要約

- 結合モデルとその比べる相手を、同じデータ・同じ損失・同じ当てはめで比べるパイプラインを実装し、実行した。
  - 構成は 3 段：探索（設定を選ぶ）→ 本評価（20 fold × seed 5）→ 判定の集計（事前に決めた基準）。
  - モデルは 7 種類で、それぞれ別のファイルの別の関数にした（主・一方向・κ_q = 0・G5・直接の経路・二段のリザバー・線形フィルタ）。
- 同じ部品のまま、データだけを Fig5AB の N2（117 記録）に替えて当てはめ直した。
  - Fig5AB 用のコードは、読み込み・分割表・設定の照合だけ。モデル・当てはめ・採点・判定は Fig1D の関数をそのまま呼ぶ。
- 本評価の保存値だけを読む追加の解析を 6 本足した。どれも新しい当てはめはしない（χ_zm の感度確認を除く）。
  - 帰無との比較、雑音を除いた帰無、V の山の記録ごとの確認、V の駆動の分解、境界の一覧、再現波形。
- エラーの扱いの変更は 1 つだけ：当てはめの途中で非有限になった開始点を、有効でない終点として記録する（2026-12-04 承認）。
- テスト：関連の 51 件がすべて通る（2026-12-05 に実行）。
- 限界：
  - 全ての当てはめで、少なくとも 1 つの係数が範囲の境界に張り付く。
  - 主の代表解が一次最適性の基準を満たす割合は 0.68 にとどまる。
  - 未コミットの変更がある（11 節）。

## 1. 全体の流れ

計算は 3 段に分かれ、段ごとに結果フォルダを作る。後の段は、前の段の保存値を読み、照合してから使う。

| 段 | スクリプト | 入力 | 出力（主なもの） |
|---|---|---|---|
| 第 1 段：探索 | coupled_search.py | 対応表、分割表（split_set 1）、設定 | jobs.csv、predictions.npz、point_means.csv、selection.csv |
| 第 2 段：本評価 | coupled_evaluation.py | 第 1 段の selection.csv、全 20 fold | jobs.csv、predictions.npz、folds.csv・folds.npz |
| 判定の集計 | coupled_judgment.py | 本評価の結果フォルダ | 判定の表（CSV）、REPORT.md |
| 追加の解析 | null_comparison.py ほか | 本評価の結果フォルダ | 各解析の CSV・図・REPORT.md |

- 仕事 1 つ = (モデル, 設定の点, fold, seed)。仕事は互いに独立で、multiprocessing.Pool で並べる（coupled_search.run_jobs）。
- BLAS は 1 スレッドに固定する（各スクリプトの先頭で OMP・OPENBLAS・MKL の環境変数を 1 にする）。
- 1 つでも仕事が例外を出すと、全体が止まる。結果フォルダの README の状態は「失敗」になる。
- 結果フォルダは awa_vca/check_folder.run_folder で作る（results/<日付>/<検証の名前>/<時刻>/）。

## 2. 主の結合モデル（awa_vca/coupled_update.py）

### 2.1 1 フレームの更新

Δt = 0.05 s、a_τ = exp(−Δt/τ)、σ はロジスティック関数。初期値は v = 0、m = m_rest、q = 0、z = 0、z̃ = 0。

```
I_k = ξ_k·w                                                  上流の入力（リザバーの主成分の線形和）
h(z) = 1/(1 + c_zm max(z, 0))                                Ca 依存の不活性化
m_k = a_m m_{k−1} + (1−a_m) σ((v_{k−1} − θ)/s) h(z_{k−1})     ゲート。θ = s ln((1−m_rest)/m_rest)
q_k = (E − v_{k−1})(m_k − m_rest)                            流入
v_k = a_v v_{k−1} + (1−a_v)(I_k + k_q q_k − g_z z_{k−1})     V：流入の正帰還と z のブレーキ
z_k = a_z z_{k−1} + (1−a_z) τ_z q_k                          蓄積
z̃_k = a_K z̃_{k−1} + (1−a_K) z_k，  V̂ = v，  Ĉa = b_C z̃        Ca の観測（τ_K = 0.4 s で固定）
```

- θ は「v = 0 で m が m_rest になる」ように決まる。そのため静止状態が固定点になる（テストで確認）。
- ブレーキ（−g_z z）と不活性化（h(z)）は、どちらも 1 つ前の z_{k−1} を使う。

### 2.2 係数と範囲

学習する係数は 9 + r 個。積の係数は、無次元の積の座標で置く。

| 係数 | 範囲 | 座標 |
|---|---|---|
| τ_v | 0.01〜10 s | 対数 |
| τ_m | 0.05〜10 s | 対数 |
| s | 0.05 A_T〜2 A_T | 対数 |
| m_rest | 1e-3〜0.5 | 対数 |
| κ_q = k_q E | 1e-3〜10 | 対数 |
| τ_z | 0.1〜30 s | 対数 |
| γ_z = g_z E τ_z | 0〜10 | 線形 |
| χ_zm = c_zm E τ_z | 0〜chi_zm_high（本番は 100） | 線形 |
| b_C | 1e-3〜1e3 | 対数 |
| w (r 本) | ±10 A_T | 線形 |

- A_T = 学習側の V の濃度平均の、窓 W（フレーム 200〜599）での最大振幅。
- E は当てはめない。fold ごとに E = 2 × 学習側の V′ の濃度平均の窓の最大とする（e_factor = 2.0）。
- 座標は全係数を [0, 1] の箱に写す（cps.Region・cps.unit_to_x）。
- 係数の固定（fixed）：座標から物理の値に戻したあとで値を上書きし、その係数を自由な座標から外す。κ_q は対数の座標なので、座標では 0 にできないため。

### 2.3 損失

```
f = [f_V ⊕ f_Ca ⊕ √β w]，  ‖f‖² = J_V + J_Ca + β‖w‖²
J = (1/4) Σ_c mean_{k∈W} (ŷ_c − ȳ_c)² / d_c²        学習の 4 濃度（10⁻⁸〜10⁻⁵）
```

- 目標 ȳ_c は外側学習の記録の濃度平均。Ca は褪色を除いた形（ρ(t − t̄_pre) を引く。ρ は外側学習の刺激前の傾きの中央値）。
- 分母 d_c は外側学習から作る（ro.denominators、w2_coefficient = 0.5、w3_ratio = 100）。
- β = 1e-4、V と Ca の重みは 1 対 1（λ = 1）。

### 2.4 当てはめ

- 2 段で当てはめる（fit_two_stage）。
  - 第 1 段：γ_z = χ_zm = 0 に固定（帰還のブレーキなし）。
  - 第 2 段：第 1 段の各開始点の最後の終点から、全係数を当てはめる。新しく自由になる座標は 0 から始める。
- 開始点：動的な係数を Sobol で 4 点（seed で決まる）。
  - w は振らない。全開始点で同じ、ξ から学習側の V の濃度平均へのリッジ解（ridge_start）。
  - 理由：w は V の読み出しとしてほぼ一意に決まり、振ると開始点の違いが w の違いに埋もれる。これは計画書に無い実装上の解釈として、docstring に記録している。
- 最適化：scipy の least_squares（trf、3 点差分のヤコビアン、x_scale = jac、max_nfev 400、継続 1 回）。cps.fit_series を使う。
- 代表解（representative_endpoint）：一次最適性を満たした終点のうち損失最小。無ければ、有効な終点のうち損失最小。
- 境界の判定（at_bound）：代表解の座標が、範囲の幅の 1 % 以内にある自由な係数を「名前:low/high」で記録する。

### 2.5 計算の速さと検算

- 順伝播は numba でコンパイルしたループ（run_frames）で回す。
- 照合用に、1 フレームずつ step を呼ぶ numpy 版（simulate_reference）を残し、両者が 1e-12 以内で一致することをテストで確かめる。
- 1 仕事（1 fold・1 seed の 2 段の当てはめ）は中央値で約 6 秒（Fig1D の本評価 6.1 s、Fig5AB 4.4〜5.0 s）。

## 3. 比べる相手（別のファイルの別の関数）

主との違いを 1 か所に絞った相手を作った。gated_ca や主のモデルに分岐は足していない。

| 名前（group） | 実装 | 主との違い | 対応する仮説 |
|---|---|---|---|
| 一方向（oneway） | coupled_update.fit_model に fixed = {κ_q: 0, γ_z: 0} | Ca から V への帰還を切る（χ_zm は学習） | H1 |
| κ_q = 0（kq_zero） | 同じく fixed = {κ_q: 0} | 流入の正帰還だけを外す | H2 |
| G5（g5） | awa_vca/coupled_voltage_brake.py | ブレーキと不活性化を z でなく V の遅い平均 v̄（τ_n）で駆動する | H5 |
| 直接の経路（direct） | awa_vca/coupled_direct.py | z の式に主成分からの直接項 w_zᵀξ を足す | 上流だけで Ca を作れるか |
| 二段のリザバー（tandem） | awa_vca/tandem_readout.py | 機構なし。2 段目のリザバーの状態から V・Ca へ別々のリッジ | H6 |
| 線形フィルタ（filter） | awa_vca/filter_readout.py | 機構なし。刺激を 16 本の 1 次フィルタ（0.05〜50 s）に通してリッジ | 参照 |

- G5：係数は 10 + r 個（τ_n・γ_n・χ_n を足し、γ_z・χ_zm は無い）。第 1 段は γ_n = χ_n = 0。
- 直接の経路：係数は 9 + 2r 個。w_z は ±10 A_T、初期値 0。罰則は β(‖w‖² + ‖w_z‖²)。w_z = 0 なら主と値が完全に一致する（テストで確認）。
- 二段のリザバー・線形フィルタ：β は外側学習の内側 3 fold で選ぶ（beta_scale_check.inner_curve。同値は大きい β）。
- 二段のリザバーの 1 段目の行列は、主成分の特徴と共有する。2 段目の行列は、乱数の子を重ならないように分けて作る。

## 4. データ・特徴・採点（coupled_search.py）

### 4.1 データと分割

- 読むのは対応表 data/recordings.csv の Fig1D・N2 の 64 記録だけ（v_ca_record_covariation.load）。
- 分割表 data/record_cv/splits.csv：記録単位の CV で、5 セット × 外側 4 fold = 20 fold。濃度ごとに層化している。
  - split_set 1：探索に使う。
  - split_set 2〜5 の 16 fold：判定に使う。
- fold のデータ（fold_data）：
  - 外側学習：当てはめ、分母、ρ、β の選択に使う。
  - 外側評価：濃度平均（5 濃度 × 600）だけを持ち、採点にだけ使う。
- V′・Ca′ は、記録ごとに刺激前（フレーム 0〜199）の平均を引いたもの（%ΔF/F0）。

### 4.2 特徴

- N = 128 のリザバー（single_reservoir、density 0.2、spectral radius 0.9）に 5 濃度の刺激を入れる。行列は seed で決まる。
- 状態 (5, 600, 128) を中心化せずに特異値分解し、上位 r 本を取る。刺激だけの RMS で割って ξ (5, 600, r) にする（rms_components）。
- 予測は 10⁻⁹ を含む 5 濃度で出す。学習と採点は 4 濃度（10⁻⁸〜10⁻⁵）。

### 4.3 採点

- J_V・J_Ca：外側評価の濃度平均への、2.3 節と同じ形の J（分母は外側学習の d_c）。
- 学習側への J（train_j_v・train_j_ca）も同時に保存する。
- 予測が (5, 600) でないか、非有限値があれば止める（score_row）。

### 4.4 探索（第 1 段）と本評価（第 2 段）

| | 第 1 段（Fig1D） | 第 2 段（Fig1D） |
|---|---|---|
| fold | split_set 1 の 4 fold | 全 20 fold |
| seed | 探索用 3 個 | 評価用 5 個（探索用と重ならない） |
| 点 | 結合 5 モデル × r {3, 5, 10, 20} × α 5 × input_scale 4 = 400 点、tandem 81 点、filter 1 点 | 第 1 段で選んだ 22 点 |
| 仕事の数 | 5,784 | 2,200 |
| 結果 | results/2026-12-03/coupled_search/121543 | results/2026-12-03/coupled_evaluation/231132 |

- 点の選び方（select_points）：group ごとに、12 回（fold × seed）の J_V + J_Ca の平均が最小の点。同値は先の点。
- 本評価は、設定ファイルの共有の項目（分割表、リザバー、濃度、τ_K、E の倍率、β、分母、開始点、当てはめ、範囲、境界の幅）が第 1 段と違えば止める。
- 本評価には感度の引数（--beta、--e-factor、--h1-only）がある。使うと別の結果フォルダになる。

## 5. 判定の集計（coupled_judgment.py）

新しい当てはめはしない。本評価の保存値と、データ・分割表から計算し直した量（学習平均の J、10⁻⁹ の関門の量、分母）を使う。

### 5.1 量

ΔX[f, s] = X_主[f, s] − X_相手[f, s]（すべて小さいほど良い）。

| 量 | 定義 | 使う仮説 |
|---|---|---|
| J | J_V + J_Ca（4 濃度） | H1、H6、上流 |
| 10⁻⁶ の山の誤差 P | max_{200..239} V̂ と max_{200..239} V̄_eval の差の絶対値 / d | H2 |
| 刺激後の誤差 E_post | フレーム 400〜599 の誤差を J と同じ分母・同じ 4 濃度の重みで（案 B） | H5 |

### 5.2 共通の基準とラベル

- ΔX̄[f] = seed の平均、ΔX_med = 判定の 16 fold の中央値。
- δ_P = seed の組 (s, s′) について、|median_f (ΔX[f, s] − ΔX[f, s′])| の最大。
- 基準：① ΔX_med < −δ_P、② 勝ち（ΔX̄[f] < 0）が 12/16 以上、③ split_set ごとの中央値が負のセットが 3/4 以上。
- ラベル：すべて満たせば「支持」、逆向きにすべて満たせば「悪い」、どれかを満たせば「保留」、どれも満たさなければ「区別できない」。
- 10⁻⁹ の関門：予測の 10⁻⁹ の窓の RMS（seed 平均）が √(σ_9²/m_9) 以下の fold が 18/20 以上。
  - 支持される側のモデルにかける（2026-12-04、対称にした）。満たさなければ「支持」を「保留（10⁻⁹ の関門）」にする。
- 案 A〜C（2026-12-04 承認。それぞれ独立の関数）：
  - 案 A（h1_component_bad）：H1 の V・Ca 別の「悪い」の δ を、それぞれの差から作る。
  - 案 B（post_stimulus_error）：H5 の量（5.1 節）。
  - 案 C（direct_term_rms）：直接の項の大きさを、(1 − a_z) w_zᵀξ と (1 − a_z) τ_z q の RMS の比で測る。
- そのほか：H1 の評価側の記録の 1 本抜き（leave_one_out）、r = 5・10・20 の感度の表。p 値・検定・信頼区間は使わない。

## 6. Fig5AB の N2 での当てはめ直し

Fig1D の部品をそのまま使い、違うのはデータ・分割表・対象のモデルだけにした（docs/coupled/fig5_coupled_plan.md、承認済み）。

### 6.1 Fig5AB 用に足したもの

| ファイル | 役割 |
|---|---|
| data/fig5_refit_recordings.csv | Fig5AB の N2、5 濃度（10⁻⁹〜10⁻⁵）の 117 記録の対応表 |
| fig5_record_cv_splits.py | 分割表 data/fig5_record_cv/splits.csv と manifest.json を作る。既にあれば止まる |
| fig5_data.py | 読み込み、分割の選び方、fold のデータ、判定の入力 |
| fig5_coupled_search.py | 第 1 段（案 B）。r = 3 の 5 モデル × 20 点 × 4 fold × seed 3 = 1,200 仕事 |
| fig5_coupled_evaluation.py | 第 2 段（案 A・B）。5 モデル × 20 fold × seed 5 = 500 仕事ずつ |
| fig5_coupled_judgment.py | 判定、帰無との比較、帰無の 10⁻⁹ の関門、山の比、Fig1D と並べた表、波形 |

- 分割表の作り方は Fig1D と同じ（濃度ごとに層化、分割 seed = 2026120410 + s）。違うのは 1 点で、記録の数が 4 で割り切れないので、余りを先頭の fold から 1 本ずつ配る。
  - fold ごとに外側学習 85〜90、外側評価 27〜32 本になる。
- 読み込みの前に、元ファイルの sha256 を data/source_manifest.csv と照合する（fig5_data.load）。
- Fig1D の select_split は 48・16 本を決め打ちで検査するので使えない。fig5_data.select_split で、合計 117・重複なし・内側 fold の割当を確かめる。
- read_inputs は、計算し直した評価平均・分母・ρ が保存値と合わなければ止める。

### 6.2 案 A と案 B

| | 案 A（併記） | 案 B（主） |
|---|---|---|
| 設定の点 | Fig1D の第 1 段（121543）で選んだ点をそのまま使う | Fig5AB の split_set 1 で探索して選ぶ（141606） |
| 本評価 | 152645 | 153303 |

- --case の引数で取り違えを検査する。案 A は第 1 段の分割表が本評価と違うこと、案 B は同じことを求める。
- 案 B と Fig1D の違い：探索の格子が r = 3 だけ（20 点）、モデルが結合の 5 つだけ（tandem・filter なし）、データと分割表。
- β = 1e-4 と E の倍率 2 は Fig1D の値の流用で、Fig5AB では選び直していない。
- 設定の違いが「決めた項目だけ」であることをテストで確かめる（test_fig5_coupled.py の 3 件）。

## 7. 追加の解析（本評価の保存値を読むもの）

| スクリプト | 目的 | 結果フォルダ | 計画 |
|---|---|---|---|
| null_comparison.py | 学習平均（帰無）との組比較と、収束の有無による再集計 | 2026-12-04/null_comparison/100038 | null_comparison_plan.md |
| v_peak_alignment.py | 10⁻⁶ の V の山を記録ごとに見る（山の時刻をそろえた平均） | 2026-12-04/v_peak_alignment/140550 | 承認した進め方の ② |
| v_drive_decomposition.py | V を駆動の 3 項（入力・流入・ブレーキ）に分ける | 2026-12-04/v_drive_decomposition/141129 | 承認した進め方の ④ |
| null_noise_comparison.py | 雑音を除いた帰無（差し引き・平滑化）で比べ直す | 2026-12-04/null_noise_comparison/195204 | null_noise_plan.md |
| bound_summary.py | 係数の境界への張り付きの一覧 | 2026-12-04/bound_summary/195753 | 利用者の依頼 |
| chi_zm_sensitivity.py | χ_zm の上限を 1000 に広げた感度確認（当てはめ直しあり） | 2026-12-04/chi_zm_sensitivity/200755 | chi_zm_sensitivity_plan.md |
| coupled_waveforms.py | 再現波形（Fig1D） | 2026-12-04/coupled_waveforms/101657 | — |
| fig5_coupled_waveforms.py | 再現波形（Fig5AB 案 A・B） | 2026-12-05/coupled_waveforms/045609 | fig5_coupled_plan.md 4 節 |

### 7.1 帰無との比較（null_comparison.py）

- ΔJ_null[f, s] = J_モデル[f, s] − J_学習平均[f]。判定は coupled_judgment.evaluate_pair を使う。
- 帰無は seed によらないので、δ_P はモデルの seed の揺れだけになる。関門はかけず、通った fold の数を並べる。
- 収束の層別：印 = met、または境界に張り付いた係数が無い。印あり・なしの分布、同じ fold の中の差、印ありの seed だけの集計を出す。読み方は計画書で固定した。

### 7.2 雑音を除いた帰無（null_noise_comparison.py）

学習平均は、それ自身の記録の雑音を予測に持ち込む。その分を除いた帰無を 2 つ作った。

```
雑音を差し引いた帰無：J_corr = J_元 − N_train
    N_train = (1/4) Σ_c mean_W( s²_c(t)/n_c ) / d_c²      s²_c：外側学習の記録のフレームごとの分散（ddof = 1）、n_c：記録数
平滑化した帰無：m_c にガウス平滑化（幅 σ）をかけて予測にする（目標は平滑化しない）
    σ ∈ {0.05, 0.1, 0.25, 0.5, 1.0} s を、外側学習の内側 3 fold で、fold ごと・V と Ca で別に選ぶ
```

- 判定は null_comparison.null_judgments をそのまま使う（学習側の J を差し替えて渡す）。
- 平滑化は予測の作り方で、原データの補正・除外ではない。4.5 Hz を含む速い成分をならすが、4.5 Hz を雑音と認定したわけではない。
- テスト 2 件：差し引いた帰無が、真の平均を知る予測の J と平均で一致すること。幅 0 の平滑化が元の帰無と一致すること。

### 7.3 V の駆動の分解（v_drive_decomposition.py）

- V の更新は駆動 D_k について線形なので、v = L[I] + L[k_q q] − L[B] と 3 項にちょうど分かれる（L は a_v の 1 次の平滑化）。
- 保存した係数で順方向に計算し直す。作り直した V̂・Ĉa が保存した予測と合わなければ止める。3 項の和が V̂ と合わなければ止める。
- 寄与は当てはめた軌道の上での配分で、項を外して当てはめ直したときの V ではない。

### 7.4 χ_zm の感度確認（chi_zm_sensitivity.py）

- 変えたのは bounds.chi_zm_high（100 → 1000）だけ。設定は deepcopy して書き換え、元の設定ファイルは変えていない。
- 対象：main_r3・direct_r3。Fig1D と Fig5AB 案 B。各 2 モデル × 20 fold × seed 5 = 200 仕事。
- 点は今の探索で選んだものをそのまま使う。部品は coupled_search の make_jobs・make_context・run_jobs・write_outputs。
- 元の本評価と同じ fold・seed の組で ΔJ_wide を作り、事前に決めた 3 つの読み（変わらない・上限が制約・中間）に当てる（change_row。テスト 1 件）。
- 上流の比較は、上限 1000 どうしで evaluate_pair をやり直す。H1・H2・H5 は相手の範囲が違うので、やり直さない。
- 実行の前に、元の本評価どうしで集計を回し、元の上流の判定が再現することを確かめた。
- 注意：開始点は単位座標の Sobol なので、同じ seed でも χ_zm の物理の開始値は変わる。

### 7.5 再現波形（coupled_waveforms.py・fig5_coupled_waveforms.py）

- 段 = モデル、列 = 濃度（10⁻⁹〜10⁻⁵）。V と Ca の 2 枚。縦軸は図ごとに全パネルでそろえる。
- 重ねるもの（判定の 16 fold）：観測（外側評価の濃度平均の fold 中央値、黒）、学習平均（灰の破線）、予測（seed 平均の fold 中央値と 10〜90 % の幅）。
- Fig5AB 版は fig5_coupled_judgment.make_figures を呼ぶだけで、Fig1D と同じ検証の名前（coupled_waveforms）で保存する。図は 154015 の図とバイト単位で一致する。
- fold 中央値は時刻ごとに取るので、どの fold の波形とも一致しない形になりうる。

## 8. エラーの扱い

規則（エラーは早く出して止める。except で続けない）に従い、例外は 1 か所だけにした。

- 当てはめの途中の非有限（fit_series_or_nonfinite、2026-12-04 利用者が承認）
  - 起きたこと：Fig5AB の本評価で、main_r3・direct_r3 の split_set 3・外側 fold 2・seed 20261224 の 1 開始点で、差分のヤコビアンが非有限になり、least_squares が "array must not contain infs or NaNs" で止まった。最初の 2 回の本評価（141607・151925）は、これで全体が止まった。
  - 扱い：メッセージに "infs or NaNs" を含む ValueError だけを捕まえ、その開始点を有効でない終点（status −3）として記録する。その開始点の系列は捨て、残りの開始点で代表解を出す。ほかの ValueError はそのまま上げる。
  - 記録：jobs.csv の nonfinite_stops 列、model_summary の合計、fig5_coupled_judgment の nonfinite_stops.csv と REPORT の節。
  - テスト 2 件：途中の非有限が記録されて止まらないこと、ほかの ValueError は上がること。
- 開始点で残差が非有限なら、当てはめを始めずに有効でない終点（status −2）として記録する。これは以前からの扱い。
- 有効な終点が 1 つも無ければ止まる（representative_endpoint）。
- 非収束と境界解は例外にせず、jobs.csv の met・n_met・n_at_bound・at_bound に保存する。
- 範囲の外のリッジの初期値、非有限のリザバーの状態、主成分の RMS が 0、予測の形の違いは、置き換えずに止める。

## 9. 漏れの防止とテスト

外側評価の記録が、当てはめ・β の選択・点の選択に入らないことを、テストで確かめている（test_coupled_leakage.py）。

| テストファイル | 件数 | 確かめること |
|---|---|---|
| test_coupled_update.py | 7 | 静止状態が固定点、帰還なしで z が V に届かない、手計算との一致、損失の形、numba と numpy の一致、非有限の扱い 2 件 |
| test_coupled_controls.py | 7 | 相手のモデルの固定点・numba 一致、w_z = 0 で主と一致、G5 のブレーキ、一方向で Ca が V に入らない、tandem・filter の式 |
| test_coupled_leakage.py | 4 | 評価側の記録が学習側の量・β の選択・点の選択に入らない |
| test_coupled_judgment.py | 13 | δ_P の手計算、共通の基準のラベル、関門、H1 の扱い、各量の手計算、1 本抜き、直接の項の比、仕事の欠けで止まる |
| test_null_comparison.py | 5 | 帰無の差の符号と和、帰無側が seed によらない、層別の数、読みの規則 |
| test_null_noise.py | 2 | 7.2 節 |
| test_chi_zm_sensitivity.py | 1 | 読みの分岐 |
| test_fig5_coupled.py | 12 | 分割が 117 を重複なく覆う、分割の検査、読み込みの形、台帳の照合、fold のデータの形、保存値との照合、帰無の関門、仕事の数、設定の違いが決めた項目だけ、--case の検査 |

- 2026-12-05 に上の 8 ファイルを実行し、51 件すべて通った（約 5 秒）。
- tests/test_coupled_model.py（25 件）は、前の簡略確認用のモデル（awa_vca/coupled_model.py）のテストで、今回の数には入れていない。

## 10. 実行の記録

| 実行 | 結果フォルダ | 仕事の数 | 状態 |
|---|---|---|---|
| Fig1D 第 1 段 | 2026-12-03/coupled_search/121543 | 5,784 | 完了 |
| Fig1D 第 2 段 | 2026-12-03/coupled_evaluation/231132 | 2,200 | 完了 |
| Fig1D 判定 | 2026-12-04/coupled_judgment/014927 | — | 完了 |
| Fig5AB 第 1 段（案 B） | 2026-12-04/fig5_coupled_search/141606 | 1,200 | 完了 |
| Fig5AB 第 2 段（最初の 2 回） | 2026-12-04/fig5_coupled_evaluation/141607・151925 | — | 失敗（8 節の非有限） |
| Fig5AB 第 2 段（案 A・B） | 2026-12-04/fig5_coupled_evaluation/152645・153303 | 500・500 | 完了 |
| Fig5AB 判定 | 2026-12-04/fig5_coupled_judgment/154015 | — | 完了 |
| χ_zm の感度確認 | 2026-12-04/chi_zm_sensitivity/200755 | 400 | 完了 |

- 長い実行は setsid nohup で切り離し、log は logs/ に置いた。
- 各結果フォルダの config.json に、使ったコード・設定・入力の sha256 を残している。

## 11. 実装の限界と未決事項

- 境界解：最適化をする全ての当てはめで、少なくとも 1 つの係数が境界に張り付く。
  - τ_m の下限（0.05 s）は時間の分解能（1 フレーム 0.05 s）による限界で、下げても意味が無い。
  - χ_zm の上限は、1000 に広げても J が δ_P より小さくしか変わらなかった。今の範囲の限界として書く（利用者の判断）。
- 収束：主の代表解が一次最適性を満たす割合は 0.68。非収束は結果として保存しているが、取り除いてはいない。
- 設定の流用：β と E の倍率は Fig1D の split_set 1 で決めた値で、Fig5AB では選び直していない。
- 実装上の解釈：w の初期値をリッジ解に固定し、Sobol で振らないこと（2.4 節）。計画書には無い。
- 雑音の見積もり：最初の見積もり（Fig5AB 0.55、Fig1D 0.13）は scratchpad の計算。正式の値は null_noise_comparison/195204 にある。
- 未コミット（2026-12-05 時点）：chi_zm_sensitivity.py・テスト・計画書・結果、fig5_coupled_waveforms.py と結果、docs の追記、この文書。

## 付録：ファイルの一覧

| 区分 | ファイル |
|---|---|
| モデル（純粋関数） | awa_vca/coupled_update.py、coupled_voltage_brake.py、coupled_direct.py、tandem_readout.py、filter_readout.py |
| パイプライン（Fig1D） | coupled_search.py、coupled_evaluation.py、coupled_judgment.py |
| パイプライン（Fig5AB） | fig5_record_cv_splits.py、fig5_data.py、fig5_coupled_search.py、fig5_coupled_evaluation.py、fig5_coupled_judgment.py |
| 追加の解析 | null_comparison.py、null_noise_comparison.py、v_peak_alignment.py、v_drive_decomposition.py、bound_summary.py、chi_zm_sensitivity.py、coupled_waveforms.py、fig5_coupled_waveforms.py |
| 設定 | configs/coupled_search.json、coupled_evaluation.json、coupled_judgment.json、fig5_coupled_search.json、fig5_coupled_evaluation.json、fig5_coupled_judgment.json |
| 計画書 | docs/coupled/coupled_evaluation_plan.md、null_comparison_plan.md、fig5_coupled_plan.md、null_noise_plan.md、chi_zm_sensitivity_plan.md |
| 仕様 | docs/coupled/coupled_update_spec.md、docs/coupled/coupled_implementation_spec.md |
