# 図中の構造・式と根拠の対応表

2026-11-25 時点のリポジトリで照合した。行番号はその時点のもの。
略号：design = `docs/voltage/v_record_cv_design.md`（第 5 版）、inner = `docs/voltage/v_record_cv_inner_plan.md`、outer = `docs/voltage/v_record_cv_outer_plan.md`、expansion = `docs/voltage/v_record_cv_expansion_plan.md`、config = `configs/record_cv_inner.json`。

## 図 1

| 図中の要素 | 根拠（文書） | 根拠（実装） |
|---|---|---|
| 入力 u_k = (log₁₀c + 10)·1[200≤k≤399] | design 3 節 | `awa_vca/data.py:14,24`（STIM_FIRST、STIM_LAST、stimulus） |
| Δt = 0.05 s、a_τ = exp(−Δt/τ) | design 3 節 | `awa_vca/data.py`（FS = 20）、`awa_vca/passive_voltage.py`（DT、decay） |
| 上流 x_k = (1−α)x_{k−1} + α tanh(W x_{k−1} + W_in u_k)、x_{−1} = 0、バイアスなし | design 3 節 | `awa_vca/single_reservoir.py:20` run |
| 256 ノード、密度 0.2、ρ_W 0.9、行列 seed 1 個（20261201） | design 3 節、inner 0.1 節 | config upstream、`awa_vca/record_cv_tasks.py:24` single_states |
| A：V̂ = wᵀx、w はリッジ | design 3 節・4.3 節 | `record_cv_tasks.py:105` ridge_scores、`record_cv_objective.py:126` ridge_design |
| B：前段 128 → 後段 128、計 256。後段は同じフレームの x^S_k を受ける。後段だけを読む | design 3 節、inner 1.2 節 | config candidates.two_stage（n_upstream 128、n_voltage 128、n_total 256、readout「xV のみ」）、`awa_vca/reservoir.py:34` run、`record_cv_tasks.py:30` two_stage_states（[1] = xV だけを返す） |
| B の固定行列 W^S、W^V、W_in、W^{VS} | — | `awa_vca/reservoir.py:19` make_matrices |
| C：v_k = a_v v_{k−1} + (1−a_v) I_k、I = wᵀx、V̂ = v | design 3 節 | `awa_vca/passive_voltage.py:23` first_order_filter。学習は x̃（x の各列に同じフィルタ）へのリッジで、線形性により I の濾波と同じ（design 4.3 節、`record_cv_tasks.py` filtered_states） |
| C の τ_v は格子 G_v（0.01〜10 s、9 点）から内側で選ぶ | design 5 節、inner 1.2 節 | config g_v |
| D1：m_k = a_m m_{k−1} + (1−a_m) m∞(v_{k−1})、v_k = a_v v_{k−1} + (1−a_v)(I_k + g(m_k − m_rest)) | design 3 節（更新の順） | `awa_vca/voltage_amplification.py:56` d1_update（m は前の v から、v は新しい m から） |
| m∞(v) = σ((v−θ)/s)、m_rest = m∞(0)、θ・g は (s, m_rest, κ) から導く | design 3 節 | `voltage_amplification.py:50` derived |
| D2：r_k = a_r r_{k−1} + (1−a_r) v_{k−1}、v の入力に −g_r r_k | design 3 節 | `voltage_amplification.py:63` d2_update |
| 初期状態 v = 0、m = m_rest、r = 0 | design 3 節 | `voltage_amplification.py:85` d1_forward ほか |
| D の学習パラメータ：w、τ_v、τ_m、s、m_rest、κ（261）、D2 は ＋g_r、τ_r（263） | design 6.1 節・6.5 節 | `voltage_amplification.py` 冒頭の座標の定義、`voltage_fit.py:42` d1_bounds |
| D の φ：h ∈ U_D（U の先頭 2 点）× β ∈ B_D（5 点） | design 5 節、inner 0.1 節・1.2 節 | config sobol.n_d_points = 2、beta_d |
| E：V̂ = Σ_{j=0}^{399} w_j u_{k−j}、400 特徴、L = 399 は固定 | design 3 節、inner 1.2 節 | `awa_vca/delay_models.py:12`（MAX_LAG = 399）、config delay（n_features 400）、`record_cv_tasks.py:36` delay_states |
| A・B・C の上流の点集合（Sobol 128 点）、β 35 点 | inner 0.1 節・1.2 節 | config sobol、beta_main |
| ノード数・係数の数・探索候補の数をそろえていない | design 9 節（台帳） | — |
| 状態を生物学的実体と同定しない | design 1 節・3 節（「Ca の流入量との対応は固定しない」） | — |

## 図 2

| 図中の要素 | 根拠（文書） | 根拠（実装・データ） |
|---|---|---|
| 64 ペア（10⁻⁹ 8、10⁻⁸ 16、10⁻⁷ 16、10⁻⁶ 8、10⁻⁵ 16）、pair_id 単位 | design 2 節、inner 0.1 節 | `data/record_cv/splits.csv`（列 split_set、outer_fold、pair_id、role、inner_fold）。ID の表だけを読んで照合した（波形は読んでいない） |
| 外側 4 分割（学習 48・評価 16）、ブロックは 2・4・4・2・4 で層化 | design 2 節 | splits.csv：全 20 fold で評価 16・学習 48、評価の濃度別の数は 2・4・4・2・4 |
| 内側 3 分割（学習 32・検証 16）、2・4・4・2・4 | design 2 節、inner 0.1 節 | splits.csv：inner_fold ごとに 16（2・4・4・2・4） |
| 5 セット × 4 fold ＝ 20、seed 2026112310 + s | inner 0.1 節、expansion 0 節・10 節 | splits.csv（split_seed 2026112311〜15）。各セットで各ペアは評価に 1 回 |
| 前処理量・尺度は T_k だけ（内側）／T_out だけ（外側） | design 4.2 節・4.6 節 | `record_cv_tasks.py:59` prepare_fold、`awa_vca/record_cv_outer.py:23` prepare_outer_train |
| 基準補正は記録の中で完結 | design 4.1 節・4.6 節 | `v_metrics.py:22` baseline_correct |
| 上流の状態は固定で fold 間で共通 | inner 0.1 節（状態の共有の条件）、expansion 3 節 | `record_cv_tasks.py` 冒頭の docstring（層 1） |
| J_sel = (1/3)Σ_k (1/5)Σ_c Q_c(V_k)、Q_c = M_c/(d_c^{T_k})² | design 4.4 節 | `awa_vca/record_cv_scoring.py:67` selection_score |
| 同値の規則（β の大きい方 → 候補番号の小さい方） | design 4.4 節 | `record_cv_scoring.py:92` choose |
| D の φ は 3 fold すべてで最適化解か特殊解のときだけ対象。無ければ選択失敗 | design 7.2 節、inner 0.1 節、outer 6 節 | `record_cv_scoring.py:75` main_eligibility、choose（選択不能） |
| φ* で T_out に再学習 → 凍結（予測・係数・前処理量・尺度、sha256） | outer 2 節 | `record_cv_outer_refit.py`（frozen/、freeze_manifest.json） |
| 凍結の後に E を読み、ȳ^E だけを作る。J_out = (1/5)Σ_c M_c(E)/(d_c^T)² | outer 2 節、design 4.4 節 | `record_cv_outer_score.py`、`record_cv_outer.py:133` score_prediction |
| 評価ペアが別 fold で学習側に入るのは設計どおり（分離は fold ごと） | expansion 3 節・8 節 | — |
| 20 fold は独立な標本ではない | design 2 節、expansion 5 節 | — |

## 図 2 補

| 図中の要素 | 根拠（文書） | 根拠（実装） |
|---|---|---|
| C の初期解（G_v の各 τ_v でリッジ、L_T 最小） | design 5 節 | `record_cv_objective.py:139` passive_initial |
| 特殊解 S_C（D1、D2）、S_D1（D2）、有効性の検査だけ、一次最適性は判定対象外 | design 6.3 節・7.1 節 | `voltage_fit.py:290` special_record（met_first_order = None） |
| 開始点 3 つ。D2-a・b は D1 の代表解から作り、無ければ作らない | design 6.2 節、inner 4 節 | `voltage_fit.py:373` d2_representative_input、config d1_starts・d2_starts |
| 第 1 段：trf、最大 200 評価、ftol = xtol = 1e-8、gtol = 1e-6 | design 6.5 節 | config fit |
| 継続：有効・未達のときだけ 1 回、最大 200 評価、ftol = xtol = None | design 6.5 節 | `voltage_fit.py:271` needs_continuation、`:276` fit_series、config fit.continuation |
| 判定の順（非有限値 → 未完了 → 無効 → 採用候補 → 継続 → 未達） | design 7.1 節の表 | `voltage_fit.py:263` checked_point、非有限値は NonFiniteError（`voltage_fit.py:112`） |
| 無効：max\|v\| > B_v = 10A_T、または基礎状態のスペクトル半径 ≥ 1 | design 7.1 節 | `voltage_fit.py:239` validity |
| q_opt = optimality/max(1, cost) ≤ 10⁻⁶。status は採用の条件にしない | design 6.5 節・7.1 節（第 5 版） | `voltage_fit.py:169` first_order_ratio、config tol_opt |
| R から L_T 最小、同値は S_C → S_D1 → 開始点の番号 | design 7.1 節 | `voltage_fit.py:331` select_representative、priority_order |
| ラベル：最適化解・特殊解（採点できる）／未達のみ・無効（採点不能）／未完了 | design 7.1 節・7.2 節 | `record_cv_scoring.py`（LABELS、SCOREABLE_LABELS） |

## 図 3

| 図中の要素 | 根拠（文書） | 根拠（実装） |
|---|---|---|
| 比較の相手は評価記録の濃度別平均 ȳ_c^E（個々の記録ではない） | design 4.1 節、outer 2 節 | `record_cv_scoring.py:34` window_mse（相手は平均） |
| 窓 W = 200〜599（\|W\| = 400）、0〜199 は主指標に使わない | design 4.1 節 | `v_metrics.py`（PRE、WINDOW） |
| 刺激中 200〜399、刺激後 400〜599 | outer 2 節（併記） | `record_cv_outer.py`（STIMULUS、AFTER） |
| M_c = (1/\|W\|)Σ_W (ŷ_c − ȳ_c^E)² | design 4.1 節 | window_mse |
| Q_c = M_c/(d_c^T)²、J_out = (1/5)Σ_c Q_c、平方根は取らない | design 4.1 節・4.4 節 | `record_cv_scoring.py:44` normalized_mse、`record_cv_outer.py:133` |
| d_c^T = max(a_c^T, a_floor^T)、a_c^T = RMS_W(ȳ_c^T)、a_floor^T = median_c RMS_{0..199}(ȳ_c^T) | design 4.2 節 | `record_cv_objective.py:43` denominators |
| T は外側学習 48（内側の J_sel では 32） | design 4.2 節（算出範囲） | prepare_outer_train、prepare_fold |
| 縦軸 a.u. | 模式波形のため（実データの単位は %ΔF/F0：`awa_vca/data.py` docstring） | — |
| 波形と棒の値 | 図 3 専用の合成データ（`make_method_figures.py` synthetic_data、seed 20261125）。数値は `output/fig3_synthetic_*.csv` | — |

## 照合で気づいた点（図の確定には影響しない）

- C の実装は、I を濾波せず、x の各列を同じフィルタで濾波した x̃ にリッジを当てている。線形なので I_k = wᵀx_k の濾波と同じ式になる（design 4.3 節に記載あり）。図 1 は式の形で描いた。
- design 4.3 節の L_T は記録の和の形で書かれている。実装は濃度別平均への残差と、モデルによらない定数 K_T に分けている。両者は同じ値になる（design 4.1 節の分解）。
- inner 2 節の分割表の列の説明（1 行に inner_fold）は、inner 0.1 節で「長い形 (split_set, outer_fold, pair_id)」に訂正済み。splits.csv は訂正後の形。
- 依頼文の「無効等 → 理由を記録」のうち、非有限値は記録して続けるのではなく、計算を止める扱い（design 7.1 節）。図 2 補では分けて描いた。
- 依頼文の「各モデル 3 開始点」について：D2-a・b は D1 に採点できる代表解が無いと作らないので、D2 の開始点は 1 つになりうる。図 2 補に注記した。
