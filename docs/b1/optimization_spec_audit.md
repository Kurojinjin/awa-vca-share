# 現行 B1 の最適化手順の仕様監査

作成：2026-11-09。現状の仕様を、コード・config・保存結果から整理した資料。改善案は含めない。

- 監査では、再学習・再探索・範囲や停止条件の変更・test を使った比較は行っていない。
- 検算は `audit_checks.py` で行い、結果を `results/2026-11-09/193238_optimization_audit_checks/` に置いた。以下では「検算」と書く。
  - 中身：保存値からの再計算、旧 S1 の 1 点の再計算、Sobol 点の再生成。
- 表記の区別
  - **事実**：コード、保存物、検算で確かめたこと。
  - **解釈**：そこから推論したこと。
  - **未確認**：確かめられなかったこと。

---

## 0. 全体の流れ（最初に答えること）

調査対象は 3 つある。

- **A**：現行の pilot run
- **B**：現行の search_selected run
- **C**：旧 S1 探索

**B は、C で選ばれた設定（候補 1、β = 10）を固定して、seed 20261109 の 1 つだけで再学習・評価した run である。C の探索を新しいリポジトリで再実行したものではない。** C の 256 候補の評価や選択後の処理は、旧リポジトリの出力（`legacy/old_output/`）としてだけ残っている。

| # | 問い | A pilot | B search_selected | C 旧 S1 探索 |
|---|---|---|---|---|
| 1 | 入力データ | `data/recordings.csv` の Fig1D N2 64 記録（V・Ca、%ΔF/F0、20 Hz × 600 フレーム）。モデルへの入力は刺激 u だけ | 同じ | 同じ表の train 48 記録だけ（10⁻⁷ は読み込まない。`search_v.py` の `load_train` に assert がある） |
| 2 | 固定するもの | NS = NV = 100、密度、ρ = 0.9、seed、αS・αV・input_scale・inter_scale（pilot の値）、入力の符号化、名目の刺激時刻、τK = 0.4 s、切片なし、初期状態、Ca の bounds・開始点 | A と同じ。ただし αS・αV・尺度・β は C で選んだ値に固定 | NS・NV、密度、ρ、τK、入力の符号化・時刻、切片なし |
| 3 | 候補から選ぶもの | β（9 点） | なし（β は 10 で固定。格子は 1 点） | (リザバーの 4 ハイパラ, β) の組：256 × 10 |
| 4 | train から推定するもの | wV（100 個）→ θ, σ, G0, τC | 同じ | fold ごとの wV だけ（Ca は選択後に推定） |
| 5 | 最小化する目的関数 | wV：個体 × フレームの二乗誤差の和 ＋ β‖w‖²。Ca：個体 × フレームの Ca の二乗誤差の和 | 同じ | 各 fold の wV は A と同じ形。選択のスコアは S1（9 節） |
| 6 | 候補を選ぶデータ | train の 4 濃度で、1 濃度を外す内側の検証 | なし | train の 4 濃度で、1 濃度を外す fold × 5 seed |
| 7 | 最終評価 | 10⁻⁷（以前に評価済み。8 節） | 10⁻⁷ | 選択後に旧 `after_selection.py` で、5 seed × 10⁻⁷ |
| 8 | 保存されるもの | `results/2026-11-09/175603_pilot/model/`：固定行列、wV、θ・σ・G0・τC、τK | `results/2026-11-09/175614_search_selected/model/`：同じ構成 | 旧 `search_after/final_seed*/checkpoint`：5 seed 分 |

「最適化」の内訳は次のとおり。同じ語でまとめず、別のものとして扱う。

| 段階 | A | B | C（旧） | 方法 |
|---|---|---|---|---|
| リザバー設定の候補探索 | なし（固定） | なし（C の結果を使う） | あり | Sobol 256 点の全数評価 |
| β の選択 | あり | なし | あり（候補と同時） | 格子の全数評価 |
| wV の推定 | train 全体 | train 全体 | fold の train | リッジ（閉形式） |
| Ca の係数の非線形推定 | train 全体 | train 全体 | 選択後に、fold の train（20 回）と train 全体（5 seed） | least_squares、16 開始点 |
| 固定後の再推定 | — | B 自体がこれにあたる | 選択後に train 全体で wV と Ca | — |
| 評価 | 全 5 濃度（test は 10⁻⁷） | 同じ | 5 seed × 全濃度 | 指標は `evaluate.py` |
| 感度分析 | なし（旧 pilot では τK 3 水準） | なし | 選択後に validation で記述（τK、遅れ、容量、skip、u-direct-V、凍結 pilot） | 選択は変えていない |

---

## 1. 調査対象と証拠

| 対象 | コード・関数（SHA-256 の先頭 12 桁） | config | run・artifact | 確認状態 |
|---|---|---|---|---|
| A pilot | `run.py`（2606a8fd564d）の `fit` 68–88 行。`awa_vca/train.py`（d5af5e482ce7）の `gram_terms` 24、`solve_readout` 33–37、`select_beta` 40–53、`fit_calcium` 67–92。`awa_vca/model.py`（3a0c6db21daf）の `predict_calcium` 40–48。`awa_vca/calcium.py`（f0da495da086）。`awa_vca/reservoir.py`（fab4ed014553） | `configs/pilot.json`（9357c789c94d）。run の config.json と完全に一致 | `results/2026-11-09/175603_pilot/` の environment.json（Python 3.9.20、numpy 1.26.4、scipy 1.13.1。git は未コミットで、commit は記録されていない） | **CONFIRMED**（コード、config、保存物、loss の再計算が一致） |
| B search_selected | A と同じコード | `configs/search_selected.json`（bca45d7ef295）。run の config.json と一致 | `results/2026-11-09/175614_search_selected/`。旧 `final_seed20261109` と Ca の開始点ごとの loss の差は ≤ 5.5e−12 | **CONFIRMED**（選択済み設定での 1 seed の再学習として） |
| C 旧 S1 探索 | `legacy/experiments/reservoir_ca_b1/search_v.py`（78f4fe7565ee）の main 30–60。`legacy/awa/vca/search.py`（473ac0baf7ee）の `solve`・`grams`。`after_selection.py`（fa7a6540a8e2）の `fold_eval` 36–、`final_eval` 67– | `legacy/experiments/reservoir_ca_b1/configs/search.json`（b9daa7d5e751） | `legacy/old_output/search_v/`（scores.npz (256, 5, 4, 10)、s1_table.csv、selection.json、landscape.json、meta.json）、`search_after/`、`search_stage0/`、`runs.csv` | **PARTIALLY_CONFIRMED**。下に理由 |

C を PARTIALLY_CONFIRMED とした理由：
- **確認できたこと**
  - 保存スコアから選択を再計算すると、保存された選択と一致した（`s1_selection_recomputed.csv`）。
  - 現行コードで候補 1・seed 20261109 の fold × β の MSE を計算し直すと、保存値と完全に一致した（差 0。`s1_point_recomputed.csv`）。
  - 候補点は、記録された生成法で作り直すと完全に一致した（`s1_candidates_regenerated.csv`）。
- **確認できなかったこと（CANNOT_VERIFY）**
  - 探索を実行したときのコードの hash。旧 `code_sha256.txt` は pilot の時点のもので、`search.py`・`search_v.py`・`after_selection.py` を含まない。`legacy/` の複製が実行時のものと同じだという直接の証拠は無い。上の数値の一致は間接の裏付けにとどまる。
  - 256 候補すべての再計算はしていない（範囲外）。

参照した Report：
- 旧 `results/reservoir_ca_b1/REPORT_A.md`（pilot の計画）
- 旧 `REPORT_B.md`（pilot の結果）
- 旧 `REPORT_A_SEARCH.md`（探索の計画。§10 が承認版）
- 旧 `REPORT_B_SEARCH.md`（探索の結果）
- このリポジトリの `docs/current/handoff.md`、`README.md`、`docs/b1/b1_parameters_weights.md`

---

## 2. 最適化の全体フロー

### 2.1 A pilot（B も同じ。B は β の格子が [10] だけ）

```
1  recordings ← data/recordings.csv（64 行）。CSV の hash を台帳と照合         run.main 163–169
2  matrices ← make_matrices(seed, …)                                         run.fit 70–71
3  for c in train の 4 濃度:  X_c ← reservoir.run(matrices, u_c)[1]  (600, 100)
4  terms_c ← (X_cᵀX_c, X_cᵀ Σ_{i∈c} v_i, n_c)                                 train.gram_terms
5  for β in beta_grid:                     # 9 点（B は 1 点）               train.select_beta
       for held in train の 4 濃度:
           w ← solve(Σ_{c≠held} n_c X_cᵀX_c + βI, Σ_{c≠held} X_cᵀ Σ v)
           rmse[β, held] ← √mean_{i∈held, k}(v_i[k] − X_held[k] w)²
   β* ← argmin_β mean_held rmse（同値なら大きい β）
6  wV ← solve(Σ_c n_c X_cᵀX_c + β*I, Σ_c X_cᵀ Σ v)      # train 全体             run.fit 78
7  V̂_c ← X_c wV（train の 4 濃度。in-sample）
8  for s in Sobol 16 点:  least_squares(residual, s, bounds, trf)              train.fit_calcium
   (θ, σ, G0, τC) ← loss が最小の開始点の解
9  全 5 濃度を刺激だけから予測し、train・test を評価。test には train の平均から作った参照を並べる   run.main 174–176
```

### 2.2 C 旧 S1 探索（実装のループ順）

計画（依頼文の例）とは、ループの順が違う。実装は **候補 → seed → fold → β** の順である（`search_v.py` 37–45）。

```
for h in 256 候補:
    for seed in 5 seeds:
        model ← B1(seed, h)                      # 行列を作る
        F_c ← xV の状態（train の 4 濃度）         # 再利用：fold・β に依らない（データを使わない）
        G_c ← (F_cᵀF_c, F_cᵀ Σ_{i∈c} v_i)          # 再利用：4 濃度分を 1 回だけ計算
        for held in 4 fold:
            for β in 10 点:
                w ← solve(Σ_{c≠held} n_c G_c + βI, …)  # 外した濃度の G は使わない（情報は fold の train だけ）
                mse[h, seed, held, β] ← mean_k(F_held w − ȳ_held)²
                ind[h, seed, held, β] ← median_i √mean_k(v_i − F_held w)²   # 補助。選択に使わない
S1[h, β] ← mean_seed( mean_fold mse )
(h*, β*) ← argmin S1（同値なら大きい β、次に小さい候補番号）
--- after_selection.py（選択は読むだけで、変えない） ---
for seed, held:  w ← fold の train で解く（β*）。V̂ ← F w。Ca ← fit_ca(fold の train の V̂、Ca)。外した濃度の Ca を評価   # 20 回
for 感度の条件:  同じことを記述として行う
for seed in 5:  w ← train 全体（β*）。Ca ← fit_ca(train 全体)。全濃度を評価（10⁻⁷ を含む）   # final_eval
```

- 計算の再利用：状態 F_c と G_c は、(候補, seed) ごとに 1 回だけ計算する。
- 情報の使用範囲：外した濃度の G_c を計算はしているが、solve には入らない（`search.py` 46–49 の `concs`）。F_c は刺激だけで決まり、データを使わない。

---

## 3. パラメータと決定方法

| 項目 | 役割 | 区分 | 値・範囲 | 使用データ | 決定方法 |
|---|---|---|---|---|---|
| NS, NV | ノード数 | 固定（データ不使用） | 100, 100 | — | config。探索していない（REPORT_A §4.2） |
| WS, WV | 再帰行列 | 固定（乱数） | 一様 (−1, 1)、密度 0.2、ρ = 0.9 に規格化 | — | `SeedSequence(seed).spawn(4)`。**同じ seed の候補どうしでは完全に同じ行列**（検算で、尺度を変えても一致した） |
| Win, WVS | 入力・層間の行列 | 固定（乱数 × 尺度） | ±input_scale、±inter_scale | — | 同じ seed では、同じ乱数を尺度倍したもの（比のずれ ≤ 1e−12）。seed を変えると 4 行列すべてが変わる |
| αS, αV | 漏れ率 | A は固定、B は探索で選んだ値を固定 | A：0.05, 0.2。B：0.0564, 0.135 | B：C の train fold | A の値の由来は「config。探索しない」とだけ書かれている（REPORT_A §4.2）。それ以上の根拠は未確認 |
| input_scale, inter_scale | 尺度 | 同上 | A：0.1, 0.3。B：0.187, 0.767 | 同上 | 同上 |
| 入力の符号化 | 刺激の振幅 | 固定 | u = log10 c + 10（1〜5） | — | 旧 ESN と同じ（REPORT_A §4.2） |
| 刺激時刻・遅延 | 入力の時刻 | 固定 | フレーム 200〜399、遅延 0 | — | 名目の値。実際の応答開始は 1.15〜1.36 s 遅い（handoff 2 節）。遅延 0.6・1.2 s は C の選択後の感度で記述しただけ |
| seed | 行列の乱数 | 固定 | A・B：20261109。C：20261109〜13 | — | 事前に指定（REPORT_A_SEARCH §2.3）。最適化の対象ではない |
| wV | V の読み出し (100,) | 推定 | — | train（A・B）、fold の train（C） | リッジ（4.1） |
| β | リッジ係数 | 選択 | A：1e−6〜1e2 の 9 点 → 1。B：10 で固定。C：1e−6〜1e3 の 10 点 | A：train の内側 fold。C：train の fold × seed | 9 節 |
| θ, σ, G0, τC | Ca の段 | 推定 | bounds：θ [−2, 6]、σ [0.05, 5]、G0 [0.001, 1000]、τC [0.1, 30] s | train（V̂ と Ca） | 4.2・6.2。**推定値はあるが、θ と G0 は個別には識別されない**（10 節） |
| τK | 観測フィルタ | 固定（データ不使用） | 0.4 s | — | pilot 用の近似で、出典は未確認（REPORT_A §10.2） |
| 観測尺度・切片 | — | 固定 | %ΔF/F0 = (F/F0 − 1)·100。V の読み出しに切片なし。K の利得 1。Ca の尺度は G0 が担う | — | REPORT_A §4.2 |
| 初期状態 | — | 固定 | xS = xV = 0 | — | u = 0 での固定点。washout は無い |
| C_rest = y_rest | 基礎状態 | **導出**（推定係数から計算） | τC G0 φ(0)。A：1.447、B：0.981 | — | `calcium.rest_level` |

---

## 4. 目的関数の正確な定義

### 4.1 V の読み出し

記号：train の濃度 c、個体 i ∈ c、フレーム k = 0〜599。状態 X_c (600, 100)、教師 v_i (600,)。

```
コードが解く式（train.solve_readout 33–37）:
    (Σ_c n_c X_cᵀX_c + β I) w = Σ_c X_cᵀ (Σ_{i∈c} v_i)
これを正規方程式とする目的:
    L_V(w) = Σ_c Σ_{i∈c} Σ_k (v_i[k] − X_c[k] w)²  +  β ‖w‖²
           = Σ_c n_c ‖v̄_c − X_c w‖²  +  β ‖w‖²  +  Σ_c Σ_i ‖v_i − v̄_c‖²（w に依らない）
```

| 確認項目 | 実装 |
|---|---|
| 和か平均か | **和**（SSE）。データ数で割らない |
| ridge 項 | β‖w‖²。β にデータ数（28 800 行）の倍率は掛けない |
| 切片 | なし。リザバーにバイアスも無いので、刺激前の V̂ ≡ 0（検算：刺激前の予測の最大絶対値 0.0） |
| 重み | 個体・フレームは等しい。濃度の重みは n_c に比例（8 : 16 : 8 : 16） |
| 使用フレーム | 0〜599 のすべて |
| shape | 拡大系なら X (28 800, 100)、y (28 800,)。実装は濃度ごとのグラム行列（100, 100）で解く |
| 個体を並べた系との対応 | 同じ解になる（`tests/test_model.py::test_gram_ridge_equals_stacked`。検算：保存 wV と拡大系 lstsq の相対差は A 7.1e−12、B 1.9e−12） |

### 4.2 Ca の係数

```
train.fit_calcium の residual(p)（73–79 行）:
    p = (θ, log σ, log G0, log τC)
    for c in sorted(train の濃度):
        ŷ_c ← predict_calcium(V̂_c, θ, σ, G0, τC, τK)["calcium"]   (600,)
        r_c ← (ŷ_c[None, :] − ca_obs[rows_c]).ravel()               (n_c · 600,)
    return concat(r_c)                                               (48 · 600 = 28 800,)

predict_calcium（model.py 40–48）:
    φ = sigmoid((V̂ − θ)/σ);  J = G0 φ
    C = lfilter(J; τC)、初期値 C_rest;  y = lfilter(C; τK)、初期値 C_rest     # K は C の後に掛ける
    ŷ = y − C_rest
least_squares が最小化する量 = ½ Σ r²（scipy の cost）。argmin は SSE と同じ
```

| 確認項目 | 実装 |
|---|---|
| 入力 V | **予測 V̂**（段階 A の wV による train の in-sample 予測）。観測 V ではない |
| 残差 | **個体ごと**（平均波形ではない）。ただし予測は濃度ごとに共通なので、Σ r² = Σ_c n_c‖ȳ_c − ŷ_c‖² ＋ within（定数） |
| 重み | 個体・フレームは等しい。明示の重みは無い |
| 単位・正規化 | %ΔF/F0 のまま。濃度間でも V–Ca 間でも正規化しない |
| baseline | 予測は y − C_rest（基礎状態を引く）。観測側の基線は補正しない（Ca は褪色補正なし） |
| 使用フレーム | 0〜599 のすべて |
| 罰則項 | なし |

### 4.3 保存された loss の定義

`calcium_starts.csv` の `loss` 列は、`np.mean(result.fun ** 2)`（`train.py` 88 行）である。残差数で割った**個体 × フレームの MSE** で、scipy の `result.cost`（½ SSE）ではない。

| 保存名 | 保存値 | 正確な定義 | 残差数 | 再計算値 | 差 |
|---|---|---|---|---|---|
| A の `loss`（最小） | 14.557456 | Σ r² / 28 800（個体 × フレームの MSE） | 28 800 | 14.557456 | 0 |
| B の `loss`（最小） | 14.331345 | 同上 | 28 800 | 14.331345 | 0 |
| B の開始点 9 の `loss` | 14.622293 | 同上（θ 1.309、σ 0.05 で下限、G0 16.09、τC 5.29 s） | 28 800 | 14.622293 | 1.8e−15 |
| 参考：A の scipy cost | — | ½ Σ r² | 28 800 | 209 627.4 | — |
| 参考：A の RMSE | — | √MSE | 28 800 | 3.815 | — |
| 参考：A の平均波形の損失 | — | Σ_c n_c‖ȳ_c − ŷ_c‖² / 28 800 | — | 1.977 | — |

出典：`loss_definitions.csv`、`calcium_starts_recomputed.csv`。開始点 32 個すべてで、差は ≤ 3.6e−15 だった。

---

## 5. 学習時の実効的な重み

| 区分 | V（A / B） | Ca（A / B） | 出典 |
|---|---|---|---|
| 1. 明示の重み | なし（個体・フレームは等しい） | なし | `train.py` |
| 2. 個体数による濃度の重み | n_c ∝ 8 : 16 : 8 : 16 | 同じ | `recordings.csv` |
| 3. 振幅の尺度による偏り | V の振幅は濃度間で数倍以内 | Ca の振幅は濃度間で 10 倍以上違う。between の濃度配分は 10⁻⁵ が 63 / 66 %、10⁻⁶ が 28 / 23 % | `results/2026-11-09/182329_b1_loss_breakdown/` |
| 4. 時間窓の長さ | 刺激前 200、刺激中 200、刺激後 200 フレーム | 同じ | — |
| 5a. within（係数に依らない） | SSE の 95.2 / 96.2 % | 86.4 / 87.8 % | `parameter_independent_share.csv` |
| 5b. 刺激前の between（予測が 0 に固定されるので、係数に依らない） | 1.7 / 1.7 % | 1.5 / 1.5 % | 同上 |
| 残り（係数で変わり得る部分の、現在の解での大きさ） | 3.1 / 2.1 % | 12.1 / 10.7 % | 同上 |

- within と刺激前の between は、係数に依らない（事実）。
  - within：共通の予測を当てるので、個体差の項は w にも Ca の係数にも依らない。
  - 刺激前：V̂ と ŷ が厳密に 0 なので、どの wV・(θ, σ, G0, τC) でも同じ値になる。
- 上の割合は**現在の解での SSE の配分**であって、係数への影響の大きさではない（解釈の注意）。係数への影響は、残差の係数に対する感度（ヤコビアン）で決まる。それは計算していない（未確認）。

---

## 6. 初期値・候補・探索範囲

### 6.1 リザバーの探索（C）

| 項目 | 内容 | 根拠 |
|---|---|---|
| 候補数 | 256 × β 10 = 2 560 組 | search.json、scores.npz |
| 生成法 | `qmc.Sobol(d=4, scramble=True, seed=0).random(256)`（z ∈ [0, 1)⁴） | search.json の `sampler` |
| 座標の変換 | x = exp(log lo + z (log hi − log lo))（対数で一様） | 検算で、再生成と保存候補の相対差が 0 |
| 範囲 | αS [0.01, 0.5]、αV [0.02, 1.0]、input_scale [0.01, 1.0]、inter_scale [0.03, 1.0] | search.json |
| pilot の設定を含むか | **含まない**。最も近い候補は 214 番で、範囲で正規化した対数距離は 0.165 | `s1_candidates_regenerated.csv` |
| 基礎の乱数行列の共有 | 同じ seed の中では全候補で共有（WS・WV は同一、Win・WVS は尺度倍） | 3 節の検算 |
| seed 間で変わるもの | 4 行列すべて | 同上 |
| 選ばれた点 | 候補 1（Sobol の 2 点目）。範囲の端ではない（`params_at_range_edge` は空） | selection.json |

### 6.2 Ca の最適化（A・B・C の選択後の処理で共通）

| 項目 | 内容 |
|---|---|
| 変数 | p = (θ, log σ, log G0, log τC)。元の尺度へは σ = e^{p₂}、G0 = e^{p₃}、τC = e^{p₄} |
| bounds（変換後） | [−2, 6] × [log 0.05, log 5] × [log 0.001, log 1000] × [log 0.1, log 30] |
| 開始点 | `qmc.Sobol(4, scramble=True, seed=0).random(16)` を lo + z (hi − lo) で写す（`train.py` 82） |
| 開始点の集合の同一性 | seed と bounds が同じなので、全 run で同じ 16 点になる。検算：現行コードで作り直した 16 点と、旧 pilot・旧 final_seed20261109 の記録との差は ≤ 8.9e−16 |
| **初期値の広がり**（実際の 16 点） | θ −1.94〜5.88、σ 0.065〜4.47、G0 0.0019〜**471**、τC 0.10〜22.9 s |
| **bounds の広がり** | G0 は 1000 まで。開始点に 471〜1000 の点は無い |
| 失敗・非収束・境界解 | 例外にしない。開始点ごとに status・nfev・`at_bound`（範囲の中の位置が < 0.01 または > 0.99）を記録する。採用の規則は変えない |
| 最終解の選び方 | `table.loss.idxmin()`（`train.py` 91）。同値のときは pandas の idxmin の仕様で最初の行になる（明示の同点規則は無い） |
| 開始点の保存 | 旧コードは開始点を ca_starts.csv に保存していた。**現行の calcium_starts.csv には開始点の列が無い**（再生成で同じになることは確認した） |

---

## 7. solver と停止条件

| 項目 | 実際の設定 | 明示／既定 | 根拠 |
|---|---|---|---|
| V の solver | `scipy.linalg.solve(A + βI, b, assume_a="pos")` | 明示 | `train.py` 37 |
| dtype | float64 | 既定 | 検算 |
| 正規方程式か拡大系か | 濃度ごとのグラム行列による正規方程式。拡大系 lstsq との照合は、**現行コードでは行わず、記録もしない**（旧コードは `readout_info.json` に記録していた） | — | `train.py`。旧 `train.ridge` |
| 条件数 | Σ n_c X_cᵀX_c は A 1.46e14（数値ランク 98/100）、B 6.3e11（100/100）。β を足すと A 2.15e5、B 6.0e4 | — | `readout_conditioning.csv`。A は旧 readout_info の cond_A 214 790.8 と一致 |
| solve と lstsq の差 | A 7.1e−12、B 1.9e−12（保存 wV と拡大系 lstsq） | — | 同上 |
| 警告・例外 | 捕まえない（例外なら止まる）。警告の記録は無い | — | コード |
| scipy の版 | 1.13.1 | — | environment.json |
| method | trf | 明示 | `train.py` 85 |
| loss | 'linear' | 既定 | 1.13.1 の signature |
| jac | '2-point'（有限差分） | 既定 | 同上 |
| ftol, xtol, gtol | 1e−8, 1e−8, 1e−8 | 既定 | 同上 |
| max_nfev | None → trf では 100 × 変数の数 = 400 | 既定 | 1.13.1 の `trf.py` 247–248 |
| x_scale | 1.0（変換後の空間で） | 既定 | signature |
| tr_solver | None（密なヤコビアンでは 'exact' が選ばれると文書にある） | 既定 | signature・docstring |
| 開始点数 | 16 | config | — |
| nfev | A 21〜35、B 17〜32（全点 status 2 = ftol で停止） | 記録あり | calcium_starts.csv |
| njev・反復数 | **CANNOT_VERIFY**（保存していない） | — | — |
| residual の実際の呼出し数 | **CANNOT_VERIFY**。1.13.1 の文書では、trf の nfev は数値ヤコビアンのための呼出しを数えない | — | `least_squares.py` 481 行付近 |
| optimality（勾配の大きさ） | **CANNOT_VERIFY**（`result.optimality`・`grad` を保存していない） | — | — |

---

## 8. データ分割と情報の流れ

| 段階 | training | validation | 外側評価 | 決定するもの |
|---|---|---|---|---|
| A：β の選択 | train の 3 濃度 | 外した 1 濃度（4 通り） | — | β |
| A・B：wV | train の 4 濃度 | — | — | wV |
| A・B：Ca | train の 4 濃度（入力は in-sample の V̂） | — | — | θ, σ, G0, τC |
| A・B：評価 | — | — | 10⁻⁷（train の 4 濃度も記述として） | — |
| A・B：参照 | train の 4 濃度の平均だけ（内挿・最近傍） | — | 10⁻⁷ と比べる | — |
| C：S1 | fold の train（3 濃度） | 外した 1 濃度の平均 V 波形 | 読み込まない | (h, β) |
| C：選択後の Ca（fold） | fold の train の V̂ と Ca | 外した濃度の Ca | — | 記述だけ |
| C：感度 | fold の train | 外した濃度（選択と同じ fold） | — | 記述だけ |
| C：final | train の 4 濃度 | — | 10⁻⁷（5 seed） | — |

| 確認事項 | 結果 | 根拠 |
|---|---|---|
| fold 内で wV を推定しているか | している（A の `select_beta`、C の `solve(G, n, tr, β)`） | `train.py` 44–47、`search_v.py` 44 |
| C の fold 内の Ca の入力 V | その fold の train で解いた w による V̂ | `after_selection.py` 51・56 |
| β を選ぶスコアの範囲 | A：外した濃度の個体 × フレーム。C：外した濃度の平均 V 波形 | 9 節 |
| seed 別か共通か | C は全 seed で共通の 1 値 | `search_v.py` 51–54 |
| fold 別か共通か | A・C とも共通の 1 値（fold ごとに選び直さない） | 同上、`train.py` 50–51 |
| 最終の再学習 | 選んだ β で train 全体の wV、続いて Ca | `run.py` 78–83、`after_selection.py` 70–73 |
| 外側評価を候補の選別に使ったか | C は 10⁻⁷ を読み込んでいない（assert）。A の β の選択と Ca の推定は train だけ（`run.fit` は `is_train` で絞る） | コード |
| 感度分析が選択を変えたか | `after_selection.py` は selection.json を読むだけで、書き換えない | コード |

**10⁻⁷ を評価した記録（時系列）**。10⁻⁷ は完全な未見データではない。

| 時刻（2026-11-09） | 事象 | 根拠 |
|---|---|---|
| 01:23 | 旧 pilot の run で 10⁻⁷ を評価 | 旧 runs.csv |
| 01:26 | REPORT_B に pilot の test の結果を記載 | ファイルの時刻 |
| その後 | 探索の計画（REPORT_A_SEARCH）。pilot の test を見た後だと、計画自身の E6 に書かれている | REPORT_A_SEARCH §8 |
| 02:01 | S1 探索（10⁻⁷ は読み込まない） | runs.csv |
| 02:03、02:05 | after_selection を 2 回実行し、いずれも 5 seed × 10⁻⁷ を評価。2 回目は 1 回目と完全に一致し、出力は上書き | runs.csv、REPORT_B_SEARCH 181–183 行 |
| 17:23 | 移行時の旧パイプラインの再実行で、pilot が再び 10⁻⁷ を評価 | `legacy/rerun_stopped_20261109/log_pilot.txt` |
| 17:56 | 現行 A・B の run で 10⁻⁷ を評価 | results の各 REPORT.md |
| 18:13 | 確認資料（`results/2026-11-09/181310_b1_inspection/`）で 10⁻⁷ の図と数値を表示。設定は変えていない | 同フォルダ |

---

## 9. 選択スコアと集約

### 9.1 A の β の選択（`train.select_beta`）

```
rmse(β, h) = √( mean_{i ∈ held=h, k} (v_i[k] − X_h[k] w_{−h,β})² )      # 外した濃度の全個体・全フレームをまとめて √
score(β)   = (1/4) Σ_h rmse(β, h)                                          # fold を等しい重み（個体数による重みなし）
β*         = max{ β : score(β) = min score }                               # 同値なら大きい β
```

- 個体ごとに √ してから平均するのではない。外した濃度の個体 × フレームをまとめて √ をとる。
- 近最適集合は定義していない。
- 結果：β* = 1。score(1) = 0.6691、score(10) = 0.6708（`beta_selection.csv` から計算）。

### 9.2 C の S1（`search_v.py`）

```
mse(h, s, f, β) = mean_k ( F_f[k] w_{−f,β} − ȳ_f[k] )²                   # 外した濃度の個体平均の波形に対する MSE（600 フレーム）
per_seed(h, s, β) = (1/4) Σ_f mse                                          # 先に fold を等しい重みで平均
S1(h, β)          = (1/5) Σ_s per_seed                                     # 次に seed を等しい重みで平均
SE(h, β)          = sd_s(per_seed) / √5
選択: (h*, β*) = 辞書式の最小 (S1, −β, h)                                   # 同値なら大きい β、次に小さい候補番号
近最適集合 = { (h, β) : S1 ≤ S1(h*, β*) + SE(h*, β*) }
補助（選択に使わない）: ind = median_i √mean_k(v_i − pred)²、内挿 fold・外挿 fold 別の平均、参照波形
```

| 項目 | A の β の選択 | C の S1 |
|---|---|---|
| 誤差 | RMSE（外した濃度の個体 × フレーム） | MSE（外した濃度の平均波形） |
| 個体数の重み | 外した濃度の中では、個体が等しい重み | なし（平均波形） |
| 集約 | fold を等しい重みで | fold → seed の順に等しい重みで |
| 同点処理 | 大きい β | 大きい β → 小さい候補番号 |
| 近最適集合 | なし | +1 SE |

C の結果（検算）：
- (h*, β*) = (1, 10)、S1 = 0.032086、SE = 0.001134。
- 2 番目は候補 94・β 10 で、S1 = 0.033354（差 0.00127 ≈ 1.1 SE）。
- 近最適集合は 1 組だけ。
- 2 560 組に NaN は無い。
- 最良の β が格子の端（1e−6 か 1e3）にある候補が 4 つある（`s1_selection_recomputed.csv`）。

---

## 10. 最適化の結果をどう点検しているか

| 点検事項 | 確認済みの証拠 | 未確認部分 | 評価への影響 |
|---|---|---|---|
| 多開始点の一致・別解 | A は 16/16 が同じ loss（相対差 < 1e−8）。B は 15/16 が一致し、1 点が別解 14.622（σ 下限、G0 16） | 開始点の G0 は 471 以下だけで、上限付近から始めた点は無い。16 点で別の局所解を網羅できたかは未確認 | 一致は「この 16 点からは同じ点に来た」ことだけを示し、大域最適も識別も示さない |
| 境界到達 | 採用した解の G0 が、A・B・C の fold 20 回・final 5 seed のすべてで上限 1000 | 上限を外したときの解（A は段階 0 で G0 = 1e5 まで固定して調べた。B は未確認） | 境界解は、上限の置き方に解が依存することを意味する。失敗とも成功とも決められない |
| 勾配・optimality | すべて status 2（ftol） | optimality、境界での射影勾配、njev は保存していない | ftol 停止は、相対的な改善が小さくなったことを示すだけ |
| gate の実使用範囲 | A：段階 0 で、train の全フレームが φ < 0.1（φ の最大は 0.020）。B：確認資料で φ の最大 0.0203 | B の z = (V̂ − θ)/σ の分布表は作っていない | 指数関数の裾だけを使っていることは、A・B の双方で φ の最大から裏付けられる |
| θ と G0 の補償 | A の段階 0：G0 を 10〜1e5 に固定すると、loss は 15.25 → 14.5565 と単調に下がる。G0 ≥ 300 では最小値との相対差 ≤ 0.02 %（`profile.csv` の loss_rel_to_min）。θ − σ ln G0 → 0.30 | B のプロファイルは無い | θ・G0 の個別の値を機構として解釈する根拠は無い。G0 exp(−θ/σ) と σ の組でしか言えない（A について。B は類推） |
| τC と K への依存 | 旧の選択後の感度で、τK を 0.2・0.6 s にすると、Ca の validation MSE は 2.27・6.2（0.4 s では 3.42）（handoff 3.2） | τK を変えたときの τC の推定値の動きを、この監査では読んでいない（`sensitivity.csv` にある見込み） | τK を固定したことが τC の推定値を決めている可能性がある（解釈） |
| V の予測誤差の Ca への伝播 | A：観測 V を入れて Ca の段だけ当てはめると τC = 0.27 s で、V̂ を入れたとき（2.85 s）と大きく違う（旧の診断） | B では同じ診断をしていない | Ca の係数は、V̂ の形に条件付けた値。A の診断結果を B に流用はできない |
| seed への依存 | C の final 5 seed：θ 3.08〜3.23、σ 0.366〜0.398、τC 3.27〜3.43、10⁻⁷ の Ca MSE 1.61〜1.77、V MSE 0.050〜0.054（`final_test.csv`） | 現行 B は 1 seed だけ | B の数値は、5 seed のうちの 1 つの値として読む必要がある |
| 探索範囲への依存 | 選ばれた点は範囲の端ではない | 範囲を変えたときの選択は未確認。最良の β が格子の端にある候補が 4 つ | — |
| 候補数の十分性 | 候補ごとの最良 S1 の分位：最小 0.0321、10 % 点 0.0427、中央 0.0535（landscape.json）。2 位との差は ≈ 1.1 SE | 候補の密度と S1 の地形の滑らかさの関係、勝者の呪いの大きさ（帰無探索は計画から外された） | 256 点を評価したことだけでは、探索が十分とは言えない。validation の改善は test では見えなかった（handoff 3.2） |

---

## 11. 計画・コード・run の不一致

確認した範囲：REPORT_A §4.2・§10.3・§10.4、REPORT_A_SEARCH §2〜§10、現行コード、旧コード（`legacy/`）、現行 run、旧 run の出力。

| 項目 | 計画・文書 | 現行コード | 保存 run | 一致／不一致 | 影響 |
|---|---|---|---|---|---|
| S1 の定義 | A_SEARCH §2.3・§4.1：外した濃度の個体 RMSE → §10：平均波形の MSE（§10 が優先と明記） | 旧 search_v.py：平均波形の MSE | scores.npz と一致 | §10 とは一致。§4 とは不一致（文書の中で上書き済み） | 文書を読むときの混乱だけ |
| 探索中の Ca の推定 | A_SEARCH §3.4：各候補で Sobol 8 点 → §10：外した | 推定しない | — | §10 と一致 | 選択に Ca は入っていない |
| G0 の下限 | REPORT_A §4.2：[0, 1e3] | 0.001（対数変換のため > 0 が必要） | 0.001 | **不一致**（文書と実装） | 解は上限側にあるので、影響は小さいと考えられる（解釈） |
| β の格子 | A：9 点（〜1e2）。C：10 点（〜1e3） | config どおり | 一致 | 一致（設計上の違い） | A と C で格子が違う |
| Ca の開始点数 | 16（A・final）、8（A_SEARCH §3 の旧案） | 16 | 16 | 一致（旧案は撤回済み） | — |
| リッジの解き方（A） | REPORT_A：拡大系 lstsq と照合し、条件数を記録 | グラム行列で solve。照合も記録もしない | 現行 run には記録が無い | **不一致**（記録の欠落） | 検算では差 7.1e−12。β の表の旧版との相対差は最大 5.5e−6（β の小さい側）で、選ぶ β は同じ |
| 「同程度に良い解の幅」（1.01 倍以内） | REPORT_A §10.3 で報告すると決めていた | 計算しない | 現行 REPORT.md に無い | **不一致** | 保存表から計算できる（A は 16/16、B は 15/16 が 1.01 倍以内。別解は 1.020 倍） |
| 開始点の保存 | REPORT_A §6：推定履歴を保存 | 開始点の列が無い | — | **一部不一致** | 再生成で同一と確認した |
| loss の名称 | REPORT_A §10.3：「二乗誤差の和」 | 最小化は ½ Σ r²。保存列 `loss` は Σ r²/28 800 | — | 名称は不一致、argmin は同じ | 「loss」の値を SSE と読むと 28 800 倍ずれる |
| test の評価回数 | A_SEARCH E6：「最終の 5 seed で 1 回だけ」 | run.py は実行のたびに 10⁻⁷ を評価する | 8 節の時系列のとおり複数回 | **不一致**（回数） | 記録の上では、選択や設定は変えていない |
| 最終の seed 数 | 5 seed のすべてを報告 | config の seed は 1 つ | B は seed 20261109 だけ | 旧 final とは一致。現行 B は 1/5 | B は C の final の一部の再現 |
| 旧探索と現行再学習 | — | 同じ式（グラム行列 + solve、同じ Ca の手順） | B と旧 final_seed20261109 で、開始点ごとの loss の差 ≤ 5.5e−12 | 一致 | — |
| RV の状態行列のランク | handoff 3.3：「ランク 72/100」 | — | 検算：Σ n_c X_cᵀX_c の数値ランクは A 98、B 100 | **CANNOT_VERIFY**（72 がどの行列か特定できない） | 別の行列の値の可能性がある。同じ量としては扱わない |

---

## 12. 人間の評価に向けたまとめ

| 観点 | 現状で分かったこと | 判断に不足すること |
|---|---|---|
| A. 意図した最小化になっているか | wV・Ca とも、REPORT_A §10.3 の損失（個体 × フレームの等重みの二乗誤差）とコードが一致する。保存 loss は再計算と一致した。C の S1 は保存スコアから再現でき、1 点は現行コードで完全に再計算できた | C の実行時のコードの hash（未確認） |
| B. 局所最適化が十分に解けたか | 16 開始点からほぼ同じ点に収束した。全点が ftol で停止した | optimality・射影勾配・njev（未保存）。開始点に G0 > 471 が無い。B のプロファイル（未確認） |
| C. 探索範囲・候補数が十分か | 選ばれた点は範囲の端ではない。2 位との差は ≈ 1.1 SE で、近最適集合は 1 組 | 勝者の呪いの大きさ。範囲を変えたときの頑健さ。validation の改善が test で見えないこと（未確認・未解明） |
| D. 学習目的が予測対象と合っているか | Ca の損失の係数で変わる部分は、10⁻⁵・10⁻⁶ が約 9 割を占める。SSE の 86〜96 % は係数に依らない。S1 は V だけで、Ca を含まない | 研究の予測対象（濃度・履歴をまたいだ V と Ca）に、この重みが合うかは設計判断で、監査では決められない（未確認） |
| E. 学習・選択・評価が分離されているか | 選択と推定は train だけで行う。C は 10⁻⁷ を読み込まない。感度分析は選択を変えていない | 10⁻⁷ は複数回評価されていて、pilot の test を見た後に探索が計画された。独立な外側評価とは言えない |
| F. 推定係数を機構として解釈できるか | θ と G0 は個別に識別されない（A では段階 0 で直接確認）。G0 は境界解。τC は τK の固定と V̂ に条件付いている | B での識別性の確認（プロファイル、ヤコビアンのランク）。観測 V を入れた診断（B では未実施） |

この監査だけで、最適化が適切・十分だと一括して判定はしない。

### 追加で確認が必要な項目（重要度順）

| # | 項目 | 何を判断するためか | 既存 artifact で確認できるか | 再計算・再学習が必要か |
|---|---|---|---|---|
| 1 | 学習の損失の重み（Ca を正規化しない、濃度の重みが n_c に比例、S1 が V だけ）が、研究の予測対象に合っているか | D：目的の妥当性 | 配分は既存の分解で分かる | 判断には計算は不要（設計判断）。重みを変えて比べるなら再学習になる（要承認） |
| 2 | Ca の解での optimality・射影勾配・ヤコビアンの特異値 | B・F：局所解の質と、局所的な識別性 | できない（未保存） | 保存した係数での評価だけで済む（最適化はしない） |
| 3 | B での θ–G0・τC–τK のプロファイル | F：B での識別性。A の結果を流用しないため | できない（段階 0 は A だけ） | 再推定が要る（固定値ごとの最適化。要承認） |
| 4 | seed への依存（B の 1 seed と、C の final の 5 seed） | B・E：現行 B の数値の代表性 | できる（旧 `final_test.csv`、`final_seed*/ca_starts.csv`） | 不要 |
| 5 | B で観測 V を入れた Ca の段の診断 | F：V̂ の誤差が Ca の係数（とくに τC）に与える影響 | できない（A だけ） | 再推定が要る（要承認） |

改善案の実装には進まず、確認を待つ。
