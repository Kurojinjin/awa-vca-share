<!-- 初版（2026-11-11、骨格の承認前）。履歴として保存。現行は docs/fig5_gain_plan.md -->
# Fig5 へのパネル共通の観測ゲインの較正の計画（2026-11-11、未承認）

較正・評価はまだ実行しない。前段（無調整）は `results/2026-11-11/000301_fig5_n2_transfer/`、その計画は `docs/fig5_transfer_plan.md`。

## 1. 目的と問い

- 内部モデルを変えずに、観測の振幅の尺度だけを合わせる。それで説明できる範囲と、合わせても残る形の誤差を分ける。
- 問いは次の 3 つ。
  1. Fig5 の train3 の濃度から決めた 1 つの正の倍率で、held の濃度の MSE はどれだけ下がるか。
  2. 倍率を合わせたあとに残る誤差は、どの局面（early・late・post）にあるか。
  3. 倍率は、外側の fold（どの 3 濃度で決めたか）によってどれだけ違うか。
- 強さの段階は 2（既存データとの間接比較）。言えるのは「整合する／しない」まで。「転移できた」とは言わない。

## 2. モデルとゲイン

**変えないもの**：V の読み出し wV と β、Ca の係数（gated の θ・σ・G0・τC、direct の w と β）、τK、offset（0 のまま）、遅れ（無し）、刺激の符号化。

**観測のモデル**：Fig5 の観測の平均波形 ≈ g_ch · p_ch(t)。p は凍結したモデルの予測、ch は V か Ca である。

- g_V は V̂ に、g_Ca は F̂Ca に掛ける。それぞれ別に推定する。
- g_V で倍した V を、Ca の段の入力には戻さない。Ca の段の入力は、元の V̂ のままにする。

**推定**：外側の fold（held = c）ごと、設定ごとに、次の式で 1 つ決める。

  g = max(0, N / D)
  N = (1/3) Σ_{c' ∈ train3} (1/T_w) Σ_{t ∈ W} p_{c'}(t) · ȳ5_{c'}(t)
  D = (1/3) Σ_{c' ∈ train3} (1/T_w) Σ_{t ∈ W} p_{c'}(t)²

- W は 10–30 s（400 フレーム）、ȳ5_{c'} は Fig5 の濃度 c' の個体の平均波形、p_{c'} は同じ凍結モデル（held = c の fold で学習したもの）の濃度 c' の予測である。
- この g は、目的 J(g) = (1/3) Σ_{c'} (1/T_w) Σ_t (g p_{c'} − ȳ5_{c'})²（濃度を等しく重み付けした平均の SSE）を g ≥ 0 で最小にする、解析解である。
- 濃度の等しい重みは、Fig5 の個体数（18 / 30 / 29 / 19）によらない。
- D = 0 なら「較正できない」と記録し、g は空欄、理由は zero_denominator とする。0 や 1 で埋めない。
- N ≤ 0 なら g = 0 になる（境界解）。理由の列に nonpositive_numerator と記録する。この行は除外せず、評価にもそのまま入れる。
- held の濃度 c の Fig5 の観測は、推定に使わない。

**較正したあとの予測**：held = c では g · p_c(t)。

**同じ fold の予測だけを使う**：
- train3 の予測は、held = c の fold の凍結モデルを train3 の濃度に当てて作る。
- 別の fold（別の LOCO モデル）の held の予測を寄せ集めて g を決めることはしない。

## 3. 対象と件数

- 設定：T100 の 3 探索 × 5 seed と、補助の B1。外側の fold は 4 つ。
- Ca：候補 2（gated、K を通した direct）× 学習の重み 2（個体等重み 030740、濃度等重み 162034）× 16 設定 × 4 fold = 256 個のゲイン。
- V：V̂ は候補・重みによらないので、16 設定 × 4 fold = 64 個のゲイン。
- Fig5 は 4 濃度・96 記録（`data/fig5_recordings.csv`）。10⁻⁷ と濃度 0 は、較正にも評価にも使わない。
- 最良の設定は選ばない。すべて残す。

## 4. 必要な保存済みのものと、作り直す処理

| もの | 所在 | 使い方 |
|---|---|---|
| gated の係数（θ・σ・G0・τC）、direct の β（個体等重み） | `results/2026-11-10/030740_ca_pathway_compare/fits.csv` | 読む（round_trip） |
| 同上（濃度等重み） | `results/2026-11-10/162034_ca_weight_compare/fits.csv` | 読む |
| 濃度等重みの q | 162034 の weights.csv（外側の fold の q_c） | 読む。`ca_weight_compare.concentration_weights` で作り直したものと照合する |
| held の予測波形（Ca 両方の腕、V は 030740） | 162034・030740 の held_predictions.csv | 照合だけに使う |
| V の段の設定 | `results/…/selected.csv`（STRUCTURE）、`configs/search_selected.json`（B1） | `ca_weight_compare.iter_states`、`ca_pathway_compare.readout_fold` で作り直す |
| 保存した MSE | 030740・162034 の fold_metrics.csv、fits.csv の train_mse | 照合 |
| Fig1D と Fig5 の観測 | `data/recordings.csv`（train）、`data/fig5_recordings.csv` | 読む前に hash を照合する |

作り直す処理（学習はしない）：
1. V̂：fold ごとに、train3 で V の読み出しのリッジ（保存した β）を解く。4 濃度の V̂ を作る（train3 の 3 濃度と held）。前段と同じ処理。
2. gated：保存した係数で `model.predict_calcium(V̂_c, 係数, τK)` を 4 濃度に当てる。
3. direct：保存した β で w を解き直し（最適化はしない）、`direct_ca.predict_calcium(xV_c, w, τK)` を 4 濃度に当てる。
   - 個体等重みは `direct_ca.solve`。
   - 濃度等重みは `ca_weight_compare.solve_weighted_ridge` と、その fold の q。
   - どちらも train3 の Fig1D の観測で解く。これは保存解と同じ解を再現する計算で、Fig5 は使わない。

## 5. 照合（外れたら止める）

| 照合 | 件数 | 基準 |
|---|---|---|
| 作り直した held の Ca の予測波形が、held_predictions.csv と一致 | 256 | 最大の相対差 ≤ 1e−9（|差| / max|保存値|） |
| 作り直した train3 の予測から計算した Fig1D の train の MSE が、fits.csv の train_mse と一致（個体等重みは非重み、濃度等重みは weighted の列も） | 256 | 相対 1e−9 |
| 作り直した held の V̂ の v_mse が、030740 の fold_metrics.csv と一致 | 64 | V_CHECK_TOLERANCE = 1e−10 |
| 作り直した held の V̂ の波形が、030740 の held_predictions.csv（kind = V）と一致 | 64 | 最大の相対差 ≤ 1e−9 |
| 前段の無調整の Fig5 の MSE（000301 の transfer_metrics.csv）を、作り直した held の予測から再現 | 320 | 相対 1e−9 |
| 濃度等重みの q が weights.csv と一致 | 4 fold | 差 0 |
| %ΔF/F0 の変換（前段と同じ） | 4 | 差 0 |

- 許容の数値と差の定義を、plan.json に保存する。
- 照合が通らなければ、ゲインの推定に進まない。

## 6. 評価

held の濃度 c の Fig5 の平均波形に対して、無調整（g = 1）と較正後（g）を同じ行に並べる。

- 主：全 600 フレームの MSE。
- 併記：10–30 s の MSE、局面ごと（pre・early・late・post）の MSE。
- 倍率によらない量は、確認として較正の前後で同じ値を出す：10–30 s の Pearson の相関、ピーク時刻、低応答の印（予測）。変わったら実装の誤りとして止める。
- 倍率で変わる量：peak・sustained・post の予測 ÷ 実測の比（前段と同じ未定義の規則）。
- 較正の残差：
  - train3 の各濃度の 10–30 s の MSE（較正の前後）
  - J(g) と J(1)
  - D、N、g、理由
- ゲインの分布：腕 × 候補 × チャネルごとに、外側の fold の間での g の違い（中央値・最小・最大、fold ごとの値）。
- 経路差：direct − gated の MSE の差を、無調整と較正後で並べる（符号は記述だけ）。
- 示し方は前段と同じにする。T100 15 設定の中央値・最小・最大、探索ごとの中央値を出し、B1 は別にする。主の単位は fold である。

## 7. 参照と対照（決めてほしい点 1）

帰無の参照にも、同じ較正を当てる案である。参照は「モデル」と同じ情報（Fig1D の train3 と、Fig5 の train3）だけで作る。

- 観測から決めるゲイン g_obs：Fig1D の train3 の平均波形を p_{c'} の代わりに使い、同じ式で Fig5 の train3 の平均波形に合わせる。
- train3 の参照（interp・nearest・pooled_train3・pooled_train3_individual）に g_obs を掛けて、held の Fig5 と比べる。0 の予測は較正しても 0 のままである。
- パネル差の対照（Fig1D の同濃度の平均）にも g_obs を掛けたものを、別表で記述する。これはモデルには見えない値なので、参照とは呼ばない。

## 8. 保存物

- `results/YYYY-MM-DD/HHMMSS_fig5_gain_calibration/`：
  - plan.json（この計画書の SHA-256、許容と差の定義、開始・終了時刻）、計画書の写し、code_sha256.csv、data_sha256.csv、environment.json
  - check_*.csv（5 節）
  - gains.csv（腕 × 候補 × モデル × 探索 × seed × held × チャネル：N、D、g、理由、J(1)、J(g)）
  - calibration_residuals.csv（同じキー × train3 の濃度：10–30 s の MSE の前後）
  - held_metrics.csv（同じキー：無調整と較正後の MSE（全 600・10–30・局面）、比、相関、ピーク時刻）
  - references_calibrated.csv、panel_control_calibrated.csv（7 節を採る場合）
  - summary_*.csv（分布・ゲインの fold の間の違い・経路差）
  - train3_predictions.npz（作り直した 4 濃度の予測。V̂ と Ca）
  - figures/（濃度ごとに Fig5 の平均 ± SEM、無調整と較正後の予測）、REPORT.md
- スクリプト：`fig5_gain_calibration.py`。純粋な関数（ゲイン、目的）は `awa_vca/waveform_features.py` に足すか、`awa_vca/observation_gain.py` を新しく作る。
- テスト：`tests/test_observation_gain.py`
  - 正の倍率で、相関・ピーク時刻・低応答の印（予測）・半減時間が変わらない
  - 解析解：y = 2p なら g = 2。濃度の等しい重みは個体数によらない
  - N ≤ 0 なら g = 0、D = 0 なら較正できないと記録する
  - 目的 J の最小が解析解と一致する（格子で確かめる）
  - held の観測を使わないこと（held の値を変えても g が変わらない）
- 時間：V̂ の作り直しは前段で約 1 s。Ca の予測の作り直しを含めて、数分以内の見込み。

## 9. 書いてよいこと・書かないこと

- 書いてよい文の形：「1 つの正の倍率を train3 の 3 濃度で合わせると、held の MSE は … から … になった。残る誤差は主に …（局面）にあった。倍率は fold の間で … から … だった」。
- 書かないこと
  - 倍率を、プロモータ・発現量などの機構の量として解釈すること
  - 較正後の MSE を「無調整の転移」の結果と呼ぶこと
  - 「完全未見」「転移できた」
  - 倍率が濃度によらないことの検証とみなすこと。g は 3 濃度の等しい重みでの平均で、濃度ごとの倍率は推定しない
- Fig5 の train3 を較正に使うので、held の濃度の評価は、Fig5 の中でも濃度を外した評価になる。ただし Fig5 は旧リポジトリで記述統計を見ている。

## 10. 決めてほしい点

1. 7 節の、参照とパネル差の対照にも同じ較正を当てる案を採るか（推奨：採る。帰無にも同じ基準を当てるため）。
2. Fig5 の Ca の 10⁻⁹・10⁻⁸ は低応答の印が付いているが、較正の 3 濃度にそのまま入れるか（推奨：入れる。目的は事前に決めた等しい重みで、振幅の小さい濃度は N・D への寄与が小さい）。低応答の濃度が train3 に入る fold を、表で区別して示す。
3. 実装は implementer に渡し、主が差分と照合を確認する形でよいか。
4. 計画を確定する前に、critic を 1 回通すか（規則では、新しい解析の計画の確定時に 1 回）。
