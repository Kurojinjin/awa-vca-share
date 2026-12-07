# 段階 3：Ca の読み出し元を分けたモデルの当てはめ（Fig1D、train_check）

- 計画：docs/ca_readout_state_plan.md。モデル：awa_vca/coupled_readout_state.py。比較の相手：保存した main_r3（results/2026-12-03/coupled_evaluation/231132）。
- 結果フォルダ：results/2026-12-07/ca_readout_state/110825。点 {'r': 3, 'alpha': 0.03, 'input_scale': 0.1}、fold ['1-1', '1-2', '1-3', '1-4']、seed [20261221, 20261222, 20261223, 20261224, 20261225]、開始点 4、max_nfev 400、β 0.0001、E = 2.0 × 学習側の V の最大、τ_K 0.4 s。壁時計 43 s（18 プロセス）。
- smoke：False。コードの sha256 は config.json。

## 学習側の一覧（評価側は計算していない）

| n_jobs | met_new | met_main | met_both | nest_broken | loss_ratio_median | nfev_new_median | nfev_main_median | tau_c_at_bound | nonfinite_evaluations | nonfinite_stops | seconds_median | seconds_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 16 | 16 | 14 | 3 | 0.9963 | 3194 | 1291 | 8 | 0 | 0 | 23.69 | 34.28 |

- nest_broken：新の学習損失が main の学習損失 × (1 + 1e-06) を超えた仕事の数（入れ子の破れ。最適化の結果で、構造の効果とは読めない）。
- tau_c_at_bound：τ_c が範囲の幅の 1 % 以内に張り付いた仕事の数。nfev：全終点の関数評価の合計の中央値。seconds：1 仕事の壁時計。
- 位置づけ：実装・動作の確認（計画 6 節の段 2）。評価側の J・t50・分類は計算していない。新しいモデルの改善の根拠にはしない。仕事ごとの対応は pairs.csv。

## 入れ子の破れの仕事（原因の記録。end_status は第 2 段の開始点ごとの最後の終点の status：0 = max_nfev で打ち切り）

| split_set | outer_fold | seed | fit_loss | fit_loss_main | met | met_main | status | n_met | end_status | nfev_total | nfev_total_main |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 20261222 | 0.394599 | 0.30671 | True | True | 1 | 1 | 0 0 0 1 | 3994 | 799 |
| 1 | 1 | 20261225 | 0.398792 | 0.308029 | True | True | 1 | 1 | 0 0 1 0 | 3678 | 881 |
| 1 | 3 | 20261225 | 0.261268 | 0.206458 | True | False | 1 | 1 | 0 0 1 0 | 3226 | 1875 |

## 入れ子の破れの原因（主が pairs.csv・jobs.csv の start_losses から確認、2026-12-07）

- 3 件とも、main の学習損失より小さい終点が別の開始点にある（例：fold 1-1 seed 20261222 は開始点ごとの損失 0.3064・0.3064・0.3064・0.3946、main 0.3067）。小さい終点は max_nfev で打ち切られて一次最適性を満たさず、代表解の規則（met のうち損失最小）が、met だった唯一の終点（損失の大きい方）を選んだ。
- 新の第 2 段の終点 80 のうち 49 が max_nfev で打ち切り（status 0）。係数 1 つの追加で差分の評価が増え、同じ max_nfev での反復が減ったことと整合する。扱いは変えない（計画 6 節）。
- τ_c の張り付き 8 件はすべて下限（0.1 s）。範囲は変えない（計画 6 節）。
