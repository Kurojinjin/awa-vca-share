# 段階 3：Ca の読み出し元を分けたモデルの当てはめ（Fig5AB_case_b、train_check）

- 計画：docs/ca_readout_state_plan.md。モデル：awa_vca/coupled_readout_state.py。比較の相手：保存した main_r3（results/2026-12-04/fig5_coupled_evaluation/153303）。
- 結果フォルダ：results/2026-12-07/ca_readout_state/110910。点 {'r': 3, 'alpha': 0.3, 'input_scale': 0.1}、fold ['1-1', '1-2', '1-3', '1-4']、seed [20261221, 20261222, 20261223, 20261224, 20261225]、開始点 4、max_nfev 400、β 0.0001、E = 2.0 × 学習側の V の最大、τ_K 0.4 s。壁時計 34 s（18 プロセス）。
- smoke：False。コードの sha256 は config.json。

## 学習側の一覧（評価側は計算していない）

| n_jobs | met_new | met_main | met_both | nest_broken | loss_ratio_median | nfev_new_median | nfev_main_median | tau_c_at_bound | nonfinite_evaluations | nonfinite_stops | seconds_median | seconds_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 16 | 12 | 12 | 2 | 0.9933 | 3092 | 2776 | 5 | 0 | 0 | 22.65 | 32.77 |

- nest_broken：新の学習損失が main の学習損失 × (1 + 1e-06) を超えた仕事の数（入れ子の破れ。最適化の結果で、構造の効果とは読めない）。
- tau_c_at_bound：τ_c が範囲の幅の 1 % 以内に張り付いた仕事の数。nfev：全終点の関数評価の合計の中央値。seconds：1 仕事の壁時計。
- 位置づけ：実装・動作の確認（計画 6 節の段 2）。評価側の J・t50・分類は計算していない。新しいモデルの改善の根拠にはしない。仕事ごとの対応は pairs.csv。

## 入れ子の破れの仕事（原因の記録。end_status は第 2 段の開始点ごとの最後の終点の status：0 = max_nfev で打ち切り）

| split_set | outer_fold | seed | fit_loss | fit_loss_main | met | met_main | status | n_met | end_status | nfev_total | nfev_total_main |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 20261225 | 0.531569 | 0.528462 | True | True | 1 | 3 | 1 1 0 1 | 2432 | 1642 |
| 1 | 3 | 20261221 | 0.521795 | 0.518838 | True | True | 1 | 3 | 1 0 1 1 | 3304 | 1648 |

## 入れ子の破れの原因（主が pairs.csv・jobs.csv の start_losses から確認、2026-12-07）

- fold 1-3 seed 20261221：main より小さい終点（0.5108、main 0.5188）が別の開始点にあるが、一次最適性を満たさず、代表解の規則が met の終点（0.5218）を選んだ。
- fold 1-1 seed 20261225：4 つの終点（0.5316・0.5508・0.5458・0.5508）がどれも main（0.5285）より大きい。局所解か打ち切りで、main の終点に届かなかった。
- 新の第 2 段の終点 80 のうち 36 が max_nfev で打ち切り（status 0）。扱いは変えない（計画 6 節）。
- τ_c の張り付き 5 件はすべて下限（0.1 s）。範囲は変えない（計画 6 節）。
