# 段階 3：Ca の読み出し元を分けたモデルの当てはめ（Fig5AB_case_b、evaluation）

- 計画：docs/ca_readout_state_plan.md。モデル：awa_vca/coupled_readout_state.py。比較の相手：保存した main_r3（results/2026-12-04/fig5_coupled_evaluation/153303）。
- 結果フォルダ：results/2026-12-07/ca_readout_state/111833。点 {'r': 3, 'alpha': 0.3, 'input_scale': 0.1}、fold ['1-1', '1-2', '1-3', '1-4', '2-1', '2-2', '2-3', '2-4', '3-1', '3-2', '3-3', '3-4', '4-1', '4-2', '4-3', '4-4', '5-1', '5-2', '5-3', '5-4']、seed [20261221, 20261222, 20261223, 20261224, 20261225]、開始点 4、max_nfev 400、β 0.0001、E = 2.0 × 学習側の V の最大、τ_K 0.4 s。壁時計 146 s（18 プロセス）。
- smoke：False。コードの sha256 は config.json。
