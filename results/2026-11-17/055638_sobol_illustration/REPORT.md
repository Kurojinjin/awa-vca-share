# 探索の点の配置の図（説明用）

- 実行：`/data/opt/conda_envs/awa_vca_tpe/bin/python sobol_illustration.py`（2026-11-17 05:56、終了コード 0）。評価・選択はしていない。
- 図：search_points.png / .pdf。current S128 rep1（α・input_scale）と current T128 rep1（4 次元のうち α_S・input_scale への射影）。
- 照合：作り直した Sobol の 1,024 点が、探索の記録（evaluations.jsonl の z）と完全に一致した。
- 内容：
  - 各パラメータは 下限 ×（上限 ÷ 下限）^z、z ∈ [0, 1) の連続値（対数で一様）。
  - Sobol（scramble）の 128 点と 1,024 点。比較として一様乱数 128 点（seed 0）。
  - 同じ stream の TPE の提案（129〜1,024 番）。
- 見えること：
  - Sobol は、対数の軸の上で隙間と重なりが少なく、全体を埋める。乱数では塊と空白ができる。
  - TPE の提案は、得点の良い領域に集中する。S128 では α 0.05 前後・input_scale 0.3〜0.7、T128 では α_S 0.1 前後・input_scale 0.1 前後。
