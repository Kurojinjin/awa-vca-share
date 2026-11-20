"""V–Ca モデル（固定リザバー ＋ 明示的な Ca 動態）の部品。最初の版は B1（results/reservoir_ca_b1/REPORT_A.md）。

  data          Fig1D の読み込みと manifest（元の CSV は変更しない）
  reservoir     固定リザバー RS → RV（numpy、float64。行列は保存する）
  ca_dynamics   V 依存ゲート → 有効 Ca 流入 → Ca の蓄積・除去
  observation   観測フィルタ K と尺度
  model         forward(stimulus, time, initial_state)。実測の V・Ca を受け取らない
  train         段階 A（V の読み出し、リッジ）・段階 B（Ca の係数、有界の非線形最小二乗）
  evaluate      誤差・特徴量・局面別の残差

B1 に入れていないもの：Ca → V の帰還、時間変動ゲイン、適応、変異体、CICR、上流 → Ca の直接枝、Ca 専用リザバー。
V・C・J は校正済みの mV・μM・pA ではなく、電位様変数・潜在 Ca・有効 Ca 流入率。
import しても何も実行しない。CPU（numpy・scipy）だけで動く。
"""
VERSION = "b1"
