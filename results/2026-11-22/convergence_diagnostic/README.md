# 2026-11-22 convergence_diagnostic

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 19:22:20 | [192220](192220/) | 収束条件を満たさなかった原因の診断（D1-a・D2-a） | 完了 |

**注記（主、2026-11-22）**
- 192220：時間測定 191127 の上流の点 0・β = 1e-2 の D1-a・D2-a だけの診断。2 件とも元の条件で再現し、cost・nfev・njev・status が記録と一致した。継続の設定（ftol = xtol = None、gtol = 1e-8、x_scale = "jac"、max_nfev 400）は診断用で、正式の規則は変えていない。300 秒の上限の前に 64.7 秒で完了。
- D1-a：元の終点は status 2（ftol）、optimality 2.3e-4。継続でヤコビ行列 15 回の間に optimality は 1.26e-7 まで下がったが、その後は cost が丸めの大きさ（1e-16）でしか動かず、残りの評価は棄却されて max_nfev 400（status 0）で終わった。正式の判定は未収束（status 0）。scipy の trust region の更新で overflow・0 除算の警告が 6 件（残差・状態に非有限値は無し）。
- D2-a：元の終点は status 2、optimality 6.1e-6。継続で 25 評価の後 gtol で停止（status 1）、optimality 9.8e-9。正式の判定でも収束。
- 2 件とも、τ_v・τ_m が下限、κ が上限（D1 は s も上限）に張り付いたまま（scaled 勾配は境界の座標で小さく、optimality は w の座標で決まる）。学習側の予測の変化は max|Δv̂|/A_T で D1 1.8e-5、D2 1.8e-4。
- 再実行について（2026-11-22）：`convergence_diagnostic.py`・`convergence_diagnostic_worker.py` は、旧 `awa_vca/voltage_fit.py`（sha256 ee3cb7a7…、記録の項目 converged と関数 is_converged の旧版）を前提にしている。現行のコード（設計草案 第 5 版、a9f823a0…）では再実行できない。再現に要る旧コードは `docs/history/code_snapshots/2026-11-22_before_acceptance_rule/`（awa_vca_voltage_fit.py ほか、SHA256SUMS つき）に保存してある。スクリプトは変えていない。
