# 図中の主張と根拠の対応表

略号：
- agg = `results/2026-11-25/record_cv_expansion_aggregate/115611/`
- fig = `results/2026-11-25/record_cv_expansion_figures/140450/`
- sup = `results/2026-11-25/record_cv_expansion_supplement/115746/`
- out = このフォルダ

「区分」は、図 C 欄の枠に対応する。

| 図の場所 | 主張・記述 | 区分 | 根拠 |
|---|---|---|---|
| 上部 | 64 記録（Fig1D、N2）、5 濃度、個体 ID なし | 条件 | `data/recordings.csv`（64 行、animal_id は全行 unknown）、design 2 節 |
| 上部 | 外側 4 fold × 5 セット＝20 fold、20 fold は独立でない | 条件 | `data/record_cv/splits.csv`、design 2 節、expansion 5 節 |
| 上部 | 行列 seed 1 個 | 条件 | expansion 0 節・限界（行列 seed 20261201） |
| 上部 | 全 20 fold で完了、240/240 を採点 | 条件 | agg/fold_status.csv（完了 20）、agg/status_by_fold.csv（採点 240） |
| 上部 | 未見データでの確認ではない（全記録を過去に解析、(1,1) は開封済み） | 条件 | design 2 節、agg/REPORT.md（opened の列） |
| A | B は 128→128 で後段だけを読む | 構成 | design 3 節、config candidates.two_stage（readout「xV のみ」、n_features 128） |
| A | E は共通波形の振幅倍に限られる | 構成（式から） | design 3 節の u_k と E の式：V̂ = Σ w_j u_{k−j}、u = (log₁₀c+10)·ステップ → V̂_c = (log₁₀c+10)·h_k |
| A | A・C・D1・D2 は上流の状態を共有し、w は各モデルで学習 | 構成 | design 3 節、expansion 3 節（共有状態の sha256 の照合） |
| A | 主探索 128 × 35、限定候補 2 × 5、C は G_v 9 点 | 構成 | inner plan 1.2 節（52・55 行）、config sobol・beta_main・beta_d・g_v |
| A | 感度版は未達の有効点を許し、φ も選び直す | 構成 | `awa_vca/record_cv_outer.py`（sensitivity_representative）、agg/REPORT.md |
| B 参照 | A〜D2 は予測 0 より 20/20、E は 17/20 | 観察 | agg/primary_reference_counts.csv（j_out、ref_zero）→ out/reference_counts.csv |
| B 参照 | A〜D2 は学習平均より 18〜20/20、E は 9/20 | 観察 | 同上（ref_train_mean） |
| B 注意 | 学習平均との差の 78〜94% は 10⁻⁹（A：−0.133／−0.165） | 観察 | out/train_mean_contribution_by_concentration.csv（agg/reference_difference_by_concentration.csv の delta_q/5 の fold 平均） |
| B 注意 | 10⁻⁹ で A〜D2 が予測 0 より誤差の大きい fold は 16〜17/20 | 観察 | fig/worse_than_zero_counts.csv |
| B 注意 | 下限が効いたのは 10⁻⁹ の 15/20、ほかの濃度は 0/80 | 観察 | agg/denominators_by_fold.csv（floor_active） |
| B 1〜14 | 各比較の件数（前者／引き分け／後者）と平均差 | 観察 | out/comparison_counts.csv（= fig/paired_summary.csv。agg/primary_common_fold_summary.csv と照合済み） |
| B 5 | 引き分けの 4-1 は、D2 の代表解が S_D1 で予測が D1 と一致 | 観察 | fig/paired_structure_by_fold.csv（4-1 で delta 0）、sup/d_representatives_used.csv（4-1 の D2 は S_D1） |
| C 観察 | 下流構造の追加による一貫した低下は確認されない | 観察（記述） | B の 3〜6：前者が低いのは 12、14、8（引き分け 1）、12。平均差の大きさは 0.003〜0.029 |
| C 観察 | 限定候補では D が A_aux・C_aux より低い fold が多い | 観察 | B の 9〜12：15、15、18、17/20 |
| C 観察 | 探索範囲と採用規則で結果が変わる | 観察 | B の 7・8（20/20）、13・14（7/5/8、9/3/8） |
| C 観察 | 10⁻⁹ は主 6 モデルの J_out の 58〜65%（fold 中央値） | 観察 | out/minus9_share_of_jout.csv（agg/scores_by_fold.csv の q から） |
| C 仮説 | 共通のパラメータでの学習・正則化が、控えめな予測を生んだ可能性 | 未検証の解釈 | 根拠は整合性だけ（学習平均との差が 10⁻⁹ に集中し、そこで学習平均も予測 0 に負ける：agg/scores_by_fold.csv）。予測の振幅は比べていない |
| C 仮説 | 限られた上流候補を、下流の柔軟さが補った可能性 | 未検証の解釈 | B の 9〜12 と 7・8 の組み合わせとの整合だけ。推定法・推定量の数との交絡を分けていない |
| C 仮説 | E の形の制約が成績に関わった可能性 | 未検証の解釈 | 制約は式から決まる。成績（E − 学習平均 9/20）との関係は確かめていない |
| C できない | 構造が一般に不要、機構の同定、Ca 帰還の妥当性 | 限界 | design 1 節（機構との対応は主張しない）。今回は V 単独 |
| C できない | 未知の濃度・個体への汎化 | 限界 | design 1 節・2 節 |
| C できない | 10⁻⁹ が本質的に予測できない | 限界 | 今回の記録・分割での観察で、データの性質の一般化はしない |
| C できない | 目的関数が平坦、同定性が低いという確定判断 | 限界 | 第 1 段の達成率・継続率は数えていない（agg/REPORT.md の訂正注記） |
| C できない | リザバーの一般的な優位 | 限界 | 行列 seed 1 個、入力はステップだけ（expansion の限界） |
| 下部 | 結論の要約の 3 文 | 観察の要約 | 上の C 観察の行 |
| 下部 | 10⁻⁷ の 16 記録は旧リポジトリの test、4.5 Hz 成分は補正していない | 限界 | `data/recordings.csv`（10⁻⁷ は role = test）、CLAUDE.md のデータの節 |
