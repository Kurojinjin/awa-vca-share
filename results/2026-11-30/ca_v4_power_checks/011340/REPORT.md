# 段階 0.5（第 4.0 版）full 203639 の保存結果での確かめ（critic の指摘への対応）

- 入力：`results/2026-11-29/ca_prior_sensitivity_v4/203639` の CSV だけ（新しい当てはめ・合成なし。外側評価側の Ca は読まない）。
- 判定の規則は変えない。この確かめは報告と読み方のためで、段階 A を開くかの判定には使わない。

## 1. 偽陽性の偏り（40 組）

| row | candidate | n_sets | n_front_median | n_back_median | mean_delta_positive | front_ge15 | back_ge15 |
|---|---|---|---|---|---|---|---|
| main | direct | 40 | 10 | 10 | 24 | 1 | 0 |
| main | gated | 40 | 11 | 9 | 24 | 0 | 2 |
| main | linear | 40 | 10 | 10 | 20 | 2 | 1 |

## 2. β* が下端の fold とそれ以外での、真の候補が低い割合

| row | truth | fitted | beta_star_low | n_folds | truth_lower_mean |
|---|---|---|---|---|---|
| alternate_truth | direct | gated | False | 13 | 0.881 |
| alternate_truth | direct | gated | True | 7 | 0.871 |
| alternate_truth | direct | linear | False | 13 | 0.927 |
| alternate_truth | direct | linear | True | 7 | 0.964 |
| alternate_truth | gated | direct | False | 13 | 0.769 |
| alternate_truth | gated | direct | True | 7 | 0.779 |
| alternate_truth | gated | linear | False | 13 | 0.431 |
| alternate_truth | gated | linear | True | 7 | 0.486 |
| alternate_truth | linear | direct | False | 13 | 0.812 |
| alternate_truth | linear | direct | True | 7 | 0.707 |
| alternate_truth | linear | gated | False | 13 | 0.623 |
| alternate_truth | linear | gated | True | 7 | 0.6 |
| main | direct | gated | False | 13 | 0.831 |
| main | direct | gated | True | 7 | 0.779 |
| main | direct | linear | False | 13 | 0.938 |
| main | direct | linear | True | 7 | 0.879 |
| main | gated | direct | False | 13 | 0.781 |
| main | gated | direct | True | 7 | 0.814 |
| main | gated | linear | False | 13 | 0.869 |
| main | gated | linear | True | 7 | 0.871 |
| main | linear | direct | False | 13 | 0.785 |
| main | linear | direct | True | 7 | 0.814 |
| main | linear | gated | False | 13 | 0.623 |
| main | linear | gated | True | 7 | 0.657 |
| noise_x0.5 | direct | gated | False | 13 | 0.977 |
| noise_x0.5 | direct | gated | True | 7 | 0.986 |
| noise_x0.5 | direct | linear | False | 13 | 0.996 |
| noise_x0.5 | direct | linear | True | 7 | 1 |
| noise_x0.5 | gated | direct | False | 13 | 0.769 |
| noise_x0.5 | gated | direct | True | 7 | 0.786 |
| noise_x0.5 | gated | linear | False | 13 | 0.938 |
| noise_x0.5 | gated | linear | True | 7 | 0.936 |
| noise_x0.5 | linear | direct | False | 13 | 0.792 |
| noise_x0.5 | linear | direct | True | 7 | 0.786 |
| noise_x0.5 | linear | gated | False | 13 | 0.581 |
| noise_x0.5 | linear | gated | True | 7 | 0.614 |
| noise_x1.5 | direct | gated | False | 13 | 0.646 |
| noise_x1.5 | direct | gated | True | 7 | 0.607 |
| noise_x1.5 | direct | linear | False | 13 | 0.754 |
| noise_x1.5 | direct | linear | True | 7 | 0.743 |
| noise_x1.5 | gated | direct | False | 13 | 0.788 |
| noise_x1.5 | gated | direct | True | 7 | 0.793 |
| noise_x1.5 | gated | linear | False | 13 | 0.735 |
| noise_x1.5 | gated | linear | True | 7 | 0.8 |
| noise_x1.5 | linear | direct | False | 13 | 0.738 |
| noise_x1.5 | linear | direct | True | 7 | 0.821 |
| noise_x1.5 | linear | gated | False | 13 | 0.612 |
| noise_x1.5 | linear | gated | True | 7 | 0.65 |

## 3. J の中央値と比（雑音の行ごと）

| truth | fitted | row | j_truth_median | j_fitted_median | ratio_median |
|---|---|---|---|---|---|
| direct | gated | main | 0.6 | 0.819 | 1.36 |
| direct | gated | noise_x0.5 | 0.155 | 0.462 | 2.98 |
| direct | gated | noise_x1.5 | 1.17 | 1.31 | 1.08 |
| direct | linear | main | 0.6 | 0.989 | 1.6 |
| direct | linear | noise_x0.5 | 0.155 | 0.629 | 3.98 |
| direct | linear | noise_x1.5 | 1.17 | 1.45 | 1.19 |
| gated | direct | main | 1.1 | 1.38 | 1.22 |
| gated | direct | noise_x0.5 | 0.662 | 0.825 | 1.22 |
| gated | direct | noise_x1.5 | 1.55 | 1.86 | 1.17 |
| gated | linear | main | 1.1 | 1.38 | 1.22 |
| gated | linear | noise_x0.5 | 0.662 | 1 | 1.45 |
| gated | linear | noise_x1.5 | 1.55 | 1.78 | 1.12 |
| linear | direct | main | 1.44 | 1.76 | 1.16 |
| linear | direct | noise_x0.5 | 0.52 | 0.628 | 1.16 |
| linear | direct | noise_x1.5 | 2.02 | 2.31 | 1.1 |
| linear | gated | main | 1.44 | 1.48 | 1.01 |
| linear | gated | noise_x0.5 | 0.52 | 0.548 | 1.01 |
| linear | gated | noise_x1.5 | 2.02 | 2.05 | 1.01 |

## 4. 検出力の閾値を変えたとき（0.80 が規則、他は報告だけ）

| row | pair | forward | backward | threshold | has_power |
|---|---|---|---|---|---|
| alternate_truth | direct-linear | 1 | 0.7 | 0.75 | False |
| alternate_truth | direct-linear | 1 | 0.7 | 0.8 | False |
| alternate_truth | direct-linear | 1 | 0.7 | 0.85 | False |
| alternate_truth | direct-gated | 1 | 0.75 | 0.75 | True |
| alternate_truth | direct-gated | 1 | 0.75 | 0.8 | False |
| alternate_truth | direct-gated | 1 | 0.75 | 0.85 | False |
| alternate_truth | linear-gated | 0.15 | 0 | 0.75 | False |
| alternate_truth | linear-gated | 0.15 | 0 | 0.8 | False |
| alternate_truth | linear-gated | 0.15 | 0 | 0.85 | False |
| main | direct-linear | 1 | 0.75 | 0.75 | True |
| main | direct-linear | 1 | 0.75 | 0.8 | False |
| main | direct-linear | 1 | 0.75 | 0.85 | False |
| main | direct-gated | 0.9 | 0.8 | 0.75 | True |
| main | direct-gated | 0.9 | 0.8 | 0.8 | True |
| main | direct-gated | 0.9 | 0.8 | 0.85 | False |
| main | linear-gated | 0.25 | 1 | 0.75 | False |
| main | linear-gated | 0.25 | 1 | 0.8 | False |
| main | linear-gated | 0.25 | 1 | 0.85 | False |
| noise_x0.5 | direct-linear | 1 | 0.65 | 0.75 | False |
| noise_x0.5 | direct-linear | 1 | 0.65 | 0.8 | False |
| noise_x0.5 | direct-linear | 1 | 0.65 | 0.85 | False |
| noise_x0.5 | direct-gated | 1 | 0.7 | 0.75 | False |
| noise_x0.5 | direct-gated | 1 | 0.7 | 0.8 | False |
| noise_x0.5 | direct-gated | 1 | 0.7 | 0.85 | False |
| noise_x0.5 | linear-gated | 0.15 | 1 | 0.75 | False |
| noise_x0.5 | linear-gated | 0.15 | 1 | 0.8 | False |
| noise_x0.5 | linear-gated | 0.15 | 1 | 0.85 | False |
| noise_x1.5 | direct-linear | 0.6 | 0.75 | 0.75 | False |
| noise_x1.5 | direct-linear | 0.6 | 0.75 | 0.8 | False |
| noise_x1.5 | direct-linear | 0.6 | 0.75 | 0.85 | False |
| noise_x1.5 | direct-gated | 0.15 | 0.8 | 0.75 | False |
| noise_x1.5 | direct-gated | 0.15 | 0.8 | 0.8 | False |
| noise_x1.5 | direct-gated | 0.15 | 0.8 | 0.85 | False |
| noise_x1.5 | linear-gated | 0.1 | 0.6 | 0.75 | False |
| noise_x1.5 | linear-gated | 0.1 | 0.6 | 0.8 | False |
| noise_x1.5 | linear-gated | 0.1 | 0.6 | 0.85 | False |

## 読み方（主が書いた。判定は変えない）

- **偽陽性の偏り**：40 組の n_前・n_後 の中央値は 3 候補とも 9〜11 で、平均 ΔJ > 0 の組は 20〜24/40。片側への偏りは見られない（表 1）。
- **真が線形・ゲートつきで、当てたのが直接 Ca の向き**
  - J_直接 / J_真 の中央値は、雑音 × 0.5・× 1・× 1.5 でおよそ 1.10〜1.22 とほぼ変わらない（表 3）。
  - fold ごとの「真の候補が低い」割合は約 0.78 で、雑音の倍率にも fold にもほとんど依らない（fold_win_rates.csv）。
  - β* が格子の下端の 7 fold と、それ以外の 13 fold で、この割合に目立った差は無い（ゲートつきが真で 0.81 と 0.78、表 2）。「β* が下端の fold で直接 Ca が過適合する」という解釈は支持されない。
  - 整合する読み：直接 Ca は線形・ゲートつきの真の予測をほぼ表せる。この向きの差は、主に推定のばらつき（雑音に比例する）から来ていて、雑音の倍率を変えても勝ち負けの割合はあまり動かない。組の検出力（0.65〜0.80）の揺れは、fold の勝率約 0.78 が 15/20 の閾値の近くにあることによると読める。ただし、合成の組を増やして確かめてはいない。
- **真が直接 Ca の向き**
  - 比 J_当てた / J_真 は、雑音 × 0.5 で約 3〜4、× 1 で約 1.4〜1.6、× 1.5 で約 1.1〜1.2 と、雑音とともに 1 に近づく（表 3）。
  - 線形・ゲートつきは直接 Ca の真の予測を表せず、雑音に依らない偏りが残る、という読みと整合する。雑音が大きいと、この偏りが雑音に埋もれる。
- **閾値の感度（報告だけ）**：主の行で、閾値 0.75 なら直接–線形と直接–ゲートつきの 2 対、0.80 なら直接–ゲートつきだけ、0.85 ならどの対も検出力ありにならない（表 4）。
- **確かめられなかった点**
  - critic の「残差に候補の誤差が混ざる」は当たらない。残差は記録 − 学習側の濃度別平均で、候補の予測を含まない。雑音の模型は 3 つの真の候補で共通である。
  - critic の「合成の雑音を外側評価の残差と比べる」は、外側評価側の Ca を読まない規則に当たるので行わない。
  - どの候補も真でない場合（誤指定）の分類の振る舞いは、新しい合成が要る。第 4.0 版の結果を見た後の再設計に当たるので行わず、限界とする。
