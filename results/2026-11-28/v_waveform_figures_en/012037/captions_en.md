# Figure captions (English) — waveforms of the 20 outer folds

Source data: `results/2026-11-27/v_waveform_comparison/225718` (CSV files saved by v_waveform_comparison.py). Japanese captions: `results/2026-11-27/v_waveform_comparison/225718/captions_ja.md`.
Model names used in the legends: A, single reservoir; B, two-stage reservoir; C, passive voltage model; D1, voltage-dependent gain; D2, D1 with a recovery state; E, delayed linear input (DL).

## Main figures (waveforms_main_<set>-<fold>_en, 20 figures)

**Observed and predicted V′ responses for one outer fold.**
Top row: models that differ in the upstream representation (A, B and E). Middle row: models that differ in the downstream voltage dynamics (A, C, D1 and D2). Bottom row: reference predictions (training-set mean and zero). The same observed traces are repeated in every row.
The readout weights w were fitted separately for each model, so the rows do not compare responses to a common fixed drive.
Columns show the five stimulus concentrations (10⁻⁹ to 10⁻⁵). Thin grey lines are the individual test recordings of the outer fold, and the thick black line is their mean for each concentration (16 recordings per fold: 2, 4, 4, 2 and 4 at 10⁻⁹, 10⁻⁸, 10⁻⁷, 10⁻⁶ and 10⁻⁵). V′ is the voltage signal (%ΔF/F₀) after subtracting each recording's pre-stimulus mean (0–10 s); no smoothing, notch filtering or component removal was applied. Coloured lines are the frozen out-of-fold predictions, plotted as saved. Background shading marks the pre-stimulus (0–10 s, grey), stimulus (10–20 s, yellow) and post-stimulus (20–30 s, blue) periods; errors were evaluated over 10–30 s. The 10⁻⁹ column has its own, expanded y-axis; the other four columns share one y-axis within the figure. Numbers at the upper left of each panel are the saved normalised errors Q_c = M_c / (d_c^T)², where M_c is the mean squared error over the evaluation window. The vertical bar at the right edge of each panel has height d_c^T, the normalising scale estimated from the training set: open circles mark folds where d_c^T is the response amplitude a_c^T, and filled triangles mark folds where the floor a_floor^T was used. The 20 folds are repeated splits of the same 64 recordings and are not independent replicates. These panels were drawn after all scores had been computed and were not used for model selection or tuning.

## Supplementary figures (waveforms_aux_sens_<set>-<fold>_en, 20 figures)

**Effect of the candidate set and of the selection rule on the predictions.**
Rows 1–2: main versions of A and C versus their auxiliary versions (A_aux, C_aux), in which the upstream parameter points and β were restricted to the same candidate set as D (U_D × B_D). Even with a common candidate set, the estimation method, the number of estimated parameters, the τ_v grid and the computational budget still differ.
Rows 3–4: D1 and D2 under the main selection rule versus the sensitivity versions (D1_sens, D2_sens), which also accept valid points that do not meet the first-order optimality criterion as representative solutions and re-select φ in the inner loop. Where the two versions select the same solution, their lines overlap.
Columns show the five stimulus concentrations (10⁻⁹ to 10⁻⁵). Thin grey lines are the individual test recordings of the outer fold, and the thick black line is their mean for each concentration (16 recordings per fold: 2, 4, 4, 2 and 4 at 10⁻⁹, 10⁻⁸, 10⁻⁷, 10⁻⁶ and 10⁻⁵). V′ is the voltage signal (%ΔF/F₀) after subtracting each recording's pre-stimulus mean (0–10 s); no smoothing, notch filtering or component removal was applied. Coloured lines are the frozen out-of-fold predictions, plotted as saved. Background shading marks the pre-stimulus (0–10 s, grey), stimulus (10–20 s, yellow) and post-stimulus (20–30 s, blue) periods; errors were evaluated over 10–30 s. The 10⁻⁹ column has its own, expanded y-axis; the other four columns share one y-axis within the figure. Numbers at the upper left of each panel are the saved normalised errors Q_c = M_c / (d_c^T)², where M_c is the mean squared error over the evaluation window. The vertical bar at the right edge of each panel has height d_c^T, the normalising scale estimated from the training set: open circles mark folds where d_c^T is the response amplitude a_c^T, and filled triangles mark folds where the floor a_floor^T was used. The 20 folds are repeated splits of the same 64 recordings and are not independent replicates. These panels were drawn after all scores had been computed and were not used for model selection or tuning.

## Overview figure (waveforms_overview_set1_en)

**Observed and predicted V′ responses across the four outer folds of split set 1.**
Rows are the four outer folds of split set 1; across the four folds every one of the 64 recordings appears once as a test recording. Predictions of A, C, D2 and the training-set mean are shown.
Split set 1 was chosen by a fixed rule (the first set), not by scores or appearance. It includes fold 1-1, which was opened earlier for a limited experiment.
Columns show the five stimulus concentrations (10⁻⁹ to 10⁻⁵). Thin grey lines are the individual test recordings of the outer fold, and the thick black line is their mean for each concentration (16 recordings per fold: 2, 4, 4, 2 and 4 at 10⁻⁹, 10⁻⁸, 10⁻⁷, 10⁻⁶ and 10⁻⁵). V′ is the voltage signal (%ΔF/F₀) after subtracting each recording's pre-stimulus mean (0–10 s); no smoothing, notch filtering or component removal was applied. Coloured lines are the frozen out-of-fold predictions, plotted as saved. Background shading marks the pre-stimulus (0–10 s, grey), stimulus (10–20 s, yellow) and post-stimulus (20–30 s, blue) periods; errors were evaluated over 10–30 s. The 10⁻⁹ column has its own, expanded y-axis; the other four columns share one y-axis within the figure. Numbers at the upper left of each panel are the saved normalised errors Q_c = M_c / (d_c^T)², where M_c is the mean squared error over the evaluation window. The vertical bar at the right edge of each panel has height d_c^T, the normalising scale estimated from the training set: open circles mark folds where d_c^T is the response amplitude a_c^T, and filled triangles mark folds where the floor a_floor^T was used. The 20 folds are repeated splits of the same 64 recordings and are not independent replicates. These panels were drawn after all scores had been computed and were not used for model selection or tuning.

## Normalising scale d_c^T (fold × concentration; ▲ = floor a_floor^T used)

| Fold | 10⁻⁹ | 10⁻⁸ | 10⁻⁷ | 10⁻⁶ | 10⁻⁵ |
|---|---|---|---|---|---|
| 1-1 | 0.1506 ▲ | 0.2841 | 0.5322 | 0.6381 | 0.6329 |
| 1-2 | 0.1377 | 0.3375 | 0.5804 | 0.6295 | 0.7416 |
| 1-3 | 0.1447 ▲ | 0.3257 | 0.4123 | 0.6393 | 0.7236 |
| 1-4 | 0.1228 ▲ | 0.3400 | 0.5749 | 0.7220 | 0.6859 |
| 2-1 | 0.1382 ▲ | 0.3294 | 0.6048 | 0.7027 | 0.7321 |
| 2-2 | 0.1490 ▲ | 0.3012 | 0.4043 | 0.6011 | 0.7613 |
| 2-3 | 0.1177 ▲ | 0.3444 | 0.5179 | 0.7127 | 0.6883 |
| 2-4 | 0.1473 | 0.3089 | 0.5763 | 0.6107 | 0.6079 |
| 3-1 | 0.1576 ▲ | 0.3245 | 0.5486 | 0.6393 | 0.7582 |
| 3-2 | 0.1382 ▲ | 0.2748 | 0.5191 | 0.6763 | 0.6383 |
| 3-3 | 0.1454 ▲ | 0.3223 | 0.5077 | 0.6506 | 0.6898 |
| 3-4 | 0.1551 | 0.3604 | 0.5260 | 0.6596 | 0.7073 |
| 4-1 | 0.1551 | 0.2744 | 0.5336 | 0.5861 | 0.6791 |
| 4-2 | 0.1438 ▲ | 0.3682 | 0.5742 | 0.6872 | 0.7257 |
| 4-3 | 0.1340 ▲ | 0.3228 | 0.4840 | 0.6295 | 0.6685 |
| 4-4 | 0.1244 ▲ | 0.3135 | 0.5111 | 0.7220 | 0.7147 |
| 5-1 | 0.1607 ▲ | 0.2905 | 0.5693 | 0.7626 | 0.6557 |
| 5-2 | 0.1590 ▲ | 0.3408 | 0.5568 | 0.6011 | 0.7508 |
| 5-3 | 0.1261 | 0.3440 | 0.5198 | 0.6107 | 0.6929 |
| 5-4 | 0.1342 ▲ | 0.3057 | 0.4542 | 0.6506 | 0.6858 |
