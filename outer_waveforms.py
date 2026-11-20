"""外側の評価の再現波形と、held 濃度の観測波形を並べる記述用の図（外側の評価の後に作った。選び直し・採用には使わない）。

読むもの：外側の結果フォルダの predictions.npz（480 snapshot × 評価用 seed 5 × 600 フレーム、%ΔF/F0）と outer_mse_seed.csv、
  train の 48 記録（load_train が台帳と照合）。モデルは動かし直さない。
照合：保存した予測と、ここで読んだ held の個体平均から MSE を作り直し、outer_mse_seed.csv の mse_all と一致しなければ止まる
  （観測の読み込みが評価と同じであることの確認。新しい指標ではない）。
出力（新しい結果フォルダ）：
  waveforms.npz：time (600,) [s]、条件・構造・fold ごとの予測の平均・最小・最大（反復 3 × seed 5 の 15 本）と反復ごとの seed 平均、
    held の個体波形 (records, 600)・個体平均、基準の予測（0、train3 の平均波形）
  waveform_data.json（ページ用、同じ数値を 4 桁に丸めたもの）、main_waveforms.png（主比較）、REPORT.md
使い方：python outer_waveforms.py <外側の結果フォルダ>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import outer_evaluation_128 as oe
from awa_vca import data
from awa_vca.output import run_folder
from awa_vca.plot import _pyplot
from structure_search_128 import load_train

STRUCTS = ["S128", "S256", "T128", "T128-both", "T128-tied"]
SERIES = ["current", "wide"]
CONDITIONS = [(m, b) for m in ["sobol", "tpe"] for b in [256, 512]]
HELD_LABEL = ["10⁻⁹", "10⁻⁸", "10⁻⁶", "10⁻⁵"]
HELD_MATHTEXT = ["$10^{-9}$", "$10^{-8}$", "$10^{-6}$", "$10^{-5}$"]   # 図のフォントに上付きの数字が無いので


def load_predictions(outer: str) -> tuple:
    """返り値：keys（[series, search_method, budget, structure, rep, fold] のリスト）、predictions (480, seeds, 600)。"""
    npz = np.load(os.path.join(outer, "predictions.npz"))
    if list(npz["eval_seeds"]) != oe.EVALUATION_SEEDS:
        raise ValueError("評価用 seed が仕様と違う")
    return [json.loads(k) for k in npz["keys"]], npz["predictions"]


def check_mse(outer: str, keys: list, predictions: np.ndarray, observed: dict) -> float:
    """保存した予測と観測の個体平均から作った MSE と、outer_mse_seed.csv の mse_all の最大相対差（1e-12 を超えたら止まる）。"""
    rows = pd.read_csv(os.path.join(outer, "outer_mse_seed.csv"), float_precision="round_trip")
    rows = rows.set_index(["series", "search_method", "budget", "structure", "rep", "fold", "eval_seed"]).mse_all
    worst = 0.0
    for key, waves in zip(keys, predictions):
        mse = np.mean((waves - observed[key[5]][None]) ** 2, axis=1)
        saved = np.array([rows[tuple(key) + (seed,)] for seed in oe.EVALUATION_SEEDS])
        worst = max(worst, float(np.max(np.abs(mse - saved) / saved)))
    if worst > 1e-12:
        raise ValueError(f"MSE が評価の記録と一致しない（最大相対差 {worst}）")
    return worst


def group(keys: list, predictions: np.ndarray, series: str, method: str, budget: int, structure: str, fold: int) -> np.ndarray:
    """1 条件・構造・fold の予測 (reps, seeds, 600)（反復の番号順）。"""
    picked = sorted((k[4], i) for i, k in enumerate(keys) if k[:4] == [series, method, budget, structure] and k[5] == fold)
    if [r for r, _ in picked] != list(range(1, oe.N_REPS + 1)):
        raise ValueError(f"反復がそろわない: {series} {method} {budget} {structure} fold {fold}")
    return predictions[[i for _, i in picked]]


def summarize(keys: list, predictions: np.ndarray) -> dict:
    """配列の shape：(series 2, conditions 4, structures 5, folds 4, 600)、rep は (…, reps 3, 600)。"""
    shape = (len(SERIES), len(CONDITIONS), len(STRUCTS), len(oe.FOLDS))
    out = {name: np.zeros(shape + (600,)) for name in ["mean", "lo", "hi"]}
    out["rep"] = np.zeros(shape + (oe.N_REPS, 600))
    for a, s in enumerate(SERIES):
        for b, (m, budget) in enumerate(CONDITIONS):
            for c, st in enumerate(STRUCTS):
                for d, k in enumerate(oe.FOLDS):
                    waves = group(keys, predictions, s, m, budget, st, k)
                    flat = waves.reshape(-1, 600)
                    out["mean"][a, b, c, d], out["lo"][a, b, c, d], out["hi"][a, b, c, d] = flat.mean(0), flat.min(0), flat.max(0)
                    out["rep"][a, b, c, d] = waves.mean(1)
    return out


def plot_main(path: str, t: np.ndarray, waves: dict, individuals: dict, observed: dict, baselines: dict) -> None:
    plt = _pyplot()
    b = CONDITIONS.index(("tpe", 512))
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4"]
    fig, axes = plt.subplots(len(oe.FOLDS), len(SERIES), figsize=(12, 13), sharex=True)
    for a, s in enumerate(SERIES):
        for d, k in enumerate(oe.FOLDS):
            ax = axes[d, a]
            ax.axvspan(data.STIM_FIRST / data.FS, (data.STIM_LAST + 1) / data.FS, color="0.92", zorder=0)
            for wave in individuals[k]:
                ax.plot(t, wave, color="0.55", lw=0.6, alpha=0.35)
            ax.plot(t, observed[k], color="black", lw=2, label="観測（held の個体平均）")
            ax.plot(t, baselines["train3_mean"][k], color="0.4", lw=1.2, ls=":", label="train3 の平均波形")
            ax.axhline(0, color="0.4", lw=0.8, ls="--")
            for c, st in enumerate(STRUCTS):
                ax.fill_between(t, waves["lo"][a, b, c, d], waves["hi"][a, b, c, d], color=colors[c], alpha=0.12, lw=0)
                ax.plot(t, waves["mean"][a, b, c, d], color=colors[c], lw=1.3, label=st)
            ax.set_title(f"{s}・fold {k}（held {HELD_MATHTEXT[k]}）", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("時刻 [s]")
    for ax in axes[:, 0]:
        ax.set_ylabel("V [%ΔF/F0]")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("再現波形と観測（主比較 Sobol+TPE・512。線は反復 3 × seed 5 の平均、帯は最小〜最大。灰色の細線は held の個体）", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def page_data(t: np.ndarray, waves: dict, individuals: dict, observed: dict, baselines: dict) -> dict:
    r = lambda x: np.round(x, 4).tolist()
    return dict(time=r(t), stim=[data.STIM_FIRST / data.FS, (data.STIM_LAST + 1) / data.FS], series=SERIES,
                conditions=[f"{m}・{b}" for m, b in CONDITIONS], structures=STRUCTS, held=HELD_LABEL,
                mean=r(waves["mean"]), lo=r(waves["lo"]), hi=r(waves["hi"]), rep=r(waves["rep"]),
                individuals=[r(individuals[k]) for k in oe.FOLDS], observed=[r(observed[k]) for k in oe.FOLDS],
                train3_mean=[r(baselines["train3_mean"][k]) for k in oe.FOLDS])


def main(outer: str) -> None:
    keys, predictions = load_predictions(outer)
    voltage, log10_c = load_train()
    individuals, observed, baselines = {}, {}, {"train3_mean": {}}
    for k in oe.FOLDS:
        voltage3, log10_c3, held = oe.train3_only(voltage, log10_c, k)
        individuals[k] = voltage[log10_c == held]
        observed[k] = individuals[k].mean(0)
        baselines["train3_mean"][k] = oe.train3_mean_wave(voltage3, log10_c3)
    worst = check_mse(outer, keys, predictions, observed)
    waves = summarize(keys, predictions)
    t = data.time_axis()
    with run_folder("outer_waveforms", f"外側の評価の再現波形と held の観測の記述用の図（{outer}）") as folder:
        np.savez(os.path.join(folder, "waveforms.npz"), time=t, mean=waves["mean"], lo=waves["lo"], hi=waves["hi"], rep=waves["rep"],
                 observed=np.stack([observed[k] for k in oe.FOLDS]), train3_mean=np.stack([baselines["train3_mean"][k] for k in oe.FOLDS]),
                 **{f"individuals_fold{k}": individuals[k] for k in oe.FOLDS})
        json.dump(page_data(t, waves, individuals, observed, baselines), open(os.path.join(folder, "waveform_data.json"), "w"))
        plot_main(os.path.join(folder, "main_waveforms.png"), t, waves, individuals, observed, baselines)
        lines = ["# 外側の評価の再現波形（記述用の図）", "",
                 f"- 外側の結果フォルダ：{outer}。予測は保存した predictions.npz をそのまま使い、モデルは動かし直していない。",
                 "- **外側の評価の後に作った記述用の図**。h*・β*・条件の選び直し、構造の採用には使わない。新しい指標は作っていない。",
                 f"- 照合：保存した予測と held の個体平均から作り直した MSE と、outer_mse_seed.csv の mse_all の最大相対差 {worst:.2e}（許容 1e-12）。",
                 "- 線は反復 3 × 評価用 seed 5 の 15 本の平均、帯は 15 本の最小〜最大。平均した波形の MSE は Ē（MSE の平均）と一致しないので、図に MSE は書かない。",
                 "- 灰色の細線は held 濃度の個体波形（記録数：" + "、".join(f"fold {k} {len(individuals[k])}" for k in oe.FOLDS) + "）。黒線はその平均（評価の得点に使った観測）。",
                 "- 時刻は t = フレーム ÷ 20 Hz。刺激はフレーム 200〜399（10〜20 s）。",
                 "- 配列の shape：mean・lo・hi (series 2, 条件 4, 構造 5, fold 4, 600)、rep (…, 反復 3, 600)。条件の順は "
                 + "、".join(f"{m} {b}" for m, b in CONDITIONS) + "。単位は %ΔF/F0。", "",
                 "![主比較](main_waveforms.png)"]
        open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")
        print(folder, worst)


if __name__ == "__main__":
    main(sys.argv[1])
