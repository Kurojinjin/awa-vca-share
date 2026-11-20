"""Fig3（3 段の連続刺激）の元時系列の監査と記述（読むだけ。モデルは使わない）。

使い方：python fig3_audit.py
対象：data/source/input/Original_Data_csv/Figure3/ の V（paQuasAr3）と Ca（GCaMP）、3 系列。
      系列と段の濃度は旧リポジトリの監査（results/qir_audit/DATASET_MAP_FINAL.md）の転記：
        一定  10⁻⁶ → 10⁻⁶ → 10⁻⁶（流路の切り替えだけ）
        上昇  10⁻⁸ → 10⁻⁷ → 10⁻⁶
        下降  10⁻⁶ → 10⁻⁷ → 10⁻⁸
      記録は 60 s（1200 フレーム、20 Hz）。段の境界は 10・20・30・40 s（名目、弁の切り替えの数値の時刻は論文に無い）。
      比べる相手として、Fig1D の N2 の 10⁻⁶ だけを読む（パネルの間の大きさの比較。10⁻⁷ は読まない）。
確かめること：
  1. ファイル：台帳の hash、xlsx（QIR の原本）と CSV の値の一致、形、NaN・inf
  2. 正規化：どの窓の平均が 1 か（刺激前の 180–199、0–199）
  3. 重複：Fig3 の中で、同じチャネルの列の完全一致・相関 > 0.999
  4. 個体か平均か：刺激前の隣接差の SD
  5. V–Ca の列対応：残差相関（fig5_n2_audit と同じ方法）
  6. 記述：系列ごとの平均波形と、段ごとの特徴（山・水準・時刻）、段の比、刺激後の沈みと戻り。区間は個体の復元抽出
記述の特徴は、後の評価の基準の候補を探すためのもので、確証的な基準ではない（REPORT に明記する）。
配列：CSV は (frames, individuals)。この中では (individuals, frames) に転置して扱う。値は F/F0 で、特徴は基線からの ΔF/F0。
"""
import os

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from awa_vca import output
from awa_vca.data import file_sha256
from awa_vca.plot import _pyplot
from fig5_n2_audit import CSV_DIR, MANIFEST, QIR_DIR, SMOOTH, DUPLICATE_R, read_csv, read_xlsx_first_sheet

FS = 20
N_FRAMES = 1200
SEQUENCES = {"constant": "10-6_-6_-6", "increasing": "10-8_-7_-6", "decreasing": "10-6_-7_-8"}
STEP_LEVELS = {"constant": ["10⁻⁶", "10⁻⁶", "10⁻⁶"], "increasing": ["10⁻⁸", "10⁻⁷", "10⁻⁶"], "decreasing": ["10⁻⁶", "10⁻⁷", "10⁻⁸"]}
CHANNELS = {"V": "paQuasAr3", "Ca": "GCaMP"}
BASELINE = (0, 200)                       # 0–10 s
STEPS = [(200, 400), (400, 600), (600, 800)]   # 10–20、20–30、30–40 s
PLATEAU_LAST = 100                        # 段の最後の 5 s を水準とする
POST = (800, 1200)                        # 40–60 s
RECOVERY = (1100, 1200)                   # 55–60 s
N_BOOT = 2000
SEED = 20261116


def fig3_path(channel: str, sequence: str) -> str:
    return f"{CSV_DIR}/Figure3/{channel}_dia{SEQUENCES[sequence]}.csv"


def fig3_xlsx(channel: str, sequence: str) -> str:
    path = f"{QIR_DIR}/Figure3/{channel}_dia{SEQUENCES[sequence]}.xlsx"
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def fig1d_path(channel: str) -> str:
    return f"{CSV_DIR}/Figure1/Figure1D/{channel}_dia10-6.csv"


def load(channel: str, sequence: str) -> np.ndarray:
    """(individuals, 1200)。形が違えば止める。"""
    x = read_csv(fig3_path(channel, sequence))
    if x.shape[1] != N_FRAMES:
        raise ValueError(f"{channel} {sequence}: {x.shape[1]} フレーム")
    return x


def file_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sequence in SEQUENCES:
        for name, channel in CHANNELS.items():
            path = fig3_path(channel, sequence)
            x = load(channel, sequence)
            xl = read_xlsx_first_sheet(fig3_xlsx(channel, sequence))
            rows.append(dict(file=path, sequence=sequence, channel=name, n_columns=x.shape[0], n_frames=x.shape[1],
                             sha256_matches_manifest=file_sha256(path) == manifest.loc[path, "sha256"],
                             xlsx_shape_matches=xl.shape == x.T.shape,
                             xlsx_max_abs_diff=float(np.abs(xl - x.T).max()) if xl.shape == x.T.shape else np.nan,
                             n_nonfinite=int((~np.isfinite(x)).sum()),
                             pre_180_199_mean_min=float(x[:, 180:200].mean(1).min()), pre_180_199_mean_max=float(x[:, 180:200].mean(1).max()),
                             pre_0_199_mean_min=float(x[:, :200].mean(1).min()), pre_0_199_mean_max=float(x[:, :200].mean(1).max()),
                             last_120_mean_min=float(x[:, -120:].mean(1).min()), last_120_mean_max=float(x[:, -120:].mean(1).max())))
    return pd.DataFrame(rows)


def duplicates() -> pd.DataFrame:
    """Fig3 の同じチャネルの全列の組（系列をまたぐ）の、完全一致と相関 > DUPLICATE_R。"""
    rows = []
    for name, channel in CHANNELS.items():
        cols = [(s, i, x) for s in SEQUENCES for i, x in enumerate(load(channel, s))]
        x = np.array([c[2] for c in cols])
        r = np.corrcoef(x)
        for a in range(len(cols)):
            for b in range(a + 1, len(cols)):
                exact = np.array_equal(x[a], x[b])
                if exact or r[a, b] > DUPLICATE_R:
                    rows.append(dict(channel=name, sequence_a=cols[a][0], column_a=cols[a][1], sequence_b=cols[b][0], column_b=cols[b][1],
                                     kind="exact" if exact else f"r>{DUPLICATE_R}", r=float(r[a, b])))
    return pd.DataFrame(rows, columns=["channel", "sequence_a", "column_a", "sequence_b", "column_b", "kind", "r"])


def noise_levels() -> pd.DataFrame:
    rows = []
    for sequence in SEQUENCES:
        for name, channel in CHANNELS.items():
            x = load(channel, sequence)
            sd = np.diff(x[:, :200], axis=1).std(1)
            rows.append(dict(sequence=sequence, channel=name, n=len(x), sd_min=float(sd.min()), sd_median=float(np.median(sd)), sd_max=float(sd.max()),
                             min_over_median=float(sd.min() / np.median(sd)), expected_if_mean=float(1 / np.sqrt(len(x) - 1))))
    return pd.DataFrame(rows)


def pairing(sequence: str) -> dict:
    """V–Ca の列対応：系列の平均を引いた残差を 1 s の SG で平滑化し、同じ列番号どうしの相関を他の組と比べる。"""
    v, ca = load("paQuasAr3", sequence), load("GCaMP", sequence)
    if v.shape != ca.shape:
        raise ValueError(f"{sequence}: V {v.shape} と Ca {ca.shape} の形が違う")
    n = len(v)
    smooth = lambda x: savgol_filter(x - x.mean(0), SMOOTH, 2, axis=1)
    r = np.corrcoef(smooth(v), smooth(ca))[:n, n:]
    diag, off = np.diag(r), r[~np.eye(n, dtype=bool)]
    return dict(sequence=sequence, n=n, r_same_mean=float(diag.mean()), r_other_mean=float(off.mean()),
                frac_same_above_other_median=float(np.mean(diag > np.median(off))),
                top1=float(np.mean(r.argmax(1) == np.arange(n))), top1_chance=1 / n)


def features(mean_trace: np.ndarray) -> dict:
    """平均波形 (frames,) の特徴。基線 = 0–10 s の平均。段 k の山 = 段の中の最大 − 基線、時刻は段の開始から、
    水準 = 段の最後の 5 s の平均 − 基線。刺激後：40–60 s の最小 − 基線（沈み）と時刻、55–60 s の平均 − 基線（戻り）。"""
    y = mean_trace - mean_trace[BASELINE[0]:BASELINE[1]].mean()
    out = {"baseline_max": float(y[BASELINE[0]:BASELINE[1]].max())}   # 刺激前 10 s の最大：最大値で測る山の、雑音による上振れの目安
    for k, (a, b) in enumerate(STEPS, start=1):
        seg = y[a:b]
        out[f"peak{k}"] = float(seg.max())
        out[f"peak{k}_time_s"] = float(seg.argmax() / FS)
        out[f"plateau{k}"] = float(seg[-PLATEAU_LAST:].mean())
    for k in (2, 3):
        out[f"peak{k}_over_peak1"] = out[f"peak{k}"] / out["peak1"]
        out[f"plateau{k}_over_plateau1"] = out[f"plateau{k}"] / out["plateau1"]
    post = y[POST[0]:POST[1]]
    out["post_min"] = float(post.min())
    out["post_min_time_s"] = float(post.argmin() / FS)
    out["recovery_55_60"] = float(y[RECOVERY[0]:RECOVERY[1]].mean())
    return out


def bootstrap_features(x: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """個体の復元抽出で平均波形を作り直し、特徴を計算する（N_BOOT 回）。x: (individuals, frames)。"""
    n = len(x)
    return pd.DataFrame([features(x[rng.integers(0, n, n)].mean(0)) for _ in range(N_BOOT)])


def feature_table(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for sequence in SEQUENCES:
        for name, channel in CHANNELS.items():
            x = load(channel, sequence)
            point = features(x.mean(0))
            boot = bootstrap_features(x, rng)
            for key, value in point.items():
                lo, hi = np.percentile(boot[key], [2.5, 97.5])
                rows.append(dict(sequence=sequence, channel=name, n=len(x), feature=key, value=value, ci_lo=float(lo), ci_hi=float(hi)))
    return pd.DataFrame(rows)


def panel_scale() -> pd.DataFrame:
    """パネルの間の大きさ：Fig1D の 10⁻⁶ と、Fig3 で 1 段目が 10⁻⁶ の系列（一定・下降）の、1 段目の山と水準。"""
    rows = []
    for name, channel in CHANNELS.items():
        d = read_csv(fig1d_path(channel))                     # (individuals, 600)。刺激は同じフレーム 200–399
        y = d.mean(0) - d.mean(0)[BASELINE[0]:BASELINE[1]].mean()
        seg = y[STEPS[0][0]:STEPS[0][1]]
        rows.append(dict(panel="Fig1D 10⁻⁶", channel=name, n=len(d), peak1=float(seg.max()), plateau1=float(seg[-PLATEAU_LAST:].mean())))
        for sequence in ("constant", "decreasing"):
            f = features(load(channel, sequence).mean(0))
            rows.append(dict(panel=f"Fig3 {sequence} 1 段目", channel=name, n=len(load(channel, sequence)), peak1=f["peak1"], plateau1=f["plateau1"]))
    return pd.DataFrame(rows)


def plot_means(folder: str) -> None:
    plt = _pyplot()
    t = np.arange(N_FRAMES) / FS
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for j, sequence in enumerate(SEQUENCES):
        for i, (name, channel) in enumerate(CHANNELS.items()):
            ax = axes[i, j]
            x = load(channel, sequence)
            x = x - x[:, BASELINE[0]:BASELINE[1]].mean(1, keepdims=True)
            for row in x:
                ax.plot(t, row, color="0.8", lw=0.4)
            m, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))
            ax.fill_between(t, m - se, m + se, color="C0" if name == "V" else "C3", alpha=0.3)
            ax.plot(t, m, color="C0" if name == "V" else "C3", lw=1.2)
            for b in (10, 20, 30, 40):
                ax.axvline(b, color="k", lw=0.5, ls="--")
            ax.set_ylim(np.percentile(x, 0.5), np.percentile(x, 99.5))
            levels = " → ".join("10$^{" + s.replace("10", "").replace("⁻", "-").translate(str.maketrans("⁶⁷⁸", "678")) + "}$" for s in STEP_LEVELS[sequence])
            ax.set_title(f"{sequence}（{levels}） {name}  n={len(x)}")
            ax.set_ylabel("ΔF/F0（基線 0–10 s）")
    for ax in axes[-1]:
        ax.set_xlabel("時間（s）")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "fig3_mean_traces.png"), dpi=130)
    plt.close(fig)


def report(files, dups, noise, pairs, feats, scale) -> str:
    f = lambda key, seq, ch: feats[(feats.sequence == seq) & (feats.channel == ch) & (feats.feature == key)].iloc[0]
    fmt = lambda r: f"{r.value:.4g} [{r.ci_lo:.3g}, {r.ci_hi:.3g}]"
    lines = ["# Fig3（3 段の連続刺激）の監査と記述", "",
             "読むだけの監査（モデルは使っていない）。スクリプト：`fig3_audit.py`。系列と段の濃度、段の境界（10・20・30・40 s）は、旧リポジトリの監査の転記。",
             "記述の特徴は、後の評価の基準の候補を探すためのもので、**確証的な基準ではない**。区間は個体の復元抽出（2,000 回）による平均波形の特徴の 95% 区間。", "",
             "## 1. ファイル", "",
             "| 系列 | チャネル | 列 | フレーム | 台帳の hash | xlsx との最大差 | 非有限 | 180–199 の平均 | 0–199 の平均 |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in files.iterrows():
        lines.append(f"| {r.sequence} | {r.channel} | {r.n_columns} | {r.n_frames} | {'一致' if r.sha256_matches_manifest else '不一致'} | "
                     f"{r.xlsx_max_abs_diff:.1e} | {r.n_nonfinite} | {r.pre_180_199_mean_min:.4f}〜{r.pre_180_199_mean_max:.4f} | "
                     f"{r.pre_0_199_mean_min:.4f}〜{r.pre_0_199_mean_max:.4f} |")
    lines += ["", "## 2. 重複・個体か平均か・V–Ca の列対応", "",
              f"- Fig3 の中の、同じチャネルの完全一致または相関 > {DUPLICATE_R} の組：{len(dups)} 件（duplicates.csv）。",
              f"- 刺激前の隣接差の SD の最小 / 中央値：{noise.min_over_median.min():.2f}〜{noise.min_over_median.max():.2f}。"
              f"平均の列なら約 {noise.expected_if_mean.min():.2f}〜{noise.expected_if_mean.max():.2f}（noise_levels.csv）。", "",
              "| 系列 | n | 同じ列の残差相関 | 他の組 | 同じ列 > 他の中央値 | top1 | 偶然 |", "|---|---|---|---|---|---|---|"]
    for _, p in pairs.iterrows():
        lines.append(f"| {p.sequence} | {p.n} | {p.r_same_mean:.3f} | {p.r_other_mean:.3f} | {p.frac_same_above_other_median:.2f} | {p.top1:.2f} | {p.top1_chance:.2f} |")
    lines += ["", "## 3. 段ごとの特徴（平均波形、基線からの ΔF/F0、[95% 区間]）", "", "図：fig3_mean_traces.png。全特徴：features.csv。", ""]
    for seq in SEQUENCES:
        lines += [f"### {seq}（{' → '.join(STEP_LEVELS[seq])}）", "", "| 特徴 | V | Ca |", "|---|---|---|"]
        for key, label in [("baseline_max", "（参考）刺激前 10 s の最大"), ("peak1", "1 段目の山"), ("peak2", "2 段目の山"), ("peak3", "3 段目の山"), ("peak2_over_peak1", "山の比 2/1"),
                           ("peak3_over_peak1", "山の比 3/1"), ("plateau1", "1 段目の水準（最後の 5 s）"), ("plateau2", "2 段目の水準"),
                           ("plateau3", "3 段目の水準"), ("plateau3_over_plateau1", "水準の比 3/1"), ("peak1_time_s", "1 段目の山の時刻（段の開始から s）"),
                           ("post_min", "刺激後の最小（40–60 s）"), ("post_min_time_s", "その時刻（40 s から s）"), ("recovery_55_60", "55–60 s の平均")]:
            lines.append(f"| {label} | {fmt(f(key, seq, 'V'))} | {fmt(f(key, seq, 'Ca'))} |")
        lines.append("")
    lines += ["- 山は段の中の最大で測るので、雑音で上に振れる。刺激前 10 s の最大（同じ測り方を応答の無い区間に当てた値）を目安として並べた。山がこれと同程度の段は、応答の有無を山では判断できない。",
              "- 比は平均波形の特徴どうしの比。分母（1 段目）の区間が 0 に近い場合、比の区間は広く不安定になる。比を使う前に、分母の区間を確かめる。", "",
              "## 4. パネルの間の大きさ（1 段目が 10⁻⁶ のもの）", "", "| パネル | チャネル | n | 1 段目の山 | 1 段目の水準 |", "|---|---|---|---|---|"]
    for _, r in scale.iterrows():
        lines.append(f"| {r.panel} | {r.channel} | {r.n} | {r.peak1:.4g} | {r.plateau1:.4g} |")
    lines += ["", "## 5. 注意", "",
              "- 段の境界は名目の弁の切り替えの時刻で、匂いの到達の遅れ（Fig1D では応答の始まりが 1.15〜1.36 s 遅れる）を含まない。",
              "- 3 系列は別の個体の群。系列の間の比較は、群の違いを含む（旧リポジトリの A2 では、同じ条件のはずの 1 段目が群の間で一致しなかった）。",
              "- プロモータ（odr-10p）は Methods の規則からの導出で、確認していない。",
              "- 旧リポジトリで、このデータの記述・検定（results/a2_step_history）をすでに行っている。この監査は、そこで見た後の記述である。"]
    return "\n".join(lines) + "\n"


def main() -> None:
    manifest = pd.read_csv(MANIFEST).set_index("path")
    rng = np.random.default_rng(SEED)
    with output.run_folder("fig3_audit", "Fig3（3 段の連続刺激）の監査と記述（読むだけ、モデルなし）") as folder:
        files = file_rows(manifest)
        if not files.sha256_matches_manifest.all():
            raise ValueError("台帳の hash と一致しないファイルがある")
        dups, noise = duplicates(), noise_levels()
        pairs = pd.DataFrame([pairing(s) for s in SEQUENCES])
        feats = feature_table(rng)
        scale = panel_scale()
        plot_means(folder)
        for name, table in dict(files=files, duplicates=dups, noise_levels=noise, pairing=pairs, features=feats, panel_scale=scale).items():
            table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
        with open(os.path.join(folder, "REPORT.md"), "w") as fh:
            fh.write(report(files, dups, noise, pairs, feats, scale))
        print(folder)


if __name__ == "__main__":
    main()
