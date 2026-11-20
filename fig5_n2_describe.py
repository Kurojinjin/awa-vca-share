"""Fig1D と Fig5AB の N2 の、濃度別の記述（モデルなし。docs/fig5_transfer_plan.md 4・9・10 節）。

使い方（リポジトリの根から）:  python fig5_n2_describe.py
読むのは対応表に載せた記録だけ：Fig1D の role = train の 48 記録（data/recordings.csv）、Fig5AB の role = transfer の 96 記録
（data/fig5_recordings.csv）、濃度 0 の 19 記録（data/fig5_no_stimulus.csv）。10⁻⁷ は読まない。
作るもの：平均波形と個体ごとの特徴量（濃度ごとのピーク正規化はしない）、パネルの比 Fig5 ÷ Fig1D の bootstrap 区間、
  log 比の濃度間の範囲とその区間（比が一定か濃度依存かの判定はしない）、濃度 0 の基線と自発の山、図、REPORT.md。
bootstrap：パネル × 濃度の中の個体の列を復元抽出する（V と Ca は同じ列を一緒に引く）。2000 回、np.random.default_rng(20261110)、
  百分位の 95 % 区間。Fig1D と Fig5AB は別々に引く（濃度の昇順 → パネルの順に毎回 n 個を引く）。
  仮定：列は互いに独立な個体で、パネルどうしも独立。個体 ID・記録日は配布物に無く、重複や記録日のまとまりは考えない。
  時間方向の相関は、波形ごと引くので保たれる。Fig1D の n = 8 の濃度（10⁻⁹・10⁻⁶）の区間は目安。
  引き直しの中で比が未定義になった割合が 5 % を超えたら、区間を出さず「不安定」とする。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json
import shutil
from datetime import datetime
import sys
from collections import Counter

import numpy as np
import pandas as pd
import scipy

from awa_vca import data, output, plot
from awa_vca import waveform_features as wf
from awa_vca.data import file_sha256
from run import check_source_hashes

PLAN = "docs/fig5_transfer_plan.md"
FIG1D_TABLE, FIG5_TABLE, NO_STIMULUS_TABLE = "data/recordings.csv", "data/fig5_recordings.csv", "data/fig5_no_stimulus.csv"
PANELS = ("Fig1D", "Fig5AB")
CHANNELS = ("voltage", "calcium")
CONCENTRATIONS = (-9.0, -8.0, -6.0, -5.0)
N_BOOT, BOOT_SEED, CI_PERCENT, UNSTABLE_FRACTION = 2000, 20261110, (2.5, 97.5), 0.05
RATIO_QUANTITIES = ("peak", "sustained", "auc", "post")
INDIVIDUAL_FEATURES = ("peak", "sustained", "auc", "post", "peak_time", "sustain_ratio", "half_time", "baseline_mean", "baseline_slope", "baseline_sd")
UNDEFINABLE = ("peak_time", "sustain_ratio", "half_time")
SPONTANEOUS_WINDOW = (10, 20)
SMALL_N = 8
PANEL_COLOR = {"Fig1D": "#2a78d6", "Fig5AB": "#d62728"}
CODE_FILES = ["fig5_n2_describe.py", "awa_vca/waveform_features.py", "awa_vca/data.py", "awa_vca/evaluate.py", "awa_vca/plot.py",
              "data/build_fig5_recordings.py", "tests/test_fig5_transfer.py", PLAN, FIG1D_TABLE, FIG5_TABLE, NO_STIMULUS_TABLE]


# ---------------------------------------------------------------- 入力と記録
def load_panel(recordings: pd.DataFrame) -> dict:
    """対応表の行の順に、観測を返す。voltage・calcium (recordings, T) %ΔF/F0、log10_c (recordings,)、recording_id (recordings,)。"""
    voltage, calcium, log10_c = data.load_traces(recordings)
    return dict(voltage=voltage, calcium=calcium, log10_c=log10_c, recording_id=recordings.recording_id.to_numpy())


def load_inputs() -> tuple:
    """Fig1D（role = train）と Fig5AB（role = transfer）の対応表と観測を読み、台帳の hash を照合する。

    返り値：対応表 {panel}、観測 {panel}（load_panel の形）、hash の表。濃度の集合が CONCENTRATIONS と違えば止める（10⁻⁷ が混ざらないことの確認）。
    """
    fig1d = data.load_recordings(FIG1D_TABLE)
    tables = {"Fig1D": fig1d[fig1d.role == "train"].reset_index(drop=True), "Fig5AB": data.load_fig5_recordings(FIG5_TABLE, "transfer")}
    for panel, table in tables.items():
        if tuple(sorted(set(table.log10_concentration))) != CONCENTRATIONS:
            raise ValueError(f"{panel}: 濃度の集合が {CONCENTRATIONS} でない")
    hashes = pd.concat([check_source_hashes(t) for t in tables.values()]).drop_duplicates().reset_index(drop=True)
    return tables, {name: load_panel(t) for name, t in tables.items()}, hashes


def load_no_stimulus() -> tuple:
    """濃度 0 の対応表、観測、hash の表。log10_concentration は空欄（data.load_fig5_recordings が確かめる）。"""
    table = data.load_fig5_recordings(NO_STIMULUS_TABLE, "no_stimulus")
    return table, load_panel(table), check_source_hashes(table)


def traces(panel: dict, channel: str, log10_c: float) -> np.ndarray:
    """濃度 log10_c の個体の波形 (n, T)。"""
    return panel[channel][panel["log10_c"] == log10_c]


def environment() -> dict:
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    return dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                threads={k: os.environ[k] for k in keys}, command=" ".join(["python"] + sys.argv))


def time_line(started: datetime) -> str:
    """REPORT の末尾に書く、実行の開始・終了時刻（JST）。"""
    ended = datetime.now(output.JST)
    return f"\n実行：開始 {started.strftime('%Y-%m-%d %H:%M:%S')}、終了 {ended.strftime('%Y-%m-%d %H:%M:%S')}（JST、{(ended - started).total_seconds():.0f} s）\n"


def write_provenance(folder: str, hashes: pd.DataFrame, code_files: list) -> str:
    """code_sha256.csv、data_sha256.csv、environment.json、計画書の写しを保存する。返り値：計画書の SHA-256。"""
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in code_files]).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
    hashes.to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    json.dump(environment(), open(os.path.join(folder, "environment.json"), "w"), indent=1, ensure_ascii=False)
    shutil.copy(PLAN, os.path.join(folder, os.path.basename(PLAN)))
    return file_sha256(PLAN)


# ---------------------------------------------------------------- 特徴量の表
def feature_rows(panels: dict) -> tuple:
    """パネル × 濃度 × チャネルの、平均波形の特徴量の表と、個体ごとの特徴量の表。"""
    mean_rows, individual_rows = [], []
    for panel in PANELS:
        for c in CONCENTRATIONS:
            ids = panels[panel]["recording_id"][panels[panel]["log10_c"] == c]
            for channel in CHANNELS:
                x = traces(panels[panel], channel, c)
                key = dict(panel=panel, log10_c=c, channel=channel)
                mean_rows.append(dict(**key, **wf.mean_wave_features(x, channel),
                                      max_10_20=float(wf.window_max(x.mean(0), SPONTANEOUS_WINDOW))))
                for recording_id, row in zip(ids, wf.individual_wave_features(x, channel)):
                    individual_rows.append(dict(**key, recording_id=recording_id, **row))
    return pd.DataFrame(mean_rows), pd.DataFrame(individual_rows)


def quartiles(values: np.ndarray) -> tuple:
    """(中央値, 第 1 四分位, 第 3 四分位)。定義された値が無ければ NaN（個数は n_defined の列に残す）。"""
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return float(median), float(q1), float(q3)


def individual_summary(individual: pd.DataFrame) -> pd.DataFrame:
    """個体の特徴量の、パネル × 濃度 × チャネルごとの中央値・四分位・定義された個数・低応答の数・未定義の理由の内訳。"""
    rows = []
    for (panel, c, channel), g in individual.groupby(["panel", "log10_c", "channel"], sort=False):
        row = dict(panel=panel, log10_c=c, channel=channel, n=len(g), n_low_response=int(g.low_response.sum()))
        for name in INDIVIDUAL_FEATURES:
            values = g[name].to_numpy(float)
            values = values[~np.isnan(values)]
            row[f"{name}_n_defined"] = len(values)
            row[f"{name}_median"], row[f"{name}_q1"], row[f"{name}_q3"] = quartiles(values)
        for name in UNDEFINABLE:
            row[f"{name}_reasons"] = json.dumps(dict(Counter(r for r in g[f"{name}_undefined_reason"] if r)))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- bootstrap
def interval(values: np.ndarray) -> dict:
    """百分位 95 % 区間。NaN（未定義）の割合が UNSTABLE_FRACTION を超えたら区間を出さず「不安定」。割合は常に記録する。"""
    undefined = float(np.mean(np.isnan(values)))
    if undefined > UNSTABLE_FRACTION:
        return dict(ci_lo=float("nan"), ci_hi=float("nan"), ci_status="不安定", undefined_fraction=undefined)
    lo, hi = np.percentile(values[~np.isnan(values)], CI_PERCENT)
    return dict(ci_lo=float(lo), ci_hi=float(hi), ci_status="区間あり", undefined_fraction=undefined)


def bootstrap_ratios(panels: dict, n_boot: int, seed: int) -> dict:
    """比 Fig5 ÷ Fig1D（平均波形の特徴量）の bootstrap 分布 {(c, channel, quantity): (n_boot,)}。未定義の回は NaN。

    各回・各濃度で、パネルごとに個体の列を n 個ずつ復元抽出する（V と Ca は同じ列）。比の分母は Fig1D（低応答なら未定義）。
    """
    rng = np.random.default_rng(seed)
    pool = {(panel, channel, c): traces(panels[panel], channel, c) for panel in PANELS for channel in CHANNELS for c in CONCENTRATIONS}
    out = {(c, channel, q): np.full(n_boot, np.nan) for c in CONCENTRATIONS for channel in CHANNELS for q in RATIO_QUANTITIES}
    for b in range(n_boot):
        for c in CONCENTRATIONS:
            sizes = {panel: len(pool[(panel, CHANNELS[0], c)]) for panel in PANELS}
            draws = {panel: rng.integers(0, sizes[panel], size=sizes[panel]) for panel in PANELS}
            for channel in CHANNELS:
                f = {panel: wf.mean_wave_features(pool[(panel, channel, c)][draws[panel]], channel) for panel in PANELS}
                for q in RATIO_QUANTITIES:
                    out[(c, channel, q)][b] = wf.ratio(f["Fig5AB"][q], f["Fig1D"][q], f["Fig1D"]["low_response"])[0]
    return out


def panel_ratio_table(mean: pd.DataFrame, boot: dict) -> pd.DataFrame:
    """パネルの比 Fig5 ÷ Fig1D（平均波形、点推定と bootstrap 区間）。Fig1D の n = 8 の行には注を付ける。"""
    rows = []
    for c in CONCENTRATIONS:
        for channel in CHANNELS:
            get = lambda panel: mean[(mean.panel == panel) & (mean.log10_c == c) & (mean.channel == channel)].iloc[0]
            f1, f5 = get("Fig1D"), get("Fig5AB")
            for q in RATIO_QUANTITIES:
                value, reason = wf.ratio(f5[q], f1[q], bool(f1.low_response))
                rows.append(dict(log10_c=c, channel=channel, quantity=q, ratio=value, ratio_undefined_reason=reason, **interval(boot[(c, channel, q)]),
                                 n_fig1d=int(f1.n), n_fig5=int(f5.n), note="Fig1D の n = 8：区間は目安" if f1.n <= SMALL_N else ""))
    return pd.DataFrame(rows)


def log_range(ratios: np.ndarray) -> np.ndarray:
    """log 比の濃度間の範囲（最大 − 最小）。ratios (concentrations, ...)。どれかが NaN か 0 以下の列は NaN。"""
    valid = (~np.isnan(ratios) & (ratios > 0)).all(0)
    logs = np.log(np.where(ratios > 0, ratios, 1.0))
    return np.where(valid, logs.max(0) - logs.min(0), np.nan)


def log_ratio_range_table(ratios: pd.DataFrame, boot: dict) -> pd.DataFrame:
    """log 比の濃度間の範囲（最大 − 最小）と、その bootstrap の 95 % 区間。チャネル × 量ごと。

    使う濃度：点推定の比が定義されている（低応答でも 0 以下でもない）濃度。2 未満なら範囲は定義しない（理由を残す）。
    引き直しの中で、使う濃度のどれかの比が未定義か 0 以下の回は NaN とし、その割合が 5 % を超えたら区間を出さず「不安定」。
    比が濃度によらず一定か依存するかの判定は作らない。
    """
    rows = []
    for channel in CHANNELS:
        for q in RATIO_QUANTITIES:
            used = ratios[(ratios.channel == channel) & (ratios.quantity == q) & (ratios.ratio_undefined_reason == "") & (ratios.ratio > 0)]
            row = dict(channel=channel, quantity=q, concentrations=" ".join(f"{c:g}" for c in used.log10_c), n_concentrations=len(used),
                       log_ratio_range=float("nan"), ci_lo=float("nan"), ci_hi=float("nan"), ci_status="", undefined_fraction=float("nan"),
                       undefined_reason="")
            if len(used) < 2:
                rows.append(dict(row, undefined_reason="fewer_than_2_concentrations"))
                continue
            logs = np.log(used.ratio.to_numpy())
            rows.append(dict(row, log_ratio_range=float(logs.max() - logs.min()),
                             **interval(log_range(np.array([boot[(c, channel, q)] for c in used.log10_c])))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 濃度 0
def no_stimulus_rows(panel: dict, recording_ids: np.ndarray) -> pd.DataFrame:
    """濃度 0 の個体ごとの基線の特徴量と、0〜30 s の SD（ddof = 1）、10〜20 s の最大。"""
    rows = []
    for channel in CHANNELS:
        for recording_id, x in zip(recording_ids, panel[channel]):
            rows.append(dict(channel=channel, recording_id=recording_id, baseline_mean=float(wf.baseline_mean(x)),
                             baseline_slope=float(wf.baseline_slope(x)), baseline_sd=float(wf.baseline_sd(x)),
                             sd_0_30=float(x.std(ddof=1)), max_10_20=float(wf.window_max(x, SPONTANEOUS_WINDOW))))
    return pd.DataFrame(rows)


def no_stimulus_summary(panel: dict, individual: pd.DataFrame) -> pd.DataFrame:
    """チャネルごとに、個体の特徴量の中央値・四分位と、平均波形の 10〜20 s の最大（自発の山）、その窓の SEM の時間平均。"""
    rows = []
    for channel in CHANNELS:
        g = individual[individual.channel == channel]
        x = panel[channel]
        row = dict(channel=channel, n=len(g), mean_max_10_20=float(wf.window_max(x.mean(0), SPONTANEOUS_WINDOW)),
                   mean_sem_10_20=wf.mean_sem(x, SPONTANEOUS_WINDOW))
        for name in ("baseline_mean", "baseline_slope", "baseline_sd", "sd_0_30", "max_10_20"):
            row[f"{name}_median"], row[f"{name}_q1"], row[f"{name}_q3"] = quartiles(g[name].to_numpy(float))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 図
def plot_mean_sem(path: str, panels: dict, channel: str) -> None:
    """濃度ごとに、両パネルの平均 ± SEM を同じ軸に重ねる（正規化しない）。"""
    plt = plot._pyplot()
    t = data.time_axis()
    fig, axes = plt.subplots(1, len(CONCENTRATIONS), figsize=(3.6 * len(CONCENTRATIONS), 3.3), sharex=True)
    for ax, c in zip(axes, CONCENTRATIONS):
        for panel in PANELS:
            x = traces(panels[panel], channel, c)
            m, s = x.mean(0), wf.sem_over_time(x)
            ax.fill_between(t, m - s, m + s, color=PANEL_COLOR[panel], alpha=0.25, lw=0)
            ax.plot(t, m, color=PANEL_COLOR[panel], lw=1.3, label=f"{panel}（n = {len(x)}）")
        ax.axvspan(10, 20, color="y", alpha=0.1, lw=0)
        ax.set_title(f"10^{c:g}")
        ax.set_xlabel("時刻 [s]")
        ax.legend(fontsize=7)
    axes[0].set_ylabel(f"{channel} %ΔF/F0（平均 ± SEM）")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_no_stimulus(path: str, panel: dict) -> None:
    """濃度 0：個体（灰）と平均 ± SEM。"""
    plt = plot._pyplot()
    t = data.time_axis()
    fig, axes = plt.subplots(1, len(CHANNELS), figsize=(4.5 * len(CHANNELS), 3.3), sharex=True)
    for ax, channel in zip(axes, CHANNELS):
        x = panel[channel]
        m, s = x.mean(0), wf.sem_over_time(x)
        ax.plot(t, x.T, color="0.8", lw=0.4)
        ax.fill_between(t, m - s, m + s, color="k", alpha=0.25, lw=0)
        ax.plot(t, m, color="k", lw=1.3)
        ax.axvspan(10, 20, color="y", alpha=0.1, lw=0)
        ax.set_title(f"濃度 0 の {channel}（n = {len(x)}）")
        ax.set_xlabel("時刻 [s]")
        ax.set_ylabel("%ΔF/F0")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- REPORT
def fmt(value, reason: str = "") -> str:
    """表の 1 マス。未定義は「—（理由）」。"""
    if isinstance(value, float) and np.isnan(value):
        return f"—（{reason}）" if reason else "—"
    return f"{value:.3g}" if isinstance(value, (float, np.floating)) else str(value)


def markdown_table(header: list, rows: list) -> list:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def report_text(plan_sha: str, mean: pd.DataFrame, summary: pd.DataFrame, ratios: pd.DataFrame, log_range_table: pd.DataFrame,
                no_stim: pd.DataFrame) -> str:
    lines = ["# Fig1D と Fig5AB の N2：濃度別の記述（モデルなし）", "",
             f"スクリプト：`fig5_n2_describe.py`。計画：`{PLAN}`（SHA-256 {plan_sha[:12]}…、写しを同じフォルダに保存）。", "",
             "## 1. 条件", "",
             "- 読んだ記録：Fig1D の role = train の 48 記録、Fig5AB の role = transfer の 96 記録、濃度 0 の 19 記録。10⁻⁷ は読んでいない。",
             "- 単位：%ΔF/F0 = (F/F0 − 1)·100。濃度ごとのピーク正規化はしていない。",
             "- 窓：peak（V 10〜14 s、Ca 10〜20 s の最大）、sustained 14〜20 s、auc 10〜20 s、post 20〜30 s、基線 0.5〜9.5 s、傾き 0〜10 s。",
             "- 低応答の印は、特徴量を安定に記述できるかを決める操作上の規則であり、応答の有無の判定ではない。平均波形はピークが窓内の SEM（フレームごとの個体間 SD / √n）の時間平均の 3 倍未満、"
             "個体はピークがその個体の 0.5〜9.5 s の SD の 3 倍未満のとき。低応答ではピーク時刻・持続・半減時間・比を未定義にする（peak・sustained・auc・post の値は記録する）。"
             "ピークは窓内の最大なので、雑音で正に偏る。",
             "- 半減時間：基準 = 19〜20 s の平均（基線 0）。20 s 以降で、基準の半分以下に 1 s（20 フレーム）続けてとどまる最初の時刻 − 20 s。580 フレームまでに条件を満たす開始が無ければ、継続条件付きの半減を、刺激終了後 9.0 s までの開始時点で確認できず（理由 not_confirmed_by_9s。生理的な半減時間の下限を確定したという意味ではない）。",
             f"- bootstrap：パネル × 濃度の中の個体の列を復元抽出（V と Ca は同じ列）、{N_BOOT} 回、`np.random.default_rng({BOOT_SEED})`、百分位 95 % 区間、パネルは別々に引く。"
             f"未定義の割合が {UNSTABLE_FRACTION:.0%} を超えたら区間を出さず「不安定」。",
             "- 仮定：列は互いに独立な個体、パネルも独立。個体 ID・記録日は配布物に無い。Fig1D の n = 8（10⁻⁹・10⁻⁶）の区間は目安。",
             "- Fig1D の 4.5 Hz の成分は補正も除外もしていない。", "",
             "## 2. 平均波形の特徴量", ""]
    rows = [[r.panel, f"{r.log10_c:g}", r.channel, str(int(r.n)), fmt(r.peak), fmt(r.sustained), fmt(r.auc), fmt(r.post), fmt(r.noise),
             "低応答の印" if r.low_response else "", fmt(r.peak_time, r.peak_time_undefined_reason), fmt(r.sustain_ratio, r.sustain_ratio_undefined_reason),
             fmt(r.half_time, r.half_time_undefined_reason)] for r in mean.itertuples()]
    lines += markdown_table(["パネル", "log10 c", "チャネル", "n", "peak", "sustained", "auc", "post", "SEM（窓の時間平均）", "低応答", "ピーク時刻 [s]", "持続", "半減時間 [s]"], rows)
    lines += ["", "## 3. 個体ごとの特徴量（中央値、[第 1, 第 3 四分位]）", ""]
    rows = []
    for r in summary.itertuples():
        cell = lambda name: f"{fmt(getattr(r, name + '_median'))} [{fmt(getattr(r, name + '_q1'))}, {fmt(getattr(r, name + '_q3'))}]（{getattr(r, name + '_n_defined')}）"
        rows.append([r.panel, f"{r.log10_c:g}", r.channel, str(r.n), str(r.n_low_response), cell("peak"), cell("sustained"), cell("post"), cell("half_time")])
    lines += markdown_table(["パネル", "log10 c", "チャネル", "n", "低応答の個体数", "peak（定義された数）", "sustained", "post", "半減時間"], rows)
    lines += ["", "括弧内は、その特徴量が定義された個体の数。", "", "## 4. パネルの比 Fig5 ÷ Fig1D（平均波形、bootstrap 95 % 区間）", ""]
    rows = [[f"{r.log10_c:g}", r.channel, r.quantity, fmt(r.ratio, r.ratio_undefined_reason),
             "—" if r.ci_status != "区間あり" else f"[{fmt(r.ci_lo)}, {fmt(r.ci_hi)}]", f"{r.undefined_fraction:.3f}", r.ci_status, r.note]
            for r in ratios.itertuples()]
    lines += markdown_table(["log10 c", "チャネル", "量", "比", "95 % 区間", "未定義の割合", "区間", "注"], rows)
    lines += ["", "## 5. log 比の濃度間の範囲（最大 − 最小）", ""]
    rows = [[r.channel, r.quantity, r.concentrations, fmt(r.log_ratio_range, r.undefined_reason),
             "—" if r.ci_status != "区間あり" else f"[{fmt(r.ci_lo)}, {fmt(r.ci_hi)}]", fmt(r.undefined_fraction), r.ci_status] for r in log_range_table.itertuples()]
    lines += markdown_table(["チャネル", "量", "使った濃度（比が定義された濃度）", "log 比の範囲", "95 % 区間", "未定義の割合", "区間"], rows)
    lines += ["", "比が濃度によらず一定か、濃度に依存するかは判定していない。区間は目安（個体を独立と仮定）。", "",
              "## 6. 濃度 0（刺激なし）", ""]
    rows = [[r.channel, str(r.n), *[f"{fmt(getattr(r, n + '_median'))} [{fmt(getattr(r, n + '_q1'))}, {fmt(getattr(r, n + '_q3'))}]"
                                    for n in ("baseline_mean", "baseline_slope", "baseline_sd", "sd_0_30")], fmt(r.mean_max_10_20), fmt(r.mean_sem_10_20)]
            for r in no_stim.itertuples()]
    lines += markdown_table(["チャネル", "n", "基線の平均", "傾き [/s]", "0.5〜9.5 s の SD", "0〜30 s の SD", "平均波形の 10〜20 s の最大（自発の山）", "同じ窓の SEM の時間平均"], rows)
    spontaneous = mean[mean.panel == "Fig5AB"]
    lines += ["", "Fig5AB の各濃度の平均波形の 10〜20 s の最大（max_10_20）との並び：", ""]
    rows = [[f"{r.log10_c:g}", r.channel, fmt(r.max_10_20), fmt(r.peak), fmt(r.noise), "低応答の印" if r.low_response else ""] for r in spontaneous.itertuples()]
    lines += markdown_table(["log10 c", "チャネル", "10〜20 s の最大", "peak（窓の最大）", "SEM（窓の時間平均）", "低応答"], rows)
    lines += ["", "## 7. 限定", "",
              "- 列が個体に由来すること、V と Ca の同じ列が同じ個体であることは、配布物からは確定していない。",
              "- 使うのは `Figure5A,B` の元の時系列だけ（原論文の Fig.5B は時点検出、Fig.5C は整列した波形）。",
              "- 比と区間は記述で、検定ではない。Fig1D の 4.5 Hz の成分は補正も除外もしていないので、2 Hz 以上の V–Ca の連動を生理的な根拠にしない。",
              "", "ファイル：features_mean.csv、features_individual.csv、features_individual_summary.csv、panel_ratios.csv、log_ratio_range.csv、"
              "no_stimulus_individual.csv、no_stimulus_summary.csv、figures/、plan.json。"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 実行
def main() -> None:
    with output.run_folder("fig5_n2_describe", "Fig1D と Fig5AB の N2 の濃度別の記述とパネルの比の bootstrap 区間（モデルなし）") as folder:
        build(folder)


def build(folder: str) -> None:
    started = datetime.now(output.JST)
    tables, panels, hashes = load_inputs()
    no_stim_table, no_stim_panel, no_stim_hashes = load_no_stimulus()
    hashes = pd.concat([hashes, no_stim_hashes]).drop_duplicates().reset_index(drop=True)
    tables["no_stimulus"] = no_stim_table
    plan_sha = write_provenance(folder, hashes, CODE_FILES)
    json.dump(dict(plan=PLAN, plan_sha256=plan_sha, started_jst=started.strftime("%Y-%m-%d %H:%M:%S"), tables=dict(Fig1D=FIG1D_TABLE + "（role = train）", Fig5AB=FIG5_TABLE, no_stimulus=NO_STIMULUS_TABLE),
                   n_recordings={k: len(v) for k, v in tables.items()}, concentrations=list(CONCENTRATIONS),
                   bootstrap=dict(n=N_BOOT, seed=BOOT_SEED, generator="numpy.random.default_rng", interval=f"百分位 {CI_PERCENT}",
                                  unit="パネル × 濃度の中の個体の列の復元抽出（V と Ca は同じ列）。パネルは別々に引く",
                                  draw_order="各回、濃度の昇順 → パネル（Fig1D、Fig5AB）の順に n 個を引く",
                                  unstable_rule=f"未定義の割合が {UNSTABLE_FRACTION} を超えたら区間を出さず「不安定」",
                                  assumptions="列は互いに独立な個体、パネルも独立。個体 ID・記録日なし。Fig1D の n = 8 の濃度は目安"),
                   ratio=f"Fig5 ÷ Fig1D（平均波形の特徴量）。分母が低応答か 0 以下なら未定義。量 {list(RATIO_QUANTITIES)}",
                   low_response=f"ピーク < {wf.LOW_RESPONSE_FACTOR} × 雑音（平均波形は SEM の時間平均、個体は刺激前の SD）。ピーク ≤ 0 も低応答",
                   log_ratio_range="比が定義された濃度の log 比の最大 − 最小と bootstrap の百分位区間。比が一定か濃度依存かの判定はしない", test_read=False),
              open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)

    mean, individual = feature_rows(panels)
    summary = individual_summary(individual)
    mean.to_csv(os.path.join(folder, "features_mean.csv"), index=False)
    individual.to_csv(os.path.join(folder, "features_individual.csv"), index=False)
    summary.to_csv(os.path.join(folder, "features_individual_summary.csv"), index=False)

    boot = bootstrap_ratios(panels, N_BOOT, BOOT_SEED)
    ratios = panel_ratio_table(mean, boot)
    log_range_table = log_ratio_range_table(ratios, boot)
    ratios.to_csv(os.path.join(folder, "panel_ratios.csv"), index=False)
    log_range_table.to_csv(os.path.join(folder, "log_ratio_range.csv"), index=False)

    no_stim_individual = no_stimulus_rows(no_stim_panel, no_stim_panel["recording_id"])
    no_stim = no_stimulus_summary(no_stim_panel, no_stim_individual)
    no_stim_individual.to_csv(os.path.join(folder, "no_stimulus_individual.csv"), index=False)
    no_stim.to_csv(os.path.join(folder, "no_stimulus_summary.csv"), index=False)

    os.makedirs(os.path.join(folder, "figures"))
    for channel in CHANNELS:
        plot_mean_sem(os.path.join(folder, "figures", f"mean_sem_{channel}.png"), panels, channel)
    plot_no_stimulus(os.path.join(folder, "figures", "no_stimulus.png"), no_stim_panel)
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write(report_text(plan_sha, mean, summary, ratios, log_range_table, no_stim) + time_line(started))
    print(folder)


if __name__ == "__main__":
    main()
