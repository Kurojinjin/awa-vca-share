"""B1 の必須図（REPORT_A §6.3 の 1〜6）。評価に使った全濃度を並べる（良い例だけを選ばない）。

図 1 入力と観測 V・Ca の時間対応　図 2 実測 V と予測 V　図 3 ゲート φ と流入 J　図 4 潜在 Ca と観測フィルタ後の Ca
図 5 実測 Ca と予測 Ca　図 6 split の割当
個体の細線は実測の個体、太線は実測の個体平均（その濃度の個体だけで作る）、黒の破線はモデルの予測（刺激だけから生成。観測 V は使わない）。
"""
import numpy as np
from awa.vca.plotting import setup_plot
from awa.vca import data as D

COL = {"train": "#2a78d6", "test": "#eb6834", "unused": "0.6"}


def _grid(plt, n):
    return plt.subplots(1, n, figsize=(4.2 * n, 3.6), sharey=True)


def _caption(cfg, extra=""):
    r = cfg["reservoir"]
    return (f"Fig1D N2（odr-10p）。seed {r['seed']}、NS = NV = {r['NS']}。予測は刺激だけから生成（観測 V は不使用）。"
            f"尺度 %ΔF/F0、K：1 次 τK = {cfg['obs']['tauK']} s（pilot 用の近似）。{extra}")


def make_all(out, man, V, C, conc, preds, m, cfg):
    plt = setup_plot(); t = D.time_axis(); cs = sorted(set(conc)); n = len(cs)
    sp = {c: man.split[conc == c].iloc[0] for c in cs}; nn = {c: int((conc == c).sum()) for c in cs}

    fig, ax = plt.subplots(3, n, figsize=(4.2 * n, 7.5), sharex=True, sharey="row")
    ax = np.atleast_2d(ax).reshape(3, n)
    for j, c in enumerate(cs):
        ax[0, j].plot(t, D.stimulus(c), color="k"); ax[0, j].set_title(f"10^{c}（{sp[c]}、{nn[c]} 個体）", color=COL[sp[c]], fontsize=9)
        for i, X in ((1, V), (2, C)):
            ax[i, j].plot(t, X[conc == c].mean(0), color=COL[sp[c]]); ax[i, j].axvspan(10, 20, color="y", alpha=.12)
    for i, lab in enumerate(("入力 u（log10 c ＋ 10）", "実測 V の平均 [%]", "実測 Ca の平均 [%]")):
        ax[i, 0].set_ylabel(lab, fontsize=8)
    for a in ax[2]: a.set_xlabel("時刻 [s]（黄色＝名目の刺激 10〜20 s。応答は約 1.2 s 遅れて始まる）", fontsize=7)
    fig.suptitle("図 1 入力と観測の時間対応（フレーム k ↔ 時刻 k·0.05 s）。" + _caption(cfg), fontsize=8); fig.tight_layout(); fig.savefig(f"{out}/figures/fig1_input_timing.png", dpi=100); plt.close(fig)

    for num, ch, X, key in ((2, "V", V, "V"), (5, "Ca", C, "F_Ca")):
        fig, ax = _grid(plt, n); ax = np.atleast_1d(ax)
        for j, c in enumerate(cs):
            a = ax[j]; Xi = X[conc == c]
            a.plot(t, Xi.T, color="0.8", lw=.5); a.plot(t, Xi.mean(0), color=COL[sp[c]], lw=1.6, label="実測の平均")
            a.plot(t, preds[c][key], "k--", lw=1.4, label="予測"); a.axvspan(10, 20, color="y", alpha=.1)
            a.set_title(f"10^{c}（{sp[c]}、{nn[c]} 個体）", color=COL[sp[c]], fontsize=9); a.set_xlabel("時刻 [s]", fontsize=8)
            lo, hi = np.percentile(Xi, [1, 99]); a.set_ylim(min(lo, preds[c][key].min()) - .5, max(hi, preds[c][key].max()) + .5)
        ax[0].set_ylabel(f"{ch} [%ΔF/F0]"); ax[0].legend(fontsize=7)
        fig.suptitle(f"図 {num} 実測 {ch} と予測 {ch}（灰＝個体、色＝個体平均、黒破線＝予測）。" + _caption(cfg), fontsize=8)
        fig.tight_layout(); fig.savefig(f"{out}/figures/fig{num}_{ch}_observed_vs_predicted.png", dpi=100); plt.close(fig)

    fig, ax = plt.subplots(2, n, figsize=(4.2 * n, 6), sharex=True, sharey="row"); ax = np.atleast_2d(ax).reshape(2, n)
    for j, c in enumerate(cs):
        ax[0, j].plot(t, preds[c]["phi"], color="C4"); ax[1, j].plot(t, preds[c]["J"], color="C2")
        ax[0, j].set_title(f"10^{c}（{sp[c]}）", color=COL[sp[c]], fontsize=9); ax[1, j].set_xlabel("時刻 [s]", fontsize=8)
    ax[0, 0].set_ylabel("ゲート φ = sigmoid((V̂ − θ)/σ)", fontsize=8); ax[1, 0].set_ylabel("有効流入 J = G0 φ", fontsize=8)
    ca = m.ca; fig.suptitle(f"図 3 ゲートと流入（θ = {ca['theta']:.3g}、σ = {ca['sigma']:.3g}、G0 = {ca['G0']:.3g}）。" + _caption(cfg), fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/figures/fig3_gate_influx.png", dpi=100); plt.close(fig)

    fig, ax = _grid(plt, n); ax = np.atleast_1d(ax)
    for j, c in enumerate(cs):
        ax[j].plot(t, preds[c]["C"], color="C1", label="潜在 C（基礎状態を含む）"); ax[j].plot(t, preds[c]["y"], color="k", ls=":", label="K 後の y")
        ax[j].set_title(f"10^{c}（{sp[c]}）", color=COL[sp[c]], fontsize=9); ax[j].set_xlabel("時刻 [s]", fontsize=8)
    ax[0].set_ylabel("潜在 Ca（任意単位、非負）"); ax[0].legend(fontsize=7)
    fig.suptitle(f"図 4 潜在 Ca と観測フィルタ後（τC = {ca['tauC']:.3g} s、C_rest = {m.rest()['C']:.3g}。予測の蛍光は y − y_rest）。" + _caption(cfg), fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/figures/fig4_latent_ca.png", dpi=100); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 2.8))
    for j, c in enumerate(cs):
        ids = np.flatnonzero(conc == c)
        ax.scatter(np.arange(len(ids)), np.full(len(ids), j), color=COL[sp[c]], s=40, marker="s")
        ax.text(len(ids) + .5, j, f"{sp[c]}（{len(ids)}）", va="center", fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels([f"10^{c}" for c in cs]); ax.set_xlabel("その濃度の中の列番号（recording_id は split_manifest.csv）")
    ax.set_xlim(-1, 22); ax.set_title(f"図 6 split の割当（validation は train の中で濃度を 1 つずつ外す）。{cfg['run_mode']}", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/figures/fig6_split.png", dpi=100); plt.close(fig)
