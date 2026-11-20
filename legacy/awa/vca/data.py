"""Fig1D の N2 の読み込みと manifest。元の CSV は変更しない（読むだけ）。

公開 CSV は前処理済みの個体別時系列（F/F0。V は著者の SSA 褪色補正済み、Ca は補正なし）で、取得時の生データではない。
V と Ca の対応は列番号だけ（個体 ID は無い。統計的な裏付けは output/data_integrity_audit/pairing.csv）。
刺激は名目のフレーム 200〜399（input/input_pattern.json の p2）。応答の始まりは名目から 1.15〜1.36 s 遅れる（results/stimulus_timing）。
"""
import hashlib, json
import numpy as np, pandas as pd
from awa.data import panels as P

PANEL = "Fig1D"
FS = 20
N_FRAMES = 600
STIM_FRAMES = (200, 399)          # 両端を含む
PATTERN = "input/input_pattern.json"


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def stimulus(log10_c, n=N_FRAMES):
    """u[k] = (log10 c + 10) · 1[200 ≤ k ≤ 399]。"""
    u = np.zeros(n); u[STIM_FRAMES[0]:STIM_FRAMES[1] + 1] = P.amplitude(log10_c)
    return u


def time_axis(n=N_FRAMES):
    return np.arange(n) / FS


def pattern_p2():
    return np.asarray(json.load(open(PATTERN))["p2"]["data"], float)


def manifest():
    """1 行 = 1 記録（個体 × 濃度）。"""
    rows = []
    for (g, c), vpath in P.PANELS[PANEL]["groups"].items():
        cpath = P.ca_path(vpath); V, C = P.load(vpath)
        for j in range(len(V)):
            rows.append(dict(
                recording_id=f"{PANEL}_{g}_c{c}_col{j:02d}", panel_id=PANEL, genotype=g, promoter=P.PANELS[PANEL]["promoter"],
                animal_id="unknown", session_id="unknown", log10_concentration=c,
                concentration_unit="diacetyl dilution (10^c)", dt_s=1 / FS, n_frames=V.shape[1],
                stimulus_schedule="on 10.00-20.00 s (frames 200-399, nominal)",
                timing_basis="input_pattern.json p2 and paper Methods; response onset 1.15-1.36 s after nominal (results/stimulus_timing)",
                timing_confidence="nominal_only",
                V_source_file=vpath, V_source_column=j, Ca_source_file=cpath, Ca_source_column=j,
                V_valid_frames="0-599", Ca_valid_frames="0-599",
                pairing_basis="same column index; residual V-Ca correlation (output/data_integrity_audit/pairing.csv)",
                preprocessing_version="public_csv_F_over_F0 (V: authors' SSA bleach correction; Ca: none)",
                data_kind="individual_trace", processing_status="as_published",
                inclusion_status="included", exclusion_reason=""))
    return pd.DataFrame(rows)


def load_traces(man):
    """manifest の行の順に、%ΔF/F0 の V・Ca (N, T) と log10 濃度 (N,) を返す。"""
    from awa.vca.observation import to_percent
    cache, V, C = {}, [], []
    for _, r in man.iterrows():
        if r.V_source_file not in cache:
            cache[r.V_source_file] = P.load(r.V_source_file)
        v, ca = cache[r.V_source_file]
        V.append(v[r.V_source_column]); C.append(ca[r.Ca_source_column])
    return to_percent(np.array(V)), to_percent(np.array(C)), man.log10_concentration.to_numpy(float)
