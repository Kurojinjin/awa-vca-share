"""記録の読み込み。読むのは data/recordings.csv に載った行だけ。V′・Ca′ は %ΔF/F0、(records, 600)。

load：Fig1D・N2 の 64 記録（10⁻⁷ を含む）。記録ごとに刺激前（PRE = フレーム 0〜199）の平均を引く。使う側で 10⁻⁷ を除く。
load_train：train の 48 記録だけ（test の行は読み込み前に除く）。CSV の hash を保管台帳と照合してから読む。
"""
import pandas as pd

from awa_vca.base import data
from awa_vca.base.timebase import PRE

RECORDINGS = "data/recordings.csv"
SOURCE_MANIFEST = "data/source_manifest.csv"


def load() -> tuple:
    """返り値：V′ (64, 600)、Ca′ (64, 600)、log10_c (64,)、recording_id のリスト。"""
    table = data.load_recordings(RECORDINGS)
    table = table[(table.panel == "Fig1D") & (table.genotype == "N2")].sort_values("recording_id")
    if len(table) != 64:
        raise ValueError(f"Fig1D・N2 の記録が 64 でない: {len(table)}")
    voltage, calcium, log10_c = data.load_traces(table)
    v = voltage - voltage[:, PRE].mean(axis=1, keepdims=True)
    ca = calcium - calcium[:, PRE].mean(axis=1, keepdims=True)
    return v, ca, log10_c, table.recording_id.tolist()


def check_source_hashes(recordings: pd.DataFrame) -> pd.DataFrame:
    """読む CSV の SHA-256 が保管台帳と一致するか。返り値：照合の表。"""
    ledger = pd.read_csv(SOURCE_MANIFEST).set_index("path").sha256
    rows = []
    for path in sorted(set(recordings.v_file) | set(recordings.ca_file)):
        digest = data.file_sha256(path)
        if ledger.get(path) != digest:
            raise ValueError(f"{path}: SHA-256 が {SOURCE_MANIFEST} と一致しない")
        rows.append(dict(file=path, sha256=digest))
    return pd.DataFrame(rows)


def load_train() -> tuple:
    """train の 48 記録だけを読む（test の行は読み込み前に除く）。hash を照合してから読む。返り値：voltage (48, 600)、log10_c (48,)"""
    recordings = data.load_recordings(RECORDINGS)
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings)
    voltage, _, log10_c = data.load_traces(recordings)
    return voltage, log10_c
