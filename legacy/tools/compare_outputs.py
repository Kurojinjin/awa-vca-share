"""2 つの出力フォルダの数値を照合する（コード整理の回帰チェック用）。

使い方:  python tools/compare_outputs.py <基準の出力フォルダ> <新しい出力フォルダ> [--rtol 1e-9]
- csv：数値の列は相対誤差、文字の列は一致を見る
- json：数値は相対誤差、文字は一致を見る（時刻・所要時間・環境のキーは除く）
- npz：配列ごとに相対誤差
- それ以外（png・xml・txt）は存在だけ確かめる
差があったファイルを並べ、1 つでもあれば終了コード 1。
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

SKIP_KEYS = {"seconds", "finished", "started", "elapsed", "environment", "python", "platform", "hostname", "versions", "time", "date"}
SKIP_FILES = {"environment.json", "command.txt", "runs.csv", "code_sha256.txt"}


def rel(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape:
        return np.inf
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.where(both_nan, 0.0, np.abs(a - b)); s = np.maximum(np.abs(b), 1e-300)
    return float(np.max(np.where(both_nan, 0.0, d / np.maximum(s, 1.0)))) if a.size else 0.0


def cmp_json(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP_KEYS:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: key only in one side")
            else:
                out += cmp_json(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += cmp_json(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        r = rel(a, b)
        if r > ARGS.rtol:
            out.append(f"{path}: {a} vs {b} (rel {r:.2e})")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


def cmp_file(fa, fb):
    ext = os.path.splitext(fa)[1]
    if ext == ".csv":
        A, B = pd.read_csv(fa), pd.read_csv(fb)
        if list(A.columns) != list(B.columns) or len(A) != len(B):
            return [f"shape/columns differ {A.shape} vs {B.shape}"]
        out = []
        for c in A.columns:
            if pd.api.types.is_numeric_dtype(A[c]) and pd.api.types.is_numeric_dtype(B[c]):
                r = rel(A[c], B[c])
                if r > ARGS.rtol:
                    out.append(f"column {c}: max rel {r:.2e}")
            elif not A[c].astype(str).equals(B[c].astype(str)):
                out.append(f"column {c}: text differs")
        return out
    if ext == ".json":
        return cmp_json(json.load(open(fa)), json.load(open(fb)))
    if ext == ".npz":
        A, B = np.load(fa, allow_pickle=False), np.load(fb, allow_pickle=False)
        if set(A.files) != set(B.files):
            return [f"arrays differ {sorted(A.files)} vs {sorted(B.files)}"]
        return [f"{k}: max rel {r:.2e}" for k in A.files if (r := rel(A[k], B[k])) > ARGS.rtol]
    return []


def main():
    files = sorted(os.path.relpath(os.path.join(d, f), ARGS.ref) for d, _, fs in os.walk(ARGS.ref) for f in fs)
    n_bad = 0; n_checked = 0
    for f in files:
        if os.path.basename(f) in SKIP_FILES:
            continue
        fb = os.path.join(ARGS.new, f)
        if not os.path.exists(fb):
            print(f"MISSING  {f}"); n_bad += 1; continue
        diffs = cmp_file(os.path.join(ARGS.ref, f), fb); n_checked += 1
        if diffs:
            n_bad += 1; print(f"DIFF     {f}"); [print("         " + d) for d in diffs[:10]]
    print(f"checked {n_checked} files, {n_bad} with differences (rtol {ARGS.rtol})")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("ref"); p.add_argument("new"); p.add_argument("--rtol", type=float, default=1e-9)
    ARGS = p.parse_args(); main()
