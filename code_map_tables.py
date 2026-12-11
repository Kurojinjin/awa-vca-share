"""コードの依存と、実行フォルダの間の参照を、コードと結果から読み取って docs/current/code_dependencies.md に書く。

手で書く地図（docs/current/code_map.md）と分け、こちらはいつでも作り直せる生成物にする。読むだけで、コードも結果も変えない。

読むもの:
- ルート・analyses/・awa_vca/・data/・figures/・tests/ の .py：import 文（ast）と、文字列に書いた data/・configs/・results/・figures/ のパス
- configs/*.json：中に書いた結果フォルダのパス
- results/YYYY-MM-DD/<検証>/HHMMSS/ の .md・.json・.txt・.csv（3 MB まで）：中に書いた、それより前の実行フォルダのパス
  （本文での言及も含むので、入力とは限らない。2026-11-17 までの移行前の形 HHMMSS_<名前>/ は対象外）

使い方（リポジトリの根から）:
    python code_map_tables.py
"""
import ast
import collections
import pathlib
import re
from datetime import datetime
from zoneinfo import ZoneInfo

OUTPUT = pathlib.Path("docs/current/code_dependencies.md")
CODE_DIRS = ["analyses", "awa_vca", "data", "figures", "tests"]
PATH_IN_STRING = re.compile(r"[\"']((?:data|configs|results|figures)/[^\"'\s）、。]*)")
RUN_PATH = re.compile(r"(20\d\d-\d\d-\d\d)/([A-Za-z0-9_]+)/(\d{6})")
MAX_TEXT_BYTES = 3_000_000


def code_files() -> list[pathlib.Path]:
    """依存を読む .py の一覧（ルート直下と CODE_DIRS の下。空の __init__.py は除く）。"""
    files = sorted(pathlib.Path(".").glob("*.py"))
    for folder in CODE_DIRS:
        files += sorted(p for p in pathlib.Path(folder).rglob("*.py") if "source" not in p.parts and p.name != "__init__.py")
    return files


def module_index(files: list[pathlib.Path]) -> dict[str, str]:
    """import の名前 → ファイルのパス（analyses.coupled_fig1d.search、awa_vca.base.data。ルートの道具は名前だけ）。"""
    index = {}
    for p in files:
        name = ".".join(p.with_suffix("").parts)
        index[name] = str(p)
    return index


def imported_names(tree: ast.AST) -> set[str]:
    """import 文が指す名前（from a import b は a と a.b の両方。b がモジュールの場合に備える）。"""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{a.name}" for a in node.names)
    return names


def read_code(files: list[pathlib.Path]) -> dict[str, dict]:
    """ファイルごとの、import するローカルのファイルと、文字列に書いたパス。"""
    index = module_index(files)
    table = {}
    for p in files:
        source = p.read_text()
        imports = {index[n] for n in imported_names(ast.parse(source, str(p))) if n in index} - {str(p)}
        paths = set(PATH_IN_STRING.findall(source))
        table[str(p)] = dict(imports=sorted(imports), paths=sorted(paths))
    return table


def importers(code: dict[str, dict]) -> dict[str, list[str]]:
    """ファイル → それを import するファイルの一覧。"""
    reverse = collections.defaultdict(list)
    for path, entry in code.items():
        for target in entry["imports"]:
            reverse[target].append(path)
    return reverse


def run_folders() -> list[pathlib.Path]:
    """results/YYYY-MM-DD/<検証>/HHMMSS/ の実行フォルダ（時刻順）。"""
    runs = [p for p in pathlib.Path("results").glob("20*/*/*") if p.is_dir() and re.fullmatch(r"\d{6}", p.name)]
    return sorted(runs, key=run_key)


def run_key(p: pathlib.Path) -> tuple[str, str, str]:
    """実行フォルダの (日付, 時刻, 検証の名前)。並べる順と、前後の比較に使う。"""
    return (p.parts[1], p.parts[3], p.parts[2])


def run_references(run: pathlib.Path) -> set[pathlib.Path]:
    """実行フォルダの中のテキストに書かれた、それより前の実行フォルダ。"""
    found = set()
    for f in run.rglob("*"):
        if f.suffix not in (".md", ".json", ".txt", ".csv") or f.stat().st_size > MAX_TEXT_BYTES:
            continue
        for date, name, time in RUN_PATH.findall(f.read_text(errors="ignore")):
            other = pathlib.Path("results", date, name, time)
            if run_key(other) < run_key(run) and other.is_dir():
                found.add(other)
    return found


def config_references() -> dict[str, list[str]]:
    """configs/*.json → 中に書いた結果フォルダ（実行の単位）。"""
    table = {}
    for p in sorted(pathlib.Path("configs").glob("*.json")):
        refs = sorted({"/".join(m) for m in RUN_PATH.findall(p.read_text())})
        old = sorted(set(re.findall(r"results/20\d\d-\d\d-\d\d/\d{6}_[A-Za-z0-9_]+", p.read_text())))
        if refs or old:
            table[str(p)] = refs + old
    return table


def group_label(runs: list[pathlib.Path]) -> str:
    """同じ検証フォルダの実行の並びを短く書く（4 件以上は件数と最初〜最後）。"""
    times = sorted(r.name for r in runs)
    head = f"{runs[0].parts[1]}/{runs[0].parts[2]}"
    if len(times) <= 3:
        return f"{head}/{'・'.join(times)}"
    return f"{head}/（{len(times)} 実行 {times[0]}〜{times[-1]}）"


def grouped(runs) -> list[str]:
    """実行フォルダの集合を、検証フォルダごとにまとめた表記の一覧。"""
    by_group = collections.defaultdict(list)
    for r in runs:
        by_group[(r.parts[1], r.parts[2])].append(r)
    return [group_label(by_group[k]) for k in sorted(by_group)]


def lineage_rows() -> list[tuple[str, str]]:
    """（実行, 参照する前の実行）の行。同じ検証フォルダで参照先の検証フォルダが同じ実行は 1 行にまとめる。"""
    collapsed = collections.defaultdict(lambda: (list(), set()))
    order = []
    for run in run_folders():
        refs = run_references(run)
        if not refs:
            continue
        key = (run.parts[1], run.parts[2], frozenset((r.parts[1], r.parts[2]) for r in refs))
        if key not in collapsed:
            order.append(key)
        collapsed[key][0].append(run)
        collapsed[key][1].update(refs)
    return [(group_label(collapsed[k][0]), "<br>".join(grouped(collapsed[k][1]))) for k in order]


def cell(items: list[str]) -> str:
    return "<br>".join(items) if items else "—"


def is_script(path: str) -> bool:
    """analyses/ のスクリプトか、ルートの道具（code_map_tables.py）か。"""
    return path.startswith("analyses/") or "/" not in path


def short(path: str) -> str:
    """表に出す短い名前（awa_vca/base/data.py → base/data、analyses/coupled_fig1d/search.py → coupled_fig1d/search.py、ルートの x.py → x.py）。"""
    if path.startswith("awa_vca/"):
        return path.removeprefix("awa_vca/").removesuffix(".py")
    return path.removeprefix("analyses/")


def script_table(code, reverse) -> list[str]:
    """analyses/ のスクリプトと、ルートの道具の表。"""
    lines = ["| スクリプト | import するスクリプト | import する awa_vca | import されるスクリプト | テスト | 文字列に書いたパス |",
             "|---|---|---|---|---|---|"]
    for path in sorted(p for p in code if is_script(p)):
        imports = code[path]["imports"]
        users = reverse.get(path, [])
        lines.append("| " + " | ".join([
            short(path),
            cell([short(i) for i in imports if is_script(i)]),
            ", ".join(short(i) for i in imports if i.startswith("awa_vca/")) or "—",
            cell(sorted(short(u) for u in users if is_script(u))),
            cell(sorted(u.removeprefix("tests/") for u in users if u.startswith("tests/"))),
            cell(code[path]["paths"]),
        ]) + " |")
    return lines


def package_table(code, reverse) -> list[str]:
    """awa_vca/ の表。"""
    lines = ["| モジュール | import するもの | import されるスクリプトの数 | import する analyses のスクリプト | テスト |",
             "|---|---|---|---|---|"]
    for path in sorted(p for p in code if p.startswith("awa_vca/")):
        users = reverse.get(path, [])
        scripts = sorted(short(u) for u in users if is_script(u))
        package_users = sorted(short(u) for u in users if u.startswith("awa_vca/"))
        lines.append("| " + " | ".join([
            short(path),
            ", ".join(short(i) for i in code[path]["imports"]) or "—",
            f"{len(scripts)}（awa_vca 内 {len(package_users)}）",
            ", ".join(scripts) or "—",
            ", ".join(sorted(u.removeprefix("tests/") for u in users if u.startswith("tests/"))) or "—",
        ]) + " |")
    return lines


def build() -> str:
    code = read_code(code_files())
    reverse = importers(code)
    stamp = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d %H:%M")
    lines = [
        "# コードの依存と、実行フォルダの参照（生成物）",
        "",
        f"`python code_map_tables.py` が {stamp}（JST）に書いた。手で直さない。読み方と系列の地図は `docs/current/code_map.md`。",
        "",
        "## 1. analyses/ のスクリプトと、ルートの道具",
        "",
        "「import される」が — のものは末端（ほかのスクリプトの部品になっていない）。",
        "",
        *script_table(code, reverse),
        "",
        "## 2. awa_vca/",
        "",
        *package_table(code, reverse),
        "",
        "## 3. configs が指す結果フォルダ",
        "",
        "| config | 結果フォルダ |",
        "|---|---|",
        *[f"| {k} | {cell(v)} |" for k, v in config_references().items()],
        "",
        "## 4. 実行フォルダの間の参照",
        "",
        "実行フォルダの中のテキスト（REPORT・README・JSON・CSV）に書かれた、それより前の実行フォルダ。"
        "入力として読んだものと、本文で言及しただけのものを区別しない。"
        "コマンドの引数で渡して、どこにも書かなかった入力は出てこない。2026-11-17 までの移行前の形は対象外。",
        "",
        "| 実行 | 参照する前の実行 |",
        "|---|---|",
        *[f"| {run} | {refs} |" for run, refs in lineage_rows()],
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    OUTPUT.write_text(build())
    print(f"wrote {OUTPUT}")
