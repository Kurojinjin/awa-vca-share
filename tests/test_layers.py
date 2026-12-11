"""awa_vca の層の向きのテスト（docs/current/common_base_plan.md 4 節）。ast で import を拾うだけで、モジュールは import しない。

層の順：base ← reservoir ← voltage ← record_cv ← calcium ← coupled（下の層は上の層を import しない）。
figures は base だけを使う。check_folder・output は awa_vca の何も import しない。awa_vca はルートのスクリプトと analyses を import しない（analyses は awa_vca を import してよい）。
"""
import ast
import pathlib

LAYERS = ["base", "reservoir", "voltage", "record_cv", "calcium", "coupled"]
LEAVES = ["check_folder", "output"]
ROOT_SCRIPTS = {p.stem for p in pathlib.Path(".").glob("*.py")}


def package_files() -> list[pathlib.Path]:
    return sorted(pathlib.Path("awa_vca").rglob("*.py"))


def imported(path: pathlib.Path) -> list[str]:
    """import 文が指すモジュールの名前（from a import b は、a・a.b の両方）。"""
    names = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module)
            names += [f"{node.module}.{a.name}" for a in node.names]
    return names


def awa_vca_parts(path: pathlib.Path) -> list[str]:
    """import 先の awa_vca.<層> の <層>（check_folder・output も同じ位置に出る）。"""
    return [n.split(".")[1] for n in imported(path) if n.startswith("awa_vca.")]


def test_every_module_sits_in_a_known_layer():
    for path in package_files():
        if len(path.parts) == 2:
            assert path.name in ["__init__.py", "check_folder.py", "output.py"], path
        else:
            assert path.parts[1] in LAYERS + ["figures"], path


def test_lower_layers_do_not_import_upper_layers():
    for path in package_files():
        if path.parts[1] not in LAYERS:
            continue
        own = LAYERS.index(path.parts[1])
        for target in awa_vca_parts(path):
            assert target in LEAVES or LAYERS.index(target) <= own, f"{path} が上の層 {target} を import している"


def test_figures_use_only_base():
    for path in pathlib.Path("awa_vca/figures").glob("*.py"):
        for target in awa_vca_parts(path):
            assert target in ["base", "figures"] + LEAVES, f"{path} が {target} を import している"


def test_leaf_modules_import_nothing_local():
    for name in LEAVES:
        path = pathlib.Path("awa_vca", f"{name}.py")
        assert not [n for n in imported(path) if n.split(".")[0] in {"awa_vca", "tests"} | ROOT_SCRIPTS], path


def test_awa_vca_does_not_import_root_scripts():
    for path in package_files():
        bad = [n for n in imported(path) if n.split(".")[0] in ROOT_SCRIPTS | {"tests"}]
        assert not bad, f"{path} がルートのスクリプトを import している：{bad}"


def test_awa_vca_does_not_import_analyses():
    for path in package_files():
        bad = [n for n in imported(path) if n.split(".")[0] == "analyses"]
        assert not bad, f"{path} が analyses を import している：{bad}"


def test_package_imports_resolve_to_files():
    for path in package_files():
        for name in imported(path):
            parts = name.split(".")
            if parts[0] == "awa_vca" and len(parts) == 3 and parts[1] in LAYERS + ["figures"]:
                assert pathlib.Path(*parts).with_suffix(".py").is_file(), f"{path}: {name} が無い"
