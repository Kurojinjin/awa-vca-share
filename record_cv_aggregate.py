"""記録単位 CV の内側の最終集計（record_cv_inner.py が、全作業が完了したときだけ呼ぶ）。主のプロセスだけが書く。既にあるファイルは上書きしない。

入力：tasks/<ID>/arrays.npz・result.json・done.json（完了した作業）。
出力：scores.csv（モデル × φ × fold の Q_c・fold の得点・J_sel・対象か・理由）、d_labels.csv（D の model × h × β × fold のラベルと、第 1 段・継続の達成の分子）、
d_series.csv（D の開始点ごとの系列の要約）、selection.json（モデルごとの φ*・J_sel・同値の印・端の印、または選択不能）、selection_sha256.txt、
tasks.csv、checks.json（状態の sha256 の一致）、REPORT.md。
式は awa_vca/record_cv_scoring.py：J_sel = (1/(3·5)) Σ_k Σ_c Q_c、D の主は 3 fold の全てで代表解のラベルが最適化解か特殊解の φ だけを対象にする。
"""
import json
import os

import numpy as np
import pandas as pd

import record_cv_timing as rt
from awa_vca import data
from awa_vca import record_cv_scoring as rs

DONE = "完了"
SELECTING = ("A", "A_aux", "B", "C", "C_aux", "E", "D1", "D1_sens", "D2", "D2_sens")
POINT_COLUMNS = ("h", "alpha", "input_scale", "alpha_s", "alpha_v", "inter_scale", "tau_index", "tau_v", "beta_index", "beta")


# ================================================================ 作業の表
def normalization_rows(k: int, scales: dict, concentrations: list) -> list:
    """fold k の分母（設計 4.2 節）：濃度ごとの n_c・a_c・a_floor・d_c・下限の有無・ω_c・ω̃_c と、H・警告 W1〜W3。"""
    rows = []
    for i, c in enumerate(concentrations):
        rows.append(dict(fold=k, log10_concentration=c, n_train=int(scales["n"][i]), a=float(scales["a"][i]), a_floor=float(scales["a_floor"]), d=float(scales["d"][i]),
                         floor_active=bool(scales["floor_active"][i]), omega=float(scales["omega"][i]), omega_tilde=float(scales["omega_tilde"][i]), h=float(scales["h"]),
                         W1=scales["warnings"]["W1"], W2=scales["warnings"]["W2"], W3=scales["warnings"]["W3"], w2_ratio=scales["w2_ratio"],
                         w2_threshold=scales["w2_threshold"], w3_ratio=scales["w3_ratio"]))
    return rows


def task_dir(folder: str, task_id: str) -> str:
    return os.path.join(folder, "tasks", task_id)


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


def tasks_table(folder: str, plan: list, states: dict, notes: dict) -> pd.DataFrame:
    """作業ごとの状態・注記・時間・メモリ・スレッド・状態の sha256・当てはめの nfev・njev。"""
    rows = []
    for t in plan:
        row = dict(id=t["id"], kind=t["kind"], state=states[t["id"]], note=notes.get(t["id"], ""), depends_on=";".join(t["depends_on"]))
        directory = task_dir(folder, t["id"])
        if states[t["id"]] == DONE:
            done = read_json(os.path.join(directory, "done.json"))
            row.update({k: done[k] for k in ("seconds", "started_unix", "ended_unix", "pid", "vm_rss_kb", "vm_hwm_kb", "ru_maxrss_kb", "state_sha256")},
                       threads=json.dumps(done["threads"]))
            series = read_json(os.path.join(directory, "result.json")).get("series", {})
            row.update({k: series[k] for k in ("nfev_first", "njev_first", "nfev_cont", "njev_cont", "solver_warning_count_first", "solver_warning_count_cont") if k in series})
        elif os.path.exists(os.path.join(directory, "failed.json")):
            row["error_type"] = read_json(os.path.join(directory, "failed.json"))["type"]
        rows.append(row)
    return pd.DataFrame(rows)


# ================================================================ 候補の表
def candidate(model: str, index: int, q, labels=None, **point) -> dict:
    """候補 1 つ。q：fold ごとの Q_c の列 (K, C)（採点できない fold は None のリスト要素）。labels：D の fold ごとの採用のラベル。"""
    return dict(model=model, index=index, q=q, labels=labels, **{k: point.get(k) for k in POINT_COLUMNS})


def closed_form_candidates(cfg: dict, u: np.ndarray, u_b: np.ndarray, results: dict) -> list:
    """A・A_aux・C・C_aux・B・E の候補。候補の番号は U の順 → τ_v の順 → β の順（補助は U_D × τ_v × B_D、E は β だけ）。"""
    c = cfg["candidates"]
    n_beta, n_tau, n_aux, n_d = len(c["beta_main"]), len(c["g_v"]), len(c["beta_d"]), cfg["sobol"]["n_d_points"]
    out = []
    for h, (alpha, input_scale) in enumerate(u):
        arrays = results[f"ac:h{h:03d}"][0]
        point = dict(h=h, alpha=alpha, input_scale=input_scale)
        for j, beta in enumerate(c["beta_main"]):
            out.append(candidate("A", h * n_beta + j, arrays["a_q"][:, j, :], beta_index=j, beta=beta, **point))
            for t, tau in enumerate(c["g_v"]):
                out.append(candidate("C", (h * n_tau + t) * n_beta + j, arrays["c_q"][:, t, j, :], tau_index=t, tau_v=tau, beta_index=j, beta=beta, **point))
        if h < n_d:
            for j, beta in enumerate(c["beta_d"]):
                out.append(candidate("A_aux", h * n_aux + j, arrays["a_q"][:, n_beta + j, :], beta_index=j, beta=beta, **point))
                for t, tau in enumerate(c["g_v"]):
                    out.append(candidate("C_aux", (h * n_tau + t) * n_aux + j, arrays["c_q"][:, t, n_beta + j, :], tau_index=t, tau_v=tau, beta_index=j, beta=beta, **point))
    for h, (alpha_s, alpha_v, input_scale, inter_scale) in enumerate(u_b):
        arrays = results[f"b:h{h:03d}"][0]
        for j, beta in enumerate(c["beta_main"]):
            out.append(candidate("B", h * n_beta + j, arrays["b_q"][:, j, :], h=h, alpha_s=alpha_s, alpha_v=alpha_v, input_scale=input_scale,
                                 inter_scale=inter_scale, beta_index=j, beta=beta))
    arrays = results["e_ref"][0]
    out += [candidate("E", j, arrays["e_q"][:, j, :], beta_index=j, beta=beta) for j, beta in enumerate(c["beta_main"])]
    out += [candidate("ref_zero", 0, arrays["zero_q"]), candidate("ref_train_mean", 0, arrays["mean_q"])]
    return out


def d_candidates(cfg: dict, u: np.ndarray, results: dict) -> list:
    """D1・D2（主）と D1_sens・D2_sens（感度の版）の候補。番号は h の順 → β の順。fold ごとの代表解のラベルと Q を持つ。"""
    c, n_folds = cfg["candidates"], cfg["n_inner"]
    out = []
    for model in ("D1", "D2"):
        for h in range(cfg["sobol"]["n_d_points"]):
            for j, beta in enumerate(c["beta_d"]):
                selects = [results[f"{model.lower()}_select:k{k}:h{h}:b{j}"] for k in range(1, n_folds + 1)]
                point = dict(h=h, alpha=u[h, 0], input_scale=u[h, 1], beta_index=j, beta=beta)
                index = h * len(c["beta_d"]) + j
                out.append(candidate(model, index, [a["q_main"] if r["scored_main"] else None for a, r in selects], [r["label"] for _, r in selects], **point))
                out.append(candidate(f"{model}_sens", index, [a["q_sens"] if r["scored_sens"] else None for a, r in selects],
                                     [("代表解あり" if r["scored_sens"] else rs.LABELS["invalid"]) for _, r in selects], **point))
    return out


def evaluate(cand: dict) -> dict:
    """対象か・理由・J_sel を決める。A・B・C・E・補助・参照は全 fold を採点しているので常に対象。D は 3 fold の全てで採点できるときだけ対象（一部の fold だけで平均しない）。"""
    if cand["model"].endswith("_sens"):
        eligible, reason = rs.sensitivity_eligibility(cand["labels"])
    elif cand["labels"] is not None:
        eligible, reason = rs.main_eligibility(cand["labels"])
    else:
        eligible, reason = True, ""
    j_sel = rs.selection_score(np.array(cand["q"])) if eligible else None
    return dict(cand, eligible=eligible, reason=reason, j_sel=j_sel)


def score_rows(cand: dict, concentrations: list) -> list:
    """候補 1 つの scores.csv の行（fold ごと）。採点していない fold の Q は空。"""
    rows = []
    for k, q in enumerate(cand["q"], start=1):
        row = dict(model=cand["model"], index=cand["index"], **{name: cand[name] for name in POINT_COLUMNS}, fold=k)
        row.update({f"q_{c}": (None if q is None else float(q[i])) for i, c in enumerate(concentrations)})
        row.update(fold_j=None if q is None else rs.fold_score(np.asarray(q)), j_sel=cand["j_sel"], eligible=cand["eligible"], reason=cand["reason"],
                   label=None if cand["labels"] is None else cand["labels"][k - 1])
        rows.append(row)
    return rows


# ================================================================ 選択
def grid_sizes(cfg: dict) -> dict:
    """モデルごとの β の格子の大きさ。"""
    n_main, n_d = len(cfg["candidates"]["beta_main"]), len(cfg["candidates"]["beta_d"])
    return {"A": n_main, "B": n_main, "C": n_main, "E": n_main, "A_aux": n_d, "C_aux": n_d, "D1": n_d, "D1_sens": n_d, "D2": n_d, "D2_sens": n_d}


def selection_entry(model: str, cands: list, cfg: dict) -> dict:
    """モデルの φ*（または選択不能）。端の印：β の格子の端（B_D の端を含む）、τ_v の格子の端（C・C_aux）。"""
    eps = cfg["objective"]
    rows = [dict(index=c["index"], beta=c["beta"], j_sel=c["j_sel"], eligible=c["eligible"], reason=c["reason"]) for c in cands]
    chosen = rs.choose(rows, eps["eps_abs"], eps["eps_rel"])
    if chosen["status"] == rs.NO_SELECTION:
        return dict(chosen, model=model)
    best = next(c for c in cands if c["index"] == chosen["index"])
    n_tau = len(cfg["candidates"]["g_v"])
    phi = {name: (None if best[name] is None else (float(best[name]) if isinstance(best[name], (float, np.floating)) else int(best[name]))) for name in POINT_COLUMNS}
    return dict(chosen, model=model, phi=phi, beta_at_grid_end=best["beta_index"] in (0, grid_sizes(cfg)[model] - 1),
                tau_at_grid_end=None if best["tau_index"] is None else best["tau_index"] in (0, n_tau - 1))


def reference_entry(cand: dict) -> dict:
    return dict(model=cand["model"], j_sel=cand["j_sel"], q_by_fold=[list(map(float, q)) for q in cand["q"]])


# ================================================================ D のラベル
def d_label_tables(cfg: dict, plan: list, u: np.ndarray, results: dict) -> tuple:
    """d_labels.csv（model × h × β × fold）と d_series.csv（開始点ごと）。第 1 段・継続の達成は分子（n_*）と分母（n_series）を並べる。met_first_order と solver_success は別の列。
    D2-a・b は D1 の代表解が最適化解・特殊解のときだけ作られる（作られなかった開始点は n_series に入らない）。"""
    by_id = {t["id"]: t for t in plan}
    labels, series = [], []
    for model in ("D1", "D2"):
        for k in range(1, cfg["n_inner"] + 1):
            for h in range(cfg["sobol"]["n_d_points"]):
                for j, beta in enumerate(cfg["candidates"]["beta_d"]):
                    select_id = f"{model.lower()}_select:k{k}:h{h}:b{j}"
                    select = results[select_id][1]
                    made = {start: results[fit_id][1]["series"] for start, fit_id in by_id[select_id]["fits"].items() if fit_id in results}
                    series += [dict(model=model, fold=k, h=h, beta_index=j, beta=beta, start=start, **summary) for start, summary in made.items()]
                    flat = list(made.values())
                    labels.append(dict(model=model, fold=k, h=h, alpha=u[h, 0], input_scale=u[h, 1], beta_index=j, beta=beta, label=select["label"], representative=select["name"],
                                       sensitivity_representative=select["sensitivity_name"], not_reaching=select["not_reaching"],
                                       not_reaching_comparable=select["not_reaching_comparable"], passed_to_d2=select.get("passed_to_d2"),
                                       n_series=len(flat), n_first_met=sum(bool(s["met_first_order_first"]) for s in flat), n_continued=sum(bool(s["continued"]) for s in flat),
                                       n_cont_met=sum(bool(s["continued"] and s["met_first_order_cont"]) for s in flat),
                                       n_first_solver_success=sum(bool(s["solver_success_first"]) for s in flat),
                                       n_cont_solver_success=sum(bool(s["continued"] and s["solver_success_cont"]) for s in flat), n_first_valid=sum(bool(s["valid_first"]) for s in flat),
                                       valid_specials=";".join(sp["name"] for sp in select["specials"] if sp["valid"])))
    return pd.DataFrame(labels), pd.DataFrame(series)


# ================================================================ 検査・報告
def state_checks(cfg: dict, plan: list, results: dict) -> dict:
    """同じ h の状態の sha256 が、A・C の作業と D の全ての作業で一致するか（固定の状態が fold・作業に依らず決定的か）。"""
    by_h = {}
    for t in plan:
        if t["kind"] == "ac" or t["kind"].startswith("d"):
            if t["id"] in results and "state_sha256" in results[t["id"]][1]:
                by_h.setdefault(t["h"], {})[t["id"]] = results[t["id"]][1]["state_sha256"]
    return {str(h): dict(n_tasks=len(shas), n_distinct=len(set(shas.values())), identical=len(set(shas.values())) == 1 and None not in shas.values())
            for h, shas in by_h.items()}


def timing_summary(tasks: pd.DataFrame) -> pd.DataFrame:
    done = tasks[tasks.state == DONE]
    return done.groupby("kind", sort=False).agg(n=("id", "size"), seconds_sum=("seconds", "sum"), seconds_median=("seconds", "median"), seconds_max=("seconds", "max"),
                                                  vm_hwm_kb_max=("vm_hwm_kb", "max")).reset_index()


def model_table(selection: dict) -> pd.DataFrame:
    rows = []
    for model, e in selection["models"].items():
        phi = e.get("phi", {})
        rows.append(dict(model=model, status=e["status"], n_candidates=e["n_candidates"], n_eligible=e["n_eligible"], index=e.get("index"), j_sel=e.get("j_sel"),
                         tie=e.get("tie"), beta=phi.get("beta"), h=phi.get("h"), tau_v=phi.get("tau_v"), beta_end=e.get("beta_at_grid_end"), tau_end=e.get("tau_at_grid_end")))
    return pd.DataFrame(rows)


def report_text(cfg: dict, plan: list, tasks: pd.DataFrame, selection: dict, labels: pd.DataFrame, checks: dict, folds: dict, max_running: int, attempts: list) -> str:
    c = cfg["candidates"]
    counts = tasks.state.value_counts().to_dict()
    label_counts = {m: labels[labels.model == m].label.value_counts().to_dict() for m in ("D1", "D2")}
    lines = ["# 記録単位 CV の内側 3 fold：候補の学習と選択", "",
             f"分割セット {cfg['split']['split_set']}・外側 fold {cfg['split']['outer_fold']} の外側学習 48 ペアの中の内側 3 fold。外側評価の 16 ペアの列は読んでいない（prepared/columns_read.json）。", "",
             "## 条件",
             f"- 作業 {len(plan)} 件の状態：{counts}。試行 {len(attempts) // 2} 回、同時に動いた最大のプロセス数 {max_running}（processes = {cfg['processes']}、各 1 スレッド）。",
             f"- 上流：single_reservoir {cfg['upstream']['n']} ノード、行列 seed {cfg['upstream']['matrix_seed']} の 1 個、U {cfg['sobol']['n_points']} 点（Sobol seed {cfg['sobol']['upstream_seed']}）、"
             f"U_D = U の先頭 {cfg['sobol']['n_d_points']} 点。B：{c['two_stage']['n_upstream']} → {c['two_stage']['n_voltage']}（独立リーク、読み出しは {c['two_stage']['readout']} の {c['two_stage']['n_features']} 特徴、"
             f"U_B {cfg['sobol']['n_points']} 点、seed {cfg['sobol']['two_stage_seed']}）。E：遅延 0〜{c['delay']['max_lag']}（{c['delay']['n_features']} 特徴）。",
             f"- β（A・B・C・E）：{len(c['beta_main'])} 点 {c['beta_main'][0]:g}〜{c['beta_main'][-1]:g}。B_D = {c['beta_d']}。G_v = {[round(g, 6) for g in c['g_v']]} s。",
             f"- D の当てはめ：{json.dumps(cfg['fit'], ensure_ascii=False)}。同値の判定：{cfg['objective']['eps_abs']}・{cfg['objective']['eps_rel']}。",
             "- 時間上限・SIGTERM は作業の状態（未完了・未着手）で、当てはめのラベル（最適化解・特殊解・未達のみ・無効）とは別。", "",
             "## 状態の一致（固定の状態が作業の間で同一か）",
             f"- U_D の各 h の状態の sha256：{json.dumps(checks['state_sha256'], ensure_ascii=False)}", "",
             "## モデルごとの φ*（J_sel 最小、同値は β の大きい方 → 候補の番号の小さい方）", "",
             rt.markdown_table(model_table(selection)), "",
             "参照（予測 0・学習の濃度別平均）の J_sel：" + "、".join(f"{k} = {v['j_sel']:.6g}" for k, v in selection["references"].items()), "",
             f"## D の当てはめのラベル（fold × h × β の数。未完了は作業の状態で、ここには現れない）\n- D1：{label_counts['D1']}\n- D2：{label_counts['D2']}",
             "- 第 1 段・継続の達成の分子と分母、met_first_order と solver_success は d_labels.csv・d_series.csv。", "",
             "## 時間・メモリ（完了した作業）", "", rt.markdown_table(timing_summary(tasks)), "",
             "## 分母の警告（fold ごと）", "- " + "、".join(f"fold {k}: {m['warnings']}" for k, m in folds.items()), "",
             "## 何を支持し、何を支持しないか",
             "- D の主の結果は、特殊解（S_C・S_D1）を含む固定の推定手順の全体としての J_sel。最適化解だけの内訳は診断で、それだけを選んで主の比較にしない。",
             "- 上流の 2 点（D・補助）と行列 seed 1 個の結果で、構造一般の優劣や seed の安定性は言えない。",
             "- 外側の得点は見ていない。ここで選んだ φ* の外側での再学習・評価は、承認の後の別の工程。",
             "- cost の低下・警告なし・非有限値なしは、実装に不具合が無いことを意味しない。"]
    return "\n".join(lines) + "\n"


# ================================================================ 書き出し
def integer_columns(table: pd.DataFrame) -> pd.DataFrame:
    """番号の列（欠けがあれば float になる）を整数の列にそろえる。"""
    names = [c for c in ("index", "h", "tau_index", "beta_index", "fold") if c in table.columns]
    return table.astype({c: "Int64" for c in names})


def new_path(folder: str, name: str) -> str:
    path = os.path.join(folder, name)
    if os.path.exists(path):
        raise FileExistsError(f"{path} は既にある（上書きしない）")
    return path


def write_final(folder: str, cfg: dict, plan: list, states: dict, notes: dict, u: np.ndarray, u_b: np.ndarray, meta: dict) -> None:
    """全作業が完了しているときだけ呼ぶ。scores.csv・d_labels.csv・d_series.csv・selection.json・selection_sha256.txt・tasks.csv・checks.json・REPORT.md を新しく書く。"""
    if any(s not in (DONE, "作らない") for s in states.values()):
        raise ValueError("完了していない作業があるので、最終の集計は書かない")
    with open(os.path.join(folder, "prepared", "folds.json")) as f:
        folds = json.load(f)
    results = {}
    for t in plan:
        if states[t["id"]] == DONE:
            with np.load(os.path.join(task_dir(folder, t["id"]), "arrays.npz")) as z:
                results[t["id"]] = ({k: z[k] for k in z.files}, read_json(os.path.join(task_dir(folder, t["id"]), "result.json")))
    shared = state_checks(cfg, plan, results)
    if not all(entry["identical"] for entry in shared.values()):
        raise ValueError(f"同じ h の上流の状態が作業の間で違うので、最終の集計は書かない: {[h for h, e in shared.items() if not e['identical']]}")
    candidates = [evaluate(c) for c in closed_form_candidates(cfg, u, u_b, results) + d_candidates(cfg, u, results)]
    concentrations = cfg["log10_concentrations"]
    integer_columns(pd.DataFrame([row for c in candidates for row in score_rows(c, concentrations)])).to_csv(new_path(folder, "scores.csv"), index=False)
    selection = dict(split=cfg["split"], note="J_sel = (1/(3·5)) Σ_k Σ_c Q_c。D は 3 fold の全てで代表解が最適化解か特殊解の φ だけが対象。選択不能は別の規則に切り替えない。",
                     models={m: selection_entry(m, [c for c in candidates if c["model"] == m], cfg) for m in SELECTING},
                     references={m: reference_entry(next(c for c in candidates if c["model"] == m)) for m in ("ref_zero", "ref_train_mean")})
    labels, series = d_label_tables(cfg, plan, u, results)
    integer_columns(labels).to_csv(new_path(folder, "d_labels.csv"), index=False)
    integer_columns(series).to_csv(new_path(folder, "d_series.csv"), index=False)
    selection_path = new_path(folder, "selection.json")
    with open(selection_path, "x") as f:
        json.dump(selection, f, indent=1, ensure_ascii=False)
    with open(new_path(folder, "selection_sha256.txt"), "x") as f:
        f.write(data.file_sha256(selection_path) + "\n")
    tasks = tasks_table(folder, plan, states, notes)
    tasks.to_csv(new_path(folder, "tasks.csv"), index=False)
    checks = dict(state_sha256=shared, all_identical=True,
                  state_format="float64、(濃度 config の順, 時間 600, 特徴)、C の順。見出しに形・dtype・順序を含めた sha256（record_cv_tasks.state_sha256）")
    with open(new_path(folder, "checks.json"), "x") as f:
        json.dump(checks, f, indent=1, ensure_ascii=False)
    progress = pd.read_csv(os.path.join(folder, "progress.csv"))
    with open(os.path.join(folder, "attempts.jsonl")) as f:
        attempts = [line for line in f if line.strip()]
    with open(new_path(folder, "REPORT.md"), "x") as f:
        f.write(report_text(cfg, plan, tasks, selection, labels, checks, folds, int(progress.n_running.max()), attempts))
