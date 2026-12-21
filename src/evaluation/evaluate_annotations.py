"""Week 8 — COURSE_EVALUATION_W8_v1 (exploratory). NOT the official human evaluation.

Course-practice branch: two final workbooks Annotator_01_Diec.xlsx / Annotator_02_Hoa.xlsx; evaluator-v2 formulas unchanged.
Uses the frozen evaluator-v2 functions unchanged (imported read-only, freeze verified); week-7 protocol and outputs untouched.
Writes evaluation outputs into results/visual/human_evaluation/.
"""
from __future__ import annotations
import csv, hashlib, json, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _source_dir in ('src/preprocessing', 'src/feature_extraction', 'src/retrieval', 'src/evaluation', 'src/evaluation/deepfashion', 'week7/src', 'week7/scripts'):
    sys.path.append(str(_REPO_ROOT / _source_dir))

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "data/annotations"
W7 = ROOT / "week7"
sys.path.insert(0, str(W7 / "src"))
import evaluate_recommendations as E1          # noqa: E402
import evaluate_recommendations_v2 as E2       # noqa: E402

MODE = "COURSE_EVALUATION_W8_v1"
A01 = HERE / "hm/annotator_01.csv"
A02 = HERE / "hm/annotator_02.csv"
OUT = ROOT / "results/visual/human_evaluation"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def main(B=E1.B_DEFAULT):
    E1.verify_frozen(E2.V2_MANIFEST)                       # evaluator v2 code/spec unchanged
    OUT.mkdir(exist_ok=True)
    lock = {"mode": MODE, "locked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files": {"annotator_01": {"path": str(A01), "sha256": sha(A01), "workbook": "Annotator_01_Diec.xlsx"},
                      "annotator_02": {"path": str(A02), "sha256": sha(A02), "workbook": "Annotator_02_Hoa.xlsx"}}}
    (OUT / "labels_lock.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False))
    ra, rb = E1.read_label_file(A01), E1.read_label_file(A02)
    la = {p: v["label"] for p, v in ra.items() if p != "__annotator__"}
    lb = {p: v["label"] for p, v in rb.items() if p != "__annotator__"}
    priv, hm = W7 / "outputs/evaluation_private", W7 / "outputs/hm"
    pm = json.loads((priv / "pool_manifest.json").read_text())
    assert sha(priv / "annotation_key.csv") == pm["annotation_key_sha256"]
    with open(priv / "annotation_key.csv", newline="", encoding="utf-8") as f:
        key_rows = [r for r in csv.DictReader(f) if r["set"] == "main"]
    queries = E1.load_queries(hm / "query_manifest.csv")
    res, vals, final = E2.run_evaluation_v2(key_rows, queries, la, lb, None, B)
    pair_ids = [p for t in E2.build_query_table(key_rows, queries).values() for p in t["pool"]]
    rq1_sens = {name: E2.analyze_v2(E2.build_query_table(key_rows, queries), {p: tab.get(p) for p in pair_ids}, queries, B, metrics=("P5",), with_exp=False)["summary"]["RQ1"]
                for name, tab in (("annotator_01_only", la), ("annotator_02_only", lb))}
    res = {"MODE": MODE, "RQ1_single_rater_sensitivity": rq1_sens,
           "NOTE": "Course-practice evaluation (not the frozen week-7 official human-evaluation verdict). annotator_A_only = Annotator_01 only, annotator_B_only = Annotator_02 only.", "rater_A": "Annotator_01", "rater_B": "Annotator_02", **res, "lock": lock}
    (OUT / "evaluation.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(OUT / "per_query_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["query_id", "group", "method", "n_missing_top5", "P5", "MeanRel5", "Hit5", "NDCG5"])
        for q in sorted(vals):
            for m in E2.METHODS:
                v = vals[q][m]
                w.writerow([q, queries[q]["group"], m, v["n_missing"], *[("" if v[k] is None else f"{v[k]:.6f}") for k in ("P5", "MeanRel5", "Hit5", "NDCG5")]])
    # disagreement analysis (pair-level; source membership from the key, opened only after the lock above)
    qt = E2.build_query_table(key_rows, queries)
    src = defaultdict(set)
    for q, t in qt.items():
        for m in E2.METHODS:
            for p in t["top5"][m]: src[p].add(m)
        for p in t["anchors"]: src[p].add("anchor")
    pq = {p: q for q, t in qt.items() for p in t["pool"]}
    rows = []
    for p in sorted(la):
        a, b = la[p], lb[p]
        rows.append({"pair_id": p, "query_id": pq[p], "group": queries[pq[p]]["group"], "sources": "+".join(sorted(src[p])) or "pool_only",
                     "a01": a, "a02": b, "diff_a02_minus_a01": b - a, "aggregated_v2": "" if final[p] is None else final[p]})
    with open(OUT / "disagreements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows([r for r in rows if r["diff_a02_minus_a01"] != 0])
    summ = {}
    for key in ("group", "sources"):
        d = defaultdict(Counter)
        for r in rows:
            d[r[key]]["n"] += 1; x = r["diff_a02_minus_a01"]
            d[r[key]]["agree"] += x == 0; d[r[key]]["one_step"] += abs(x) == 1; d[r[key]]["two_step"] += abs(x) == 2
            d[r[key]]["a01_lower"] += x > 0; d[r[key]]["a01_higher"] += x < 0
            d[r[key]]["a02_sum"] += r["a02"]; d[r[key]]["a01_sum"] += r["a01"]
        summ[key] = {k: {**v, "agree_rate": v["agree"] / v["n"], "a02_mean": v["a02_sum"] / v["n"], "a01_mean": v["a01_sum"] / v["n"]} for k, v in sorted(d.items())}
    grp_agree = {}
    for g in sorted({queries[q]["group"] for q in qt}):
        prs = [(pq[p], la[p], lb[p]) for p in sorted(la) if queries[pq[p]]["group"] == g]
        grp_agree[g] = E1.agreement_report(prs, B)
    summ["agreement_by_group"] = grp_agree
    (OUT / "disagreement_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps({"verdicts": res["verdicts"], "retained": res["primary"]["retained"], "agg": res["label_aggregation"]["status_counts"]}, indent=1))


if __name__ == "__main__":
    main()
