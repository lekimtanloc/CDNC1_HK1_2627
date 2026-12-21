"""Week 9: re-run the three-method comparison after the 19 pending Hybrid pairs were labeled.

Read-only inputs: everything analyze_hybrid.py reads, plus the two returned workbooks in
evidence/annotation_pending_hybrid_v1/ (Annotator_01_Hybrid19 Hoa.xlsx, Annotator_02_Hybrid19 Phuong.xlsx).
Week-8 labels are not modified. New labels are added only for the 19 pairs that were outside the week-8 pool,
merged with the same evaluator-v2 rule (equal -> keep, 1 step -> lower, 2 steps -> missing).
analyze_hybrid.py is NOT re-run (it would rewrite the annotation package).

Run from the research repo root:  python3 -I -B week9/research_alignment/scripts/analyze_hybrid_pending19.py
Output: week9/research_alignment/evidence/hybrid_evaluation_v1_pending19.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "week7/src"))
import evaluate_recommendations as E1  # noqa: E402
import evaluate_recommendations_v2 as E2  # noqa: E402

HM = ROOT / "week7/outputs/hm"
EV = ROOT / "week9/research_alignment/evidence"
PKG = EV / "annotation_pending_hybrid_v1"
LAB = ROOT / "week8/final_evaluation/labels"
K = 5
WORKBOOKS = {"annotator_01": PKG / "Annotator_01_Hybrid19 Hoa.xlsx", "annotator_02": PKG / "Annotator_02_Hybrid19 Phuong.xlsx"}
SHEET = "Chấm bổ sung"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_workbook(path: Path, expect_id: str, task_ids: set, tasks_sha: str) -> dict:
    wb = load_workbook(path)
    meta = {wb["_meta"].cell(i, 1).value: wb["_meta"].cell(i, 2).value for i in range(1, wb["_meta"].max_row + 1)}
    if meta.get("annotator_id") != expect_id or meta.get("tasks_blinded_sha256") != tasks_sha:
        raise SystemExit(f"{path.name}: _meta mismatch {meta}")
    ws, out = wb[SHEET], {}
    for r in range(int(meta["first_row"]), int(meta["first_row"]) + int(meta["pairs_main"])):
        pid, v = ws.cell(r, 2).value, ws.cell(r, 5).value
        if pid in out:
            raise SystemExit(f"{path.name}: duplicate {pid}")
        v = None if v is None else str(v).strip()
        if v not in ("0", "1", "2", "U"):
            raise SystemExit(f"{path.name}: row {r} invalid label {v!r}")
        out[pid] = None if v == "U" else int(v)
    if set(out) != task_ids:
        raise SystemExit(f"{path.name}: pair set differs from tasks_blinded.csv")
    return out


def main() -> None:
    hyb = json.loads((EV / "hybrid_v1/hybrid_rankings_v1.json").read_text())
    uni = {r["article_id"]: r for r in csv.DictReader(open(HM / "product_universe.csv", encoding="utf-8"))}
    queries = [r["article_id"] for r in csv.DictReader(open(HM / "query_manifest.csv", encoding="utf-8"))]
    top = {m: {q: [x["articleId"] for x in hyb["rankingsTop20"][q][a][:K]] for q in queries}
           for m, a in (("metadata", "0.0"), ("visual", "1.0"), ("hybrid", "0.5"))}

    # week-8 labels (unchanged)
    la = {p: v["label"] for p, v in E1.read_label_file(LAB / "annotator_01.csv").items() if p != "__annotator__"}
    lb = {p: v["label"] for p, v in E1.read_label_file(LAB / "annotator_02.csv").items() if p != "__annotator__"}
    key = [r for r in csv.DictReader(open(ROOT / "week7/outputs/evaluation_private/annotation_key.csv", encoding="utf-8")) if r["set"] == "main"]
    pair = {(r["query_id"], r["candidate_id"]): r["pair_id"] for r in key}
    merged = {p: E2.aggregate_pair_v2(la[p], lb[p])[0] for p in la}

    # week-9 labels for the 19 pending pairs
    tasks = list(csv.DictReader(open(PKG / "tasks_blinded.csv", encoding="utf-8")))
    kp = {r["pair_id"]: (r["query_id"], r["candidate_id"]) for r in csv.DictReader(open(PKG / "key_private.csv", encoding="utf-8"))}
    tids = {r["pair_id"] for r in tasks}
    if tids != set(kp):
        raise SystemExit("tasks_blinded.csv and key_private.csv disagree")
    tsha = sha(PKG / "tasks_blinded.csv")
    w9 = {an: read_workbook(p, an, tids, tsha) for an, p in WORKBOOKS.items()}
    new = {}
    for pid in sorted(tids):
        q, c = kp[pid]
        if (q, c) in pair:
            raise SystemExit(f"{pid} already in week-8 pool")
        lab_, status = E2.aggregate_pair_v2(w9["annotator_01"][pid], w9["annotator_02"][pid])
        new[(q, c)] = {"pair_id": pid, "a01": w9["annotator_01"][pid], "a02": w9["annotator_02"][pid], "merged": lab_, "status": status}

    def lab(q, c):
        p = pair.get((q, c))
        if p is not None:
            return merged.get(p)
        if (q, c) in new:
            return new[(q, c)]["merged"]
        return "unlabeled"

    def metrics(method, qs):
        rel = [[lab(q, c) for c in top[method][q]] for q in qs]
        return {"n_queries": len(qs),
                "MeanRel@5": round(sum(sum(r) / K for r in rel) / len(rel), 3),
                "P@5": round(sum(sum(x >= 1 for x in r) / K for r in rel) / len(rel), 3),
                "Hit@5": round(sum(any(x == 2 for x in r) for r in rel) / len(rel), 3)}

    cov = Counter()
    for q in queries:
        for c in top["hybrid"][q]:
            s = lab(q, c)
            cov["unlabeled" if s == "unlabeled" else "merged_missing" if s is None else "labeled"] += 1
    ok = lambda q, ms: all(isinstance(lab(q, c), int) for m in ms for c in top[m][q])  # noqa: E731
    joint = [q for q in queries if ok(q, ("hybrid", "visual", "metadata"))]
    old27 = json.loads((EV / "hybrid_evaluation_v1.json").read_text())["descriptive_metrics_joint_subset"]
    mr = lambda m, q: sum(lab(q, c) for c in top[m][q]) / K  # noqa: E731
    direction = {}
    for base in ("visual", "metadata"):
        d = Counter()
        for q in joint:
            x = mr("hybrid", q) - mr(base, q)
            d["better" if x > 1e-9 else "worse" if x < -1e-9 else "equal"] += 1
        direction[f"hybrid_minus_{base}"] = dict(d)

    res = {
        "inputs": {**{p.name: sha(p) for p in WORKBOOKS.values()}, "tasks_blinded.csv": tsha,
                   "annotator_01.csv(w8)": sha(LAB / "annotator_01.csv"), "annotator_02.csv(w8)": sha(LAB / "annotator_02.csv"),
                   "hybrid_rankings_v1.json": sha(EV / "hybrid_v1/hybrid_rankings_v1.json")},
        "pending19": {"agreement_exact": sum(v["a01"] == v["a02"] for v in new.values()),
                      "status": dict(Counter(v["status"] for v in new.values())),
                      "a01_dist": dict(Counter(str(v["a01"]) for v in new.values())),
                      "a02_dist": dict(Counter(str(v["a02"]) for v in new.values())),
                      "merged_dist": dict(Counter(str(v["merged"]) for v in new.values())),
                      "pairs": [{"pair_id": v["pair_id"], "query_id": q, "candidate_id": c, "a01": v["a01"], "a02": v["a02"],
                                 "merged": v["merged"], "status": v["status"]} for (q, c), v in sorted(new.items())]},
        "label_coverage_hybrid_eval50": {"pairs_total": len(queries) * K, **cov},
        "joint_subset": {"definition": "queries where all Top-5 pairs of Hybrid, Visual and Metadata have a merged label",
                         "n_queries": len(joint), "groups": dict(Counter(uni[q]["product_group_name"] for q in joint)),
                         "merged": {m: metrics(m, joint) for m in ("metadata", "visual", "hybrid")},
                         "per_query_direction": direction},
        "previous_joint_subset_27": old27["merged"],
        "caveats": ["subset is chosen by label availability, not random; descriptive only, no CI",
                    "week-8 annotator_01 main labels are AI-calibrated predictions (see week8 label_provenance.csv); week-9 pending19 labels are two humans",
                    "2-step disagreements stay missing; they are not re-labeled"],
    }
    out = EV / "hybrid_evaluation_v1_pending19.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("pending19", "label_coverage_hybrid_eval50", "joint_subset", "previous_joint_subset_27")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
