"""Evaluate the saved Hybrid rankings using raw supplemental CSV judgments.

The original workbook hashes remain recorded in CSV provenance.
Run from the repository root: python3 -I -B src/evaluation/evaluate_hybrid.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _source_dir in ('src/preprocessing', 'src/feature_extraction', 'src/retrieval', 'src/evaluation', 'src/evaluation/deepfashion', 'week7/src', 'week7/scripts'):
    sys.path.append(str(_REPO_ROOT / _source_dir))

from hybrid_labels import load_supplemental_labels

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "week7/src"))
import evaluate_recommendations as E1  # noqa: E402
import evaluate_recommendations_v2 as E2  # noqa: E402

HM = ROOT / "week7/outputs/hm"
EV = ROOT / "week9/research_alignment/evidence"
PKG = ROOT / "data/annotations/hybrid"
LAB = ROOT / "data/annotations/hm"
K = 5



def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()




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
    w9, label_provenance = load_supplemental_labels(PKG)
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
    old27 = json.loads((ROOT / "provenance/published_inputs/hybrid_initial_pool.json").read_text())["descriptive_metrics_joint_subset"]
    mr = lambda m, q: sum(lab(q, c) for c in top[m][q]) / K  # noqa: E731
    direction = {}
    for base in ("visual", "metadata"):
        d = Counter()
        for q in joint:
            x = mr("hybrid", q) - mr(base, q)
            d["better" if x > 1e-9 else "worse" if x < -1e-9 else "equal"] += 1
        direction[f"hybrid_minus_{base}"] = dict(d)

    res = {
        "inputs": {**label_provenance["source_workbooks_sha256"],
                   "supplemental_labels.csv": sha(PKG / "supplemental_labels.csv"), "tasks_blinded.csv": tsha,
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
    out = ROOT / "results/hybrid/hybrid_evaluation.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("pending19", "label_coverage_hybrid_eval50", "joint_subset", "previous_joint_subset_27")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
