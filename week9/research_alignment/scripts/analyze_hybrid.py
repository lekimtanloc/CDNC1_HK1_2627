"""Exploratory comparison of Metadata-only, Visual-only and Hybrid (W9-HYBRID-MINMAX-v1, alpha 0.5).

Read-only inputs: week-7 frozen rankings/universe/annotation key, week-8 final labels (COURSE_EVALUATION_W8_v1),
week-9 hybrid_rankings_v1.json. Nothing frozen is modified.

Labels: week-8 merged label per pair using the unchanged evaluator-v2 aggregation (equal -> keep, 1 step -> lower,
2 steps -> missing). A pair outside the week-8 annotation pool is UNLABELED (never scored as 0).
Metrics are computed only on queries whose 5 Hybrid pairs all have a merged label; this subset is selected by the
Hybrid output itself (non-random), so values are descriptive and no confidence interval is reported.

Run from the research repo root:  python3 -I -B week9/research_alignment/scripts/analyze_hybrid.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "week7/src"))
import evaluate_recommendations as E1  # noqa: E402
import evaluate_recommendations_v2 as E2  # noqa: E402

HM = ROOT / "week7/outputs/hm"
EV = ROOT / "week9/research_alignment/evidence"
LAB = ROOT / "week8/final_evaluation/labels"
K = 5


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    hyb = json.loads((EV / "hybrid_v1/hybrid_rankings_v1.json").read_text())
    uni = {r["article_id"]: r for r in csv.DictReader(open(HM / "product_universe.csv", encoding="utf-8"))}
    queries = [r["article_id"] for r in csv.DictReader(open(HM / "query_manifest.csv", encoding="utf-8"))]
    top = {m: {q: [x["articleId"] for x in hyb["rankingsTop20"][q][a][:K]] for q in uni}
           for m, a in (("metadata", "0.0"), ("visual", "1.0"), ("hybrid", "0.5"), ("hybrid_a0.3", "0.3"), ("hybrid_a0.7", "0.7"))}

    # ---------------- labels (week 8, unchanged aggregation)
    la = {p: v["label"] for p, v in E1.read_label_file(LAB / "annotator_01.csv").items() if p != "__annotator__"}
    lb = {p: v["label"] for p, v in E1.read_label_file(LAB / "annotator_02.csv").items() if p != "__annotator__"}
    key = [r for r in csv.DictReader(open(ROOT / "week7/outputs/evaluation_private/annotation_key.csv", encoding="utf-8")) if r["set"] == "main"]
    pair = {(r["query_id"], r["candidate_id"]): r["pair_id"] for r in key}
    merged = {p: E2.aggregate_pair_v2(la[p], lb[p])[0] if isinstance(E2.aggregate_pair_v2(la[p], lb[p]), tuple) else E2.aggregate_pair_v2(la[p], lb[p]) for p in la}

    def lab(q, c, src="merged"):
        p = pair.get((q, c))
        if p is None:
            return "unlabeled"
        v = {"merged": merged, "a01": la, "a02": lb}[src].get(p)
        return "missing" if v is None else v

    # ---------------- overlap and provenance
    res = {"inputs": {"hybrid_rankings_v1.json": sha(EV / "hybrid_v1/hybrid_rankings_v1.json"), "annotator_01.csv": sha(LAB / "annotator_01.csv"),
                      "annotator_02.csv": sha(LAB / "annotator_02.csv"), "annotation_key.csv": sha(ROOT / "week7/outputs/evaluation_private/annotation_key.csv")},
           "scope": {"evalQueries": len(queries), "representatives": len(uni)}}
    def overlap(a, b, qs):
        xs = [len(set(top[a][q]) & set(top[b][q])) for q in qs]
        return {"mean": round(sum(xs) / len(xs), 3), "dist": dict(sorted(Counter(xs).items())), "identical_lists": sum(top[a][q] == top[b][q] for q in qs)}
    res["overlap"] = {scope: {f"{a}|{b}": overlap(a, b, qs) for a, b in (("hybrid", "visual"), ("hybrid", "metadata"), ("visual", "metadata"),
                                                                      ("hybrid_a0.3", "metadata"), ("hybrid_a0.7", "visual"))}
                      for scope, qs in (("eval50", queries), ("all145", list(uni)))}
    prov = Counter()
    for q in queries:
        for c in top["hybrid"][q]:
            prov["both" if c in top["visual"][q] and c in top["metadata"][q] else "visual_only" if c in top["visual"][q]
                 else "metadata_only" if c in top["metadata"][q] else "neither"] += 1
    res["hybrid_item_provenance_eval50"] = dict(prov)

    # ---------------- attribute proxies (not human labels)
    def proxy(method, qs):
        n = len(qs) * K
        g = t = col = 0
        per_group = defaultdict(lambda: [0, 0])
        for q in qs:
            for c in top[method][q]:
                g += uni[c]["product_group_name"] == uni[q]["product_group_name"]
                t += uni[c]["product_type_no"] == uni[q]["product_type_no"]
                col += uni[c]["colour_group_code"] == uni[q]["colour_group_code"]
                pg = per_group[uni[q]["product_group_name"]]; pg[0] += 1; pg[1] += uni[c]["product_group_name"] != uni[q]["product_group_name"]
        return {"group_match": round(g / n, 3), "type_match": round(t / n, 3), "colour_match": round(col / n, 3),
                "cross_group_by_query_group": {k: round(v[1] / v[0], 3) for k, v in sorted(per_group.items())}}
    res["proxy"] = {scope: {m: proxy(m, qs) for m in ("metadata", "visual", "hybrid", "hybrid_a0.3", "hybrid_a0.7")}
                    for scope, qs in (("eval50", queries), ("all145", list(uni)))}

    # ---------------- label coverage for hybrid (eval queries only)
    cov = Counter()
    full_q = []
    for q in queries:
        states = [lab(q, c) for c in top["hybrid"][q]]
        for s in states:
            cov["unlabeled" if s == "unlabeled" else "labeled_merged_missing" if s == "missing" else "labeled"] += 1
        if all(isinstance(s, int) for s in states):
            full_q.append(q)
    q_any_unl = sum(any(lab(q, c) == "unlabeled" for c in top["hybrid"][q]) for q in queries)
    res["label_coverage_hybrid"] = {"pairs_total": len(queries) * K, **cov, "queries_all5_merged_labels": len(full_q),
                                    "queries_with_unlabeled_pair": q_any_unl,
                                    "note": "unlabeled = pair not in the week-8 annotation pool; labeled_merged_missing = 2-step disagreement"}

    # ---------------- descriptive metrics on the jointly evaluable subset
    def metrics(method, qs, src):
        rel = [[lab(q, c, src) for c in top[method][q]] for q in qs]
        ok = [r for r in rel if all(isinstance(x, int) for x in r)]
        if not ok:
            return None
        mean_rel = sum(sum(r) / K for r in ok) / len(ok)
        p5 = sum(sum(x >= 1 for x in r) / K for r in ok) / len(ok)
        hit = sum(any(x == 2 for x in r) for r in ok) / len(ok)
        return {"n_queries": len(ok), "MeanRel@5": round(mean_rel, 3), "P@5": round(p5, 3), "Hit@5": round(hit, 3)}
    joint = [q for q in queries if all(isinstance(lab(q, c), int) for m in ("hybrid", "visual", "metadata") for c in top[m][q])]
    res["descriptive_metrics_joint_subset"] = {
        "definition": "queries where every Top-5 pair of Hybrid, Visual and Metadata has a merged week-8 label",
        "n_queries": len(joint), "groups": dict(Counter(uni[q]["product_group_name"] for q in joint)),
        "merged": {m: metrics(m, joint, "merged") for m in ("metadata", "visual", "hybrid")},
        "a01_only": {m: metrics(m, [q for q in queries if all(isinstance(lab(q, c, 'a01'), int) for mm in ("hybrid", "visual", "metadata") for c in top[mm][q])], "a01") for m in ("metadata", "visual", "hybrid")},
        "a02_only": {m: metrics(m, [q for q in queries if all(isinstance(lab(q, c, 'a02'), int) for mm in ("hybrid", "visual", "metadata") for c in top[mm][q])], "a02") for m in ("metadata", "visual", "hybrid")},
        "caveat": "subset chosen by label availability, which depends on the Hybrid output; not a protocol endpoint; no CI"}
    # per-query changes on the joint subset
    def mr(m, q): return sum(lab(q, c) for c in top[m][q]) / K
    deltas = {"hybrid_minus_visual": Counter(), "hybrid_minus_metadata": Counter()}
    for q in joint:
        for name, base in (("hybrid_minus_visual", "visual"), ("hybrid_minus_metadata", "metadata")):
            d = mr("hybrid", q) - mr(base, q)
            deltas[name]["better" if d > 1e-9 else "worse" if d < -1e-9 else "equal"] += 1
    res["per_query_direction_joint_subset"] = {k: dict(v) for k, v in deltas.items()}

    # ---------------- fixes / regressions of Visual-only (pair level, all 50 queries, labels where known)
    fix = {"visual_items_removed": 0, "removed_label0": 0, "removed_label_ge1": 0, "removed_unknown": 0,
           "hybrid_items_added_vs_visual": 0, "added_label0": 0, "added_label_ge1": 0, "added_unknown": 0,
           "removed_cross_group": 0, "added_cross_group": 0}
    for q in queries:
        rem = [c for c in top["visual"][q] if c not in top["hybrid"][q]]
        add = [c for c in top["hybrid"][q] if c not in top["visual"][q]]
        fix["visual_items_removed"] += len(rem); fix["hybrid_items_added_vs_visual"] += len(add)
        for c in rem:
            s = lab(q, c); fix["removed_label0" if s == 0 else "removed_label_ge1" if isinstance(s, int) else "removed_unknown"] += 1
            fix["removed_cross_group"] += uni[c]["product_group_name"] != uni[q]["product_group_name"]
        for c in add:
            s = lab(q, c); fix["added_label0" if s == 0 else "added_label_ge1" if isinstance(s, int) else "added_unknown"] += 1
            fix["added_cross_group"] += uni[c]["product_group_name"] != uni[q]["product_group_name"]
    res["hybrid_vs_visual_item_changes_eval50"] = fix
    reg = {"metadata_items_removed": 0, "removed_label_ge1": 0, "removed_label0": 0, "removed_unknown": 0,
           "added_vs_metadata": 0, "added_label0": 0, "added_label_ge1": 0, "added_unknown": 0, "added_cross_group": 0, "removed_cross_group": 0}
    for q in queries:
        rem = [c for c in top["metadata"][q] if c not in top["hybrid"][q]]
        add = [c for c in top["hybrid"][q] if c not in top["metadata"][q]]
        reg["metadata_items_removed"] += len(rem); reg["added_vs_metadata"] += len(add)
        for c in rem:
            s = lab(q, c); reg["removed_label0" if s == 0 else "removed_label_ge1" if isinstance(s, int) else "removed_unknown"] += 1
            reg["removed_cross_group"] += uni[c]["product_group_name"] != uni[q]["product_group_name"]
        for c in add:
            s = lab(q, c); reg["added_label0" if s == 0 else "added_label_ge1" if isinstance(s, int) else "added_unknown"] += 1
            reg["added_cross_group"] += uni[c]["product_group_name"] != uni[q]["product_group_name"]
    res["hybrid_vs_metadata_item_changes_eval50"] = reg

    # ---------------- example selection (rule declared here, before rendering)
    tk = lambda q: hashlib.sha256(f"42:hybrid-example:{q}".encode()).hexdigest()  # noqa: E731
    cross = lambda m, q: sum(uni[c]["product_group_name"] != uni[q]["product_group_name"] for c in top[m][q])  # noqa: E731
    fixes = sorted(queries, key=lambda q: (-(cross("visual", q) - cross("hybrid", q)), tk(q)))
    worse = sorted(joint, key=lambda q: (mr("hybrid", q) - mr("metadata", q), tk(q)))
    res["examples"] = {
        "rule": "fix = largest drop in cross-group items Visual->Hybrid (proxy, all 50 queries); regression = lowest MeanRel(Hybrid)-MeanRel(Metadata) on the joint labeled subset; ties sha256('42:hybrid-example:'+q)",
        "fix_query": fixes[0], "fix_cross_group_visual_vs_hybrid": [cross("visual", fixes[0]), cross("hybrid", fixes[0])],
        "regression_query": worse[0] if worse else None,
        "regression_meanrel_hybrid_vs_metadata": [mr("hybrid", worse[0]), mr("metadata", worse[0])] if worse else None}

    # ---------------- annotation package for unlabeled Hybrid pairs (PENDING)
    pend = sorted({(q, c) for q in queries for c in top["hybrid"][q] if lab(q, c) == "unlabeled"})
    rng = random.Random(42)
    order = pend[:]; rng.shuffle(order)
    pkg = EV / "annotation_pending_hybrid_v1"
    pkg.mkdir(exist_ok=True)
    with open(pkg / "tasks_blinded.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["pair_id", "left_image_query", "right_image_candidate", "label_0_1_2_or_U"])
        for q, c in order:
            pid = "H" + hashlib.sha256(f"42:w9hyb:{q}:{c}".encode()).hexdigest()[:10]
            w.writerow([pid, f"dataset_sources/hm-dataset/images/{q[:3]}/{q}.jpg", f"dataset_sources/hm-dataset/images/{c[:3]}/{c}.jpg", ""])
    with open(pkg / "key_private.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["pair_id", "query_id", "candidate_id", "hybrid_rank", "config_version"])
        for q, c in pend:
            w.writerow(["H" + hashlib.sha256(f"42:w9hyb:{q}:{c}".encode()).hexdigest()[:10], q, c, top["hybrid"][q].index(c) + 1, "W9-HYBRID-MINMAX-v1"])
    res["annotation_package"] = {"pairs_pending": len(pend), "queries_affected": len({q for q, _ in pend}), "status": "PENDING — not annotated",
                                 "path": str(pkg.relative_to(ROOT))}
    (EV / "hybrid_evaluation_v1.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    json.dump({q: {m: top[m][q] for m in ("metadata", "visual", "hybrid")} for q in queries}, open(EV / "top5_three_methods_eval50.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("label_coverage_hybrid", "hybrid_item_provenance_eval50", "descriptive_metrics_joint_subset",
                                          "per_query_direction_joint_subset", "examples", "annotation_package")}, indent=1, ensure_ascii=False))
    print(json.dumps(res["overlap"]["eval50"], indent=1)); print(json.dumps(res["proxy"]["eval50"], indent=1))
    print(json.dumps(res["hybrid_vs_visual_item_changes_eval50"])); print(json.dumps(res["hybrid_vs_metadata_item_changes_eval50"]))


if __name__ == "__main__":
    main()
