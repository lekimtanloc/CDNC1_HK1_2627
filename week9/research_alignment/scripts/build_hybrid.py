"""Week 9 research alignment — offline Hybrid (Visual + Metadata) rankings, config W9-HYBRID-MINMAX-v1.

Frozen week-7 inputs are only READ (protocol manifest verified first):
  visual   = cosine of the frozen L2 ResNet-50 embeddings (V-R50-FULLPAD, emb_9827845c81568f05.npy)
  metadata = unmodified M-ATTR-TFIDF-v1 score (week-7 functions), rounded to 9 digits as in week 7

Hybrid (declared before any label was looked at; no tuning):
  pool(q)   = all 145 representatives except those sharing q's product_code  (same pool as week 7)
  v'(q,c)   = min-max of visual cosine over pool(q)    (paper code: final_recommandation.min_max_normalize)
  m'(q,c)   = min-max of metadata score over pool(q)
  S(q,c)    = alpha * v' + (1 - alpha) * m',  alpha = 0.5 primary
  ranking   = round(S, 9) descending, ties -> ascending sha256('42:' + q + ':' + c)  (week-7 tie rule)
  constant score over the pool -> every normalised value = 1.0 (paper rule)
Controls: alpha = 0 must reproduce the metadata ranking, alpha = 1 the visual ranking (checked against the
frozen CSVs). Sensitivity alpha in {0.3, 0.7} is descriptive only.

Run from the research repo root:  python3 -I -B week9/research_alignment/scripts/build_hybrid.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "week7/src"))
sys.path.insert(0, str(ROOT / "week7/scripts"))
import extract_embeddings as X  # noqa: E402
import metadata_baseline as M  # noqa: E402
import protocol_lib as L  # noqa: E402

OUT = ROOT / "week9/research_alignment/evidence/hybrid_v1"
HM = ROOT / "week7/outputs/hm"
CONFIG_VERSION = "W9-HYBRID-MINMAX-v1"
PRIMARY_ALPHA = 0.5
ALPHAS = (0.0, 0.3, 0.5, 0.7, 1.0)
SEED = 42


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tie_key(q: str, c: str) -> str:
    return hashlib.sha256(f"{SEED}:{q}:{c}".encode()).hexdigest()


def minmax(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    if hi == lo:
        return np.ones_like(a, dtype=np.float64)
    return (a.astype(np.float64) - lo) / (hi - lo)


def rank(q: str, pool: list[str], score: np.ndarray) -> list[tuple[str, float]]:
    r = [round(float(s), 9) for s in score]
    order = sorted(range(len(pool)), key=lambda i: (-r[i], tie_key(q, pool[i])))
    return [(pool[i], r[i]) for i in order]


def components(ids, emb, rows, tfidf, by_id, q):
    qi = ids.index(q)
    pool = [c for c in ids if c[:7] != q[:7]]
    v = np.array([np.float32(emb[qi] @ emb[ids.index(c)]) for c in pool], dtype=np.float32)
    ms = {s["cand"]["article_id"]: round(s["score"], 9) for s in M.score_all(by_id[q], rows, tfidf)}
    m = np.array([ms[c] for c in pool], dtype=np.float64)
    return pool, v, m


def main() -> None:
    X.verify_protocol_manifest()
    man = json.loads((HM / "embeddings_manifest.json").read_text())
    cache = ROOT / man["cache_file"]
    assert sha(cache) == man["cache_file_sha256"]
    emb = np.load(cache)
    ids = man["article_ids_order"]
    rows = M.load_universe_with_desc()
    by_id = {r["article_id"]: r for r in rows}
    tfidf = L.tfidf_vectors({r["article_id"]: r["detail_desc"] for r in rows})

    frozen = {"visual": {}, "metadata": {}}
    for name, f in (("visual", "visual_top5.csv"), ("metadata", "metadata_top5.csv")):
        for r in csv.DictReader(open(HM / f, encoding="utf-8")):
            frozen[name].setdefault(r["query_id"], []).append((int(r["rank"]), r["candidate_id"]))
    frozen = {k: {q: [c for _, c in sorted(v)] for q, v in d.items()} for k, d in frozen.items()}
    queries = [r["article_id"] for r in csv.DictReader(open(HM / "query_manifest.csv", encoding="utf-8"))]

    rankings, comp_out = {}, {}
    for q in ids:
        pool, v, m = components(ids, emb, rows, tfidf, by_id, q)
        vn, mn = minmax(v), minmax(m)
        rankings[q] = {f"{a:.1f}": rank(q, pool, a * vn + (1 - a) * mn) for a in ALPHAS}
        # the visual control must use the exact week-7 float32 ordering
        comp_out[q] = {c: {"visual": float(v[i]), "metadata": float(m[i]), "visual_norm": round(float(vn[i]), 9),
                           "metadata_norm": round(float(mn[i]), 9)} for i, c in enumerate(pool)}

    # Controls: alpha 0 / 1 reproduce the frozen week-7 Top-5 for the 50 evaluation queries.
    ctrl = {"alpha0_vs_metadata_mismatch": [q for q in queries if [c for c, _ in rankings[q]["0.0"][:5]] != frozen["metadata"][q]],
            "alpha1_vs_visual_mismatch": [q for q in queries if [c for c, _ in rankings[q]["1.0"][:5]] != frozen["visual"][q]]}
    w8 = json.loads((ROOT.parent / "fashion-store-main/backend/src/research/week8.json").read_text())
    ctrl["alpha0_vs_week8_all145_mismatch"] = [q for q in ids if [c for c, _ in rankings[q]["0.0"][:5]] != [x["articleId"] for x in w8["rankings"][q]["metadata"]]]
    ctrl["alpha1_vs_week8_all145_mismatch"] = [q for q in ids if [c for c, _ in rankings[q]["1.0"][:5]] != [x["articleId"] for x in w8["rankings"][q]["visual"]]]
    assert not any(ctrl.values()), ctrl

    OUT.mkdir(parents=True, exist_ok=True)
    top = {q: {a: [{"articleId": c, "score": s} for c, s in r[:20]] for a, r in rk.items()} for q, rk in rankings.items()}
    (OUT / "hybrid_rankings_v1.json").write_text(json.dumps({
        "configVersion": CONFIG_VERSION, "primaryAlpha": PRIMARY_ALPHA, "alphas": [f"{a:.1f}" for a in ALPHAS],
        "normalization": "per-query min-max over the valid candidate pool (paper code min_max_normalize); constant -> 1.0",
        "formula": "S = alpha * v' + (1 - alpha) * m'; round 9; ties sha256('42:q:c') ascending",
        "rankingsTop20": top}, separators=(",", ":")))
    (OUT / "hybrid_components_v1.json").write_text(json.dumps(comp_out, separators=(",", ":")))
    with open(OUT / "hybrid_top5.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "candidate_id", "rank", "hybrid_score", "visual_cos", "metadata_score", "visual_norm", "metadata_norm",
                    "config_version", "alpha", "query_product_code", "candidate_product_code", "query_group", "candidate_group", "in_eval_queries"])
        for q in ids:
            for k, (c, s) in enumerate(rankings[q]["0.5"][:5], 1):
                cc = comp_out[q][c]
                w.writerow([q, c, k, f"{s:.9f}", f"{cc['visual']:.8f}", f"{cc['metadata']:.9f}", f"{cc['visual_norm']:.9f}", f"{cc['metadata_norm']:.9f}",
                            CONFIG_VERSION, "0.5", q[:7], c[:7], by_id[q]["product_group_name"], by_id[c]["product_group_name"], q in queries])
    inputs = {str(p.relative_to(ROOT)): sha(p) for p in (cache, HM / "embeddings_manifest.json", HM / "product_universe.csv", HM / "visual_top5.csv",
                                                          HM / "metadata_top5.csv", HM / "query_manifest.csv", HM / "protocol_manifest.json")}
    manifest = {"configVersion": CONFIG_VERSION, "createdUtc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "primaryAlpha": PRIMARY_ALPHA, "alphas": list(ALPHAS), "representatives": len(ids), "evalQueries": len(queries),
                "controls": {k: len(v) for k, v in ctrl.items()}, "inputsSha256": inputs, "scriptSha256": sha(Path(__file__)),
                "outputsSha256": {p.name: sha(p) for p in sorted(OUT.glob("hybrid_*")) if p.suffix in (".json", ".csv") and p.name != "manifest.json"},
                "python": sys.version.split()[0], "numpy": np.__version__}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"controls": manifest["controls"], "outputs": list(manifest["outputsSha256"])}, indent=1))


if __name__ == "__main__":
    main()
