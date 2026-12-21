"""Tables, figures and visual examples from results/ (metrics re-derived only with evaluator-v1/v2 functions)."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
H = Path(__file__).resolve().parent; R = H / "results"; T = H / "tables"; F = H / "figures"; T.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
ROOT = H.parents[1]; W7 = ROOT / "week7"; sys.path.insert(0, str(W7 / "src"))
import evaluate_recommendations as E1, evaluate_recommendations_v2 as E2  # noqa
r = json.loads((R / "results.json").read_text())
S = {"Gộp hai annotator (quy tắc v2)": r["primary"], "Chỉ Annotator_01": r["sensitivity"]["annotator_A_only"], "Chỉ Annotator_02": r["sensitivity"]["annotator_B_only"]}
M = ["P5", "MeanRel5", "NDCG5", "Hit5"]
def w(name, head, rows):
    with open(T / name, "w", newline="", encoding="utf-8") as f:
        x = csv.writer(f); x.writerow(head); x.writerows(rows)
w("../rq2_results.csv", ["label_setting", "metric", "n_queries", "resnet50", "metadata", "diff", "ci95_low", "ci95_high", "ci_excludes_0"],
  [[k, m, s["metrics"][m]["diff_visual_minus_metadata"]["n"], round(s["metrics"][m]["visual"]["mean"], 4), round(s["metrics"][m]["metadata"]["mean"], 4),
    round(s["metrics"][m]["diff_visual_minus_metadata"]["mean"], 4), round(s["metrics"][m]["diff_visual_minus_metadata"]["ci_low"], 4),
    round(s["metrics"][m]["diff_visual_minus_metadata"]["ci_high"], 4), s["metrics"][m].get("verdict_diff_excludes_zero")] for k, s in S.items() for m in M])
RQ1 = {"Gộp hai annotator (quy tắc v2)": r["primary"]["RQ1"], "Chỉ Annotator_01": r["RQ1_single_rater_sensitivity"]["annotator_01_only"],
       "Chỉ Annotator_02": r["RQ1_single_rater_sensitivity"]["annotator_02_only"]}
w("../rq1_results.csv", ["label_setting", "n_queries", "resnet50_P5", "random_anchor_rate_ge1", "delta", "ci95_low", "ci95_high"],
  [[k, v["n_queries"], round(v["visual_P5_mean"], 4), round(v["anchor_rate_mean"], 4), round(v["delta"]["mean"], 4), round(v["delta"]["ci_low"], 4), round(v["delta"]["ci_high"], 4)] for k, v in RQ1.items()])
w("../agreement.csv", ["subset", "n_pairs", "kappa_linear", "ci95_low", "ci95_high", "kappa_quadratic", "exact_agreement"],
  [[k, v["n_pairs"], round(v["kappa_linear"]["kappa"], 3), round(v["kappa_linear"]["ci_low"], 3), round(v["kappa_linear"]["ci_high"], 3), round(v["kappa_quadratic"]["kappa"], 3), round(v["raw_agreement"], 3)] for k, v in r["agreement"].items()])
ds = json.loads((R / "disagreement_summary.json").read_text())
w("agreement_by_group.csv", ["query_group", "n_pairs", "kappa_linear", "ci95_low", "ci95_high", "exact_agreement", "one_step", "two_step", "mean_A01", "mean_A02"],
  [[g, v["n_pairs"], round(v["kappa_linear"]["kappa"], 3), round(v["kappa_linear"]["ci_low"], 3), round(v["kappa_linear"]["ci_high"], 3), round(v["raw_agreement"], 3),
    ds["group"][g]["one_step"], ds["group"][g]["two_step"], round(ds["group"][g]["a01_mean"], 2), round(ds["group"][g]["a02_mean"], 2)] for g, v in ds["agreement_by_group"].items()])
w("disagreement_by_source.csv", ["pair_source", "n_pairs", "exact_agreement", "one_step", "two_step", "mean_A01", "mean_A02"],
  [[k, v["n"], round(v["agree_rate"], 3), v["one_step"], v["two_step"], round(v["a01_mean"], 2), round(v["a02_mean"], 2)] for k, v in ds["sources"].items()])
dist = []
for a, sname in (("annotator_01", "main"), ("annotator_02", "main"), ("annotator_01", "pilot"), ("annotator_02", "pilot")):
    lab = [x["label"] for x in csv.DictReader(open(H / "labels" / (f"{a}.csv" if sname == "main" else f"{a}_pilot.csv")))]
    dist.append([a, sname, len(lab)] + [lab.count(k) for k in ("0", "1", "2", "U")])
w("label_distribution.csv", ["annotator", "set", "n", "n0", "n1", "n2", "nU"], dist)
# per-group metrics for each label setting (same per-query function as the evaluator)
pm = json.loads((W7 / "outputs/evaluation_private/pool_manifest.json").read_text())
key = [x for x in csv.DictReader(open(W7 / "outputs/evaluation_private/annotation_key.csv")) if x["set"] == "main"]
Q = E1.load_queries(W7 / "outputs/hm/query_manifest.csv"); qt = E2.build_query_table(key, Q)
la = {p: v["label"] for p, v in E1.read_label_file(H / "labels/annotator_01.csv").items() if p != "__annotator__"}
lb = {p: v["label"] for p, v in E1.read_label_file(H / "labels/annotator_02.csv").items() if p != "__annotator__"}
pids = [p for t in qt.values() for p in t["pool"]]
final, _ = E2.aggregate_all_v2(pids, la, lb)
rows = []; grp_vals = {}
for name, tab in (("gop_hai_annotator", final), ("annotator_01_only", la), ("annotator_02_only", lb)):
    vals = E1.per_query_values(qt, tab); by = defaultdict(lambda: defaultdict(list))
    for q, v in vals.items():
        if v["visual"]["n_missing"] == 0 and v["metadata"]["n_missing"] == 0:
            for m in ("P5", "MeanRel5"):
                for meth in ("visual", "metadata"): by[Q[q]["group"]][(m, meth)].append(v[meth][m])
    for g in sorted(by):
        n = len(by[g][("P5", "visual")])
        rows.append([name, g, n] + [round(float(np.mean(by[g][(m, meth)])), 3) for m in ("P5", "MeanRel5") for meth in ("visual", "metadata")])
    grp_vals[name] = {g: by[g] for g in by}
w("per_group_metrics.csv", ["label_setting", "query_group", "n_queries_complete", "P5_resnet50", "P5_metadata", "MeanRel5_resnet50", "MeanRel5_metadata"], rows)
# ---- figures
cols = ["#1f4e79", "#7f7f7f", "#c55a11"]
fig, ax = plt.subplots(figsize=(7.5, 4.3))
for i, (name, s) in enumerate(S.items()):
    for j, m in enumerate(M):
        d = s["metrics"][m]["diff_visual_minus_metadata"]; y = j + (i - 1) * 0.22
        ax.errorbar(d["mean"], y, xerr=[[d["mean"] - d["ci_low"]], [d["ci_high"] - d["mean"]]], fmt="o", color=cols[i], capsize=3, label=name if j == 0 else None)
ax.axvline(0, color="black", lw=0.8); ax.set_yticks(range(4)); ax.set_yticklabels(M); ax.invert_yaxis()
ax.set_xlabel("ResNet-50 − metadata (CI 95%)"); ax.set_title("RQ2: chênh lệch ResNet-50 − metadata", fontsize=10)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False); fig.tight_layout(); fig.savefig(F / "fig1_rq2_diff.png", dpi=180); plt.close(fig)
fig, ax = plt.subplots(figsize=(6.5, 3.2))
for i, (name, v) in enumerate(RQ1.items()):
    d = v["delta"]; ax.errorbar(d["mean"], i, xerr=[[d["mean"] - d["ci_low"]], [d["ci_high"] - d["mean"]]], fmt="o", color=cols[i], capsize=3)
ax.set_yticks(range(3)); ax.set_yticklabels([f'{k}\n(n = {v["n_queries"]})' for k, v in RQ1.items()], fontsize=8); ax.invert_yaxis(); ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("P@5 ResNet-50 − tỷ lệ mốc ngẫu nhiên ≥ 1 (CI 95%)"); ax.set_title("RQ1: ResNet-50 so với mốc ngẫu nhiên", fontsize=10); fig.tight_layout(); fig.savefig(F / "fig2_rq1_delta.png", dpi=180); plt.close(fig)
cm = np.array(r["agreement"]["all_pool_pairs"]["confusion_rows_a1_cols_a2"])
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.9), gridspec_kw={"width_ratios": [1, 1.7]})
axs[0].imshow(cm, cmap="Blues")
for a in range(3):
    for b in range(3): axs[0].text(b, a, cm[a, b], ha="center", va="center", color="white" if cm[a, b] > 120 else "black")
axs[0].set_xticks(range(3)); axs[0].set_yticks(range(3)); axs[0].set_xlabel("Annotator_02"); axs[0].set_ylabel("Annotator_01")
axs[0].set_title(f'502 cặp, κ tuyến tính = {r["agreement"]["all_pool_pairs"]["kappa_linear"]["kappa"]:.2f}', fontsize=9)
g = ds["agreement_by_group"]; names = list(g); x = np.arange(len(names))
k = [g[n]["kappa_linear"]["kappa"] for n in names]; lo = [g[n]["kappa_linear"]["ci_low"] for n in names]; hi = [g[n]["kappa_linear"]["ci_high"] for n in names]
axs[1].bar(x, k, color="#1f4e79"); axs[1].errorbar(x, k, yerr=[np.array(k) - np.array(lo), np.array(hi) - np.array(k)], fmt="none", color="black", capsize=3)
axs[1].axhline(0.4, color="#c55a11", ls="--", lw=1); axs[1].text(len(names) - 0.5, 0.41, "ngưỡng 0,40", fontsize=7, color="#c55a11", ha="right")
axs[1].set_xticks(x); axs[1].set_xticklabels([n.replace("Garment ", "") for n in names], rotation=25, fontsize=8); axs[1].set_ylabel("κ tuyến tính (CI 95%)")
axs[1].set_title("Đồng thuận theo nhóm query", fontsize=9); fig.tight_layout(); fig.savefig(F / "fig3_agreement.png", dpi=180); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, name, title in ((axs[0], "annotator_01_only", "Annotator_01"), (axs[1], "annotator_02_only", "Annotator_02")):
    gv = grp_vals[name]; gs = sorted(gv); x = np.arange(len(gs))
    ax.bar(x - 0.2, [np.mean(gv[g][("MeanRel5", "visual")]) for g in gs], 0.4, color="#1f4e79", label="ResNet-50")
    ax.bar(x + 0.2, [np.mean(gv[g][("MeanRel5", "metadata")]) for g in gs], 0.4, color="#c55a11", label="Metadata")
    ax.set_xticks(x); ax.set_xticklabels([s.replace("Garment ", "") for s in gs], rotation=25, fontsize=8); ax.set_ylim(0, 2); ax.set_title(title, fontsize=9)
axs[0].set_ylabel("MeanRel@5"); axs[0].legend(fontsize=8); fig.suptitle("MeanRel@5 theo nhóm query (50 query)", fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig4_meanrel_by_group.png", dpi=180); plt.close(fig)
# ---- visual examples: query + ResNet-50 Top-5 with both label sources
vals_h = E1.per_query_values(qt, lb); vals_a = E1.per_query_values(qt, la)
cand = sorted(qt, key=lambda q: (vals_h[q]["visual"]["MeanRel5"] + vals_a[q]["visual"]["MeanRel5"]))
picks = {"tot": cand[-2:], "chua_tot": cand[:2]}
img = {x["pair_id"]: (x["query_image"], x["candidate_image"]) for x in csv.DictReader(open(W7 / "outputs/evaluation/annotation_tasks.csv"))}
ex_rows = []
for tag, qs in picks.items():
    fig, axs = plt.subplots(len(qs), 6, figsize=(11, 2.6 * len(qs)))
    for i, q in enumerate(qs):
        top = qt[q]["top5"]["visual"]
        axs[i, 0].imshow(Image.open(W7 / "outputs/evaluation" / img[top[0]][0])); axs[i, 0].set_title(f"Query ({Q[q]['group'].replace('Garment ', '')})", fontsize=8)
        for j, p in enumerate(top, 1):
            axs[i, j].imshow(Image.open(W7 / "outputs/evaluation" / img[p][1])); axs[i, j].set_title(f"#{j}  A01: {la[p]} · A02: {lb[p]}", fontsize=8)
            ex_rows.append([tag, q, Q[q]["group"], j, p, la[p], lb[p]])
        for a in axs[i]: a.axis("off")
    fig.suptitle(("Hai query có Top-5 ResNet-50 được chấm cao nhất" if tag == "tot" else "Top-5 ResNet-50 bị chấm thấp"), fontsize=10)
    fig.tight_layout(); fig.savefig(F / f"fig5_examples_{tag}.png", dpi=150); plt.close(fig)
w("visual_examples_labels.csv", ["example", "query_id", "group", "rank", "pair_id", "label_A01", "label_A02"], ex_rows)
print("done")
