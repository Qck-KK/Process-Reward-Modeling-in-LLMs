"""Markdown tables for the step-3 evaluation (question-grouped split), with the old
(overlapping val / step-1 BoN) numbers beside them.

    python kaggle_runs/step3_local/tools/summarize_eval.py <new_results_root> <repo_root> <out.md>
"""
import csv, json, os, sys
NEW, REPO, OUT = sys.argv[1:4]
OLD = os.path.join(REPO, "results_final")
OLD_BON = os.path.join(REPO, "kaggle_runs", "step1", "output_local", "bon_final", "bon_results.csv")
HEADS = ["linear", "mlp", "cnn", "gru", "attention", "attention_pe"]
CAUSAL = ["cnn_causal", "gru_causal", "attention_causal", "attention_pe_causal"]
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
f4 = lambda x: "{0:.4f}".format(float(x))
pp = lambda x: "{0:.1f}".format(100 * float(x))
L = []

# 1. step metrics on the val split
new_ci = {r["head"]: r for r in rd(os.path.join(NEW, "results_final", "step_metrics_ci.csv"))}
old_ci = {r["head"]: r for r in rd(os.path.join(OLD, "step_metrics_ci.csv"))}
causal = json.load(open(os.path.join(NEW, "results_causal", "causal_vs_prefix.json")))["arms"]
L += ["#### Step-level metrics, held-out half of val (bootstrap 20,000)\n",
      "| head | new val ROC-AUC [95% CI] | new val AP [95% CI] | old val ROC-AUC (overlapping) | old val AP |",
      "|---|---|---|---|---|"]
for h in HEADS:
    n, o = new_ci[h], old_ci.get(h)
    L.append("| {0} | {1} [{2}, {3}] | {4} [{5}, {6}] | {7} | {8} |".format(
        h, f4(n["roc_auc"]), f4(n["roc_auc_ci_low"]), f4(n["roc_auc_ci_high"]),
        f4(n["average_precision"]), f4(n["average_precision_ci_low"]), f4(n["average_precision_ci_high"]),
        f4(o["roc_auc"]) if o else "–", f4(o["average_precision"]) if o else "–"))
for h in CAUSAL:
    a = causal[h]
    L.append("| {0} | {1} [{2}, {3}] | {4} [{5}, {6}] | – | – |".format(
        h, f4(a["roc_auc"]), f4(a["roc_auc_ci_low"]), f4(a["roc_auc_ci_high"]),
        f4(a["average_precision"]), f4(a["average_precision_ci_low"]), f4(a["average_precision_ci_high"])))
pw = rd(os.path.join(NEW, "results_final", "step_metrics_ci_pairwise_holm.csv"))
sig = [r for r in pw if r["roc_auc_significant_holm"] == "True"]
L.append("\nPairwise ROC-AUC (15 pairs of the 6 bidirectional heads), Holm-significant: {0}/15: {1}.\n".format(
    len(sig), "; ".join("{0} {1} {2} ({3:+.4f}, p_Holm {4})".format(
        r["head_a"], ">" if float(r["roc_auc_diff"]) > 0 else "<", r["head_b"],
        float(r["roc_auc_diff"]), f4(r["roc_auc_p_holm"])) for r in sig)))

# 2. causal vs prefix
L += ["#### Causal heads vs bidirectional heads scored on prefixes (step ROC-AUC, Holm family `prefix`)\n",
      "| pair | prefix ROC-AUC | causal ROC-AUC | diff causal − prefix [95% CI] | p_Holm |", "|---|---|---|---|---|"]
for r in rd(os.path.join(NEW, "results_causal", "causal_vs_prefix_pairwise_holm.csv")):
    if r["roc_auc_p_holm"] == "":
        continue
    a, b = r["arm_a"], r["arm_b"]
    L.append("| {0} vs {1} | {2} | {3} | {4:+.4f} [{5:+.4f}, {6:+.4f}] | {7} |".format(
        b, a, f4(causal[a]["roc_auc"]), f4(causal[b]["roc_auc"]), -float(r["roc_auc_diff"]),
        -float(r["roc_auc_diff_ci_high"]), -float(r["roc_auc_diff_ci_low"]), f4(r["roc_auc_p_holm"])))

# 3. solution level
L += ["\n#### Solution-level ROC-AUC (agg = min)\n",
      "| head | val solutions (new, n={0}) [95% CI] | GSM8K single_eval ROC-AUC new | within-question new | GSM8K ROC-AUC old (step 1) | within-question old (step 1) |".format(
          rd(os.path.join(NEW, "results_final", "single_indist_metrics.csv"))[0]["n_solutions"]),
      "|---|---|---|---|---|---|"]
ind = {(r["head"], r["agg"]): r for r in rd(os.path.join(NEW, "results_final", "single_indist_metrics.csv"))}
for h in HEADS:
    sn = json.load(open(os.path.join(NEW, "results_final", h + "_single_metrics.json")))
    so_p = os.path.join(REPO, "kaggle_runs", "step1", "output_local", "single_final", "min", h + "_single_metrics.json")
    so = json.load(open(so_p)) if os.path.exists(so_p) else {}
    r = ind[(h, "min")]
    L.append("| {0} | {1} [{2}, {3}] | {4} | {5} | {6} | {7} |".format(
        h, f4(r["roc_auc"]), f4(r["roc_auc_ci_low"]), f4(r["roc_auc_ci_high"]), f4(sn["single_eval_roc_auc"]),
        f4(sn["single_eval_within_question_roc_auc"]),
        f4(so["single_eval_roc_auc"]) if so else "–",
        f4(so["single_eval_within_question_roc_auc"]) if so else "–"))

# 4. BoN
def bon_table(path, title, old_path=None):
    rows = rd(path)
    old = {(r["head"], r["agg"], r["method"], r["k"]): r for r in rd(old_path)} if old_path else {}
    ref = {(r["head"], r["k"]): r for r in rows if r["method"] == "reference"}
    out = ["\n#### {0}\n".format(title),
           "References: " + "; ".join("k={0}: majority {1}, oracle {2}, random {3}".format(
               k, pp(ref[("majority_vote", k)]["accuracy"]), pp(ref[("oracle", k)]["accuracy"]),
               pp(ref[("random", k)]["accuracy"])) for k in ("4", "8", "16")) + " (accuracy %).\n",
           "| head | agg | method | " + " | ".join(
               "BoN@{0}: acc / diff vs majority [95% CI], p_Holm".format(k) for k in ("4", "8", "16"))
           + (" | old BoN@16 diff, p_Holm |" if old else " |"),
           "|---|---|---|---|---|---|" + ("---|" if old else "")]
    nsig = {k: 0 for k in ("4", "8", "16")}
    nbet = {k: 0 for k in ("4", "8", "16")}
    nsel = 0
    for r4 in [r for r in rows if r["method"] != "reference" and r["k"] == "4"]:
        nsel += 1
        cells = []
        for k in ("4", "8", "16"):
            r = next(x for x in rows if (x["head"], x["agg"], x["method"], x["k"]) ==
                     (r4["head"], r4["agg"], r4["method"], k))
            if float(r["p_holm_vs_majority"]) < 0.05:
                if float(r["diff_vs_majority"]) > 0:
                    nbet[k] += 1
                else:
                    nsig[k] += 1
            cells.append("{0} / {1:+.1f} [{2:+.1f}, {3:+.1f}], {4}".format(
                pp(r["accuracy"]), 100 * float(r["diff_vs_majority"]),
                100 * float(r["diff_vs_majority_ci_low"]), 100 * float(r["diff_vs_majority_ci_high"]),
                f4(r["p_holm_vs_majority"])))
        line = "| {0} | {1} | {2} | {3} |".format(r4["head"], r4["agg"], r4["method"], " | ".join(cells))
        if old:
            o = old.get((r4["head"], r4["agg"], r4["method"], "16"))
            line += " {0} |".format("{0:+.1f}, {1}".format(100 * float(o["diff_vs_majority"]),
                                                          f4(o["p_holm_vs_majority"])) if o else "–")
        out.append(line)
    out.append("\nWithin-run Holm < 0.05, of {0} selectors: significantly better than majority at "
               "k=4/8/16: {1}/{2}/{3}; significantly worse: {4}/{5}/{6}.".format(
                   nsel, nbet["4"], nbet["8"], nbet["16"], nsig["4"], nsig["8"], nsig["16"]))
    return out

L += bon_table(os.path.join(NEW, "results_final", "bon_results.csv"),
               "GSM8K BoN, bidirectional heads retrained on the grouped split (old = step-1 `final` run)",
               OLD_BON if os.path.exists(OLD_BON) else None)
L += bon_table(os.path.join(NEW, "results_causal", "bon", "bon_results.csv"),
               "GSM8K BoN, causal heads retrained on the grouped split")
open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("\n".join(L))
