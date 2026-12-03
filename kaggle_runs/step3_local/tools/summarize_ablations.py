"""Markdown tables for the step-3 frozen-head ablations (question-grouped split):
per-arm held-out step ROC-AUC / AP, the within-family Holm comparisons that
run_experiments' ablation_eval computes, and GSM8K BoN for the BCE and lr 3e-5 runs
(with the step-1 BoN of the same runs beside them).

    python kaggle_runs/step3_local/tools/summarize_ablations.py <eval_dir> <repo_root> <out.md>

<eval_dir> holds results_ablations/ and results_final_lr3e-5/.
"""
import csv, json, os, sys
EV, REPO, OUT = sys.argv[1:4]
AB = os.path.join(EV, "results_ablations")
S1 = os.path.join(REPO, "kaggle_runs", "step1", "output_local")
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
f4 = lambda x: "{0:.4f}".format(float(x))
pp = lambda x: "{0:.1f}".format(100 * float(x))
L = []

TITLES = {"loss_pqm_vs_bce": "PQM vs BCE (Holm family: same head)",
          "zeta": "zeta 2 / 4 / 8 (Holm family: same head)",
          "seeds": "seeds 42 / 43 / 44 (Holm family: same seed, i.e. head ranking within a seed)",
          "lr": "learning rate 3e-5 / 1e-4 / 3e-4 (Holm family: same head)"}
for name in ("loss_pqm_vs_bce", "zeta", "seeds", "lr"):
    d = json.load(open(os.path.join(AB, name + ".json")))
    L += ["\n#### {0}\n".format(TITLES[name]),
          "Held-out half of the new val: {0} trajectories, bootstrap {1}.\n".format(
              d["n_test_trajectories"], d["bootstrap_samples"]),
          "| arm | step ROC-AUC [95% CI] | AP [95% CI] |", "|---|---|---|"]
    for k, v in d["arms"].items():
        L.append("| {0} | {1} [{2}, {3}] | {4} [{5}, {6}] |".format(
            k, f4(v["roc_auc"]), f4(v["roc_auc_ci_low"]), f4(v["roc_auc_ci_high"]),
            f4(v["average_precision"]), f4(v["average_precision_ci_low"]),
            f4(v["average_precision_ci_high"])))
    L += ["\n| A | B | ROC-AUC A−B [95% CI] | p_Holm | AP A−B | p_Holm |", "|---|---|---|---|---|---|"]
    for r in rd(os.path.join(AB, name + "_pairwise_holm.csv")):
        if r["roc_auc_p_holm"] == "":
            continue  # pair outside every family: not tested
        star = lambda s: " *" if s == "True" else ""
        L.append("| {0} | {1} | {2:+.4f} [{3:+.4f}, {4:+.4f}] | {5}{6} | {7:+.4f} | {8}{9} |".format(
            r["arm_a"], r["arm_b"], float(r["roc_auc_diff"]), float(r["roc_auc_diff_ci_low"]),
            float(r["roc_auc_diff_ci_high"]), f4(r["roc_auc_p_holm"]), star(r["roc_auc_significant_holm"]),
            float(r["average_precision_diff"]), f4(r["average_precision_p_holm"]),
            star(r["average_precision_significant_holm"])))
    L.append("\n`*` = Holm-adjusted p < 0.05.")


def bon_table(path, title, old_path):
    rows = rd(path)
    old = {(r["head"], r["agg"], r["method"], r["k"]): r for r in rd(old_path)} if os.path.exists(old_path) else {}
    ref = {(r["head"], r["k"]): r for r in rows if r["method"] == "reference"}
    out = ["\n#### {0}\n".format(title),
           "References: " + "; ".join("k={0}: majority {1}, oracle {2}, random {3}".format(
               k, pp(ref[("majority_vote", k)]["accuracy"]), pp(ref[("oracle", k)]["accuracy"]),
               pp(ref[("random", k)]["accuracy"])) for k in ("4", "8", "16")) + " (accuracy %).\n",
           "| head | agg | method | " + " | ".join(
               "BoN@{0}: acc / diff vs majority [95% CI], p_Holm".format(k) for k in ("4", "8", "16"))
           + " | step-1 BoN@16 diff, p_Holm |", "|---|---|---|---|---|---|---|"]
    cnt = {"new": [[0, 0, 0], [0, 0, 0]], "old": [[0, 0, 0], [0, 0, 0]]}  # [better, worse] per k
    nsel = 0
    for r4 in [r for r in rows if r["method"] != "reference" and r["k"] == "4"]:
        nsel += 1
        cells = []
        for i, k in enumerate(("4", "8", "16")):
            key = (r4["head"], r4["agg"], r4["method"], k)
            r = next(x for x in rows if (x["head"], x["agg"], x["method"], x["k"]) == key)
            for tag, rr in (("new", r), ("old", old.get(key))):
                if rr and float(rr["p_holm_vs_majority"]) < 0.05:
                    cnt[tag][0 if float(rr["diff_vs_majority"]) > 0 else 1][i] += 1
            cells.append("{0} / {1:+.1f} [{2:+.1f}, {3:+.1f}], {4}".format(
                pp(r["accuracy"]), 100 * float(r["diff_vs_majority"]),
                100 * float(r["diff_vs_majority_ci_low"]), 100 * float(r["diff_vs_majority_ci_high"]),
                f4(r["p_holm_vs_majority"])))
        o = old.get((r4["head"], r4["agg"], r4["method"], "16"))
        out.append("| {0} | {1} | {2} | {3} | {4} |".format(
            r4["head"], r4["agg"], r4["method"], " | ".join(cells),
            "{0:+.1f}, {1}".format(100 * float(o["diff_vs_majority"]), f4(o["p_holm_vs_majority"])) if o else "–"))
    for tag, lab in (("new", "grouped split (this run)"), ("old", "step-1 run of the same config")):
        b, w = cnt[tag]
        out.append("\n{0}: of {1} selectors, Holm < 0.05 better than majority at k=4/8/16: "
                   "{2}/{3}/{4}; worse: {5}/{6}/{7}.".format(lab, nsel, b[0], b[1], b[2], w[0], w[1], w[2]))
    return out


L += bon_table(os.path.join(AB, "bon_bce", "bon_results.csv"),
               "GSM8K BoN, BCE heads (linear, mlp, attention) retrained on the grouped split",
               os.path.join(S1, "bon_bce", "bon_results.csv"))
L += bon_table(os.path.join(EV, "results_final_lr3e-5", "bon_results.csv"),
               "GSM8K BoN, lr 3e-5 heads retrained on the grouped split",
               os.path.join(S1, "bon_lr3e-5", "bon_results.csv"))

# Single-solution GSM8K (min aggregation) for the lr 3e-5 run
L += ["\n#### GSM8K single-solution, lr 3e-5 heads (min aggregation)\n",
      "| head | ROC-AUC | within-question ROC-AUC | step-1 ROC-AUC | step-1 within-question |", "|---|---|---|---|---|"]
for h in ["linear", "mlp", "cnn", "gru", "attention", "attention_pe"]:
    n = json.load(open(os.path.join(EV, "results_final_lr3e-5", h + "_single_metrics.json")))
    op = os.path.join(S1, "single_lr3e-5", "min", h + "_single_metrics.json")
    o = json.load(open(op)) if os.path.exists(op) else {}
    L.append("| {0} | {1} | {2} | {3} | {4} |".format(
        h, f4(n["single_eval_roc_auc"]), f4(n["single_eval_within_question_roc_auc"]),
        f4(o["single_eval_roc_auc"]) if o else "–", f4(o["single_eval_within_question_roc_auc"]) if o else "–"))

open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
