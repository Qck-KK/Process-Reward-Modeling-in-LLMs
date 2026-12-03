"""Markdown tables from the step-1 outputs (BoN and single-solution)."""
import csv, glob, json, os, sys
OUT = sys.argv[1]
f = lambda x: "{0:.4f}".format(float(x))
pp = lambda x: "{0:.1f}".format(100 * float(x))
lines = []
holm = {(r["run"], r["head"], r["agg"], r["method"], r["k"]): r
        for r in csv.DictReader(open(os.path.join(OUT, "bon_holm_frozen_plus_lora.csv")))}
for run in ["final", "lr3e-5", "bce", "lora"]:
    rows = list(csv.DictReader(open(os.path.join(OUT, "bon_" + run, "bon_results.csv"))))
    ref = {(r["head"], r["k"]): r for r in rows if r["method"] == "reference"}
    lines.append("\n#### run `{0}`\n".format(run))
    lines.append("References: " + "; ".join(
        "k={0}: majority {1}, oracle {2}, random {3}".format(
            k, pp(ref[("majority_vote", k)]["accuracy"]), pp(ref[("oracle", k)]["accuracy"]),
            pp(ref[("random", k)]["accuracy"])) for k in ("4", "8", "16")) + " (accuracy %).\n")
    hdr = "| head | agg | method | " + " | ".join(
        "BoN@{0} acc / diff vs majority [95% CI], p_Holm".format(k) for k in ("4", "8", "16")) + " |"
    lines.append(hdr)
    lines.append("|---|---|---|---|---|---|")
    for r4 in [r for r in rows if r["method"] != "reference" and r["k"] == "4"]:
        cells = []
        for k in ("4", "8", "16"):
            r = next(x for x in rows if x["head"] == r4["head"] and x["agg"] == r4["agg"]
                     and x["method"] == r4["method"] and x["k"] == k)
            extra = ""
            hk = ({"final": "frozen", "lora": "lora"}.get(run), r["head"], r["agg"], r["method"], k)
            if hk in holm:
                extra = "; combined {0}".format("{0:.4f}".format(float(holm[hk]["p_holm_combined"])))
            cells.append("{0} / {1:+.1f} [{2:+.1f}, {3:+.1f}], {4:.4f}{5}".format(
                pp(r["accuracy"]), 100 * float(r["diff_vs_majority"]),
                100 * float(r["diff_vs_majority_ci_low"]), 100 * float(r["diff_vs_majority_ci_high"]),
                float(r["p_holm_vs_majority"]), extra))
        lines.append("| {0} | {1} | {2} | {3} |".format(r4["head"], r4["agg"], r4["method"],
                                                         " | ".join(cells)))
lines.append("\n#### single-solution (calibration half 0.5, split seed 42)\n")
lines.append("| run | head | agg | ROC-AUC | within-question ROC-AUC (n questions) | AP | n solutions |")
lines.append("|---|---|---|---|---|---|---|")
for run in ["final", "lr3e-5", "bce", "lora"]:
    for agg in ["min", "mean", "last"]:
        for p in sorted(glob.glob(os.path.join(OUT, "single_" + run, agg, "*_single_metrics.json"))):
            d = json.load(open(p))
            lines.append("| {0} | {1} | {2} | {3} | {4} ({5}) | {6} | {7} |".format(
                run, d["head"], agg, f(d["single_eval_roc_auc"]),
                f(d["single_eval_within_question_roc_auc"]),
                d["single_eval_within_question_n_questions"],
                f(d["single_eval_average_precision"]), d["n_solutions"]))
open(os.path.join(OUT, "..", "results_tables.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
