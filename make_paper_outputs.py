# makes the paper tables and figures from the files in results/
# usage: python make_paper_outputs.py   (or: python make_paper_outputs.py <results_dir> <out_dir>)
import os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # hide "findfont" warnings

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "paper_outputs")
TAB, FIG, DAT = (os.path.join(OUT, d) for d in ("tables", "figures", "data"))
for d in (TAB, FIG, DAT):
    os.makedirs(d, exist_ok=True)

# read results/
def csv(name):
    return pd.read_csv(SRC / name)

ranks = csv("average_feature_ranks.csv").rename(columns={"Unnamed: 0": "feature"})
excess = csv("excess_with_range.csv")
agree = csv("harvard_agreement_results.csv")
noise = csv("performance_vs_consistency.csv")
pclass = csv("per_class_agreement.csv")
pconf = csv("per_class_confusion_vs_agreement.csv")
rules = csv("rules_direction_pairs.csv")
log = (SRC / "main_run.log").read_text(encoding="utf-8")

perf = {k: float(v) for k, v in re.findall(r"^(\w\w_(?:acc|balacc|f1|auc))\s+([\d.]+)", log, re.M)}
CLASSES = ["Normal", "Bipolar Type-1", "Bipolar Type-2", "Depression"]
conf = {}
for mdl in ("LR", "RF"):
    blk = re.search(rf"Confusion matrix, {mdl}.*?\n.*?\n((?:true .*\n){{4}})", log).group(1)
    conf[mdl] = np.array([[int(x) for x in re.findall(r"\s(\d+)", l)] for l in blk.strip().splitlines()])
rlog = (SRC / "rules_run.log").read_text(encoding="utf-8")

# fix the typos in the feature names (only for the tables)
FEAT = {"Optimisim": "Optimism", "Anorxia": "Anorexia", "Sleep dissorder": "Sleep disorder"}
fname = lambda s: FEAT.get(s, s)
COMP = {
    "Models differ, same method: SHAP  LR vs RF": ("Across models", "SHAP: LR vs RF"),
    "Models differ, same method: Perm  LR vs RF": ("Across models", "PI: LR vs RF"),
    "Methods differ, same model: LR  SHAP vs Perm": ("Across methods", "LR: SHAP vs PI"),
    "Methods differ, same model: RF  SHAP vs Perm": ("Across methods", "RF: SHAP vs PI"),
    "Stability across rounds: LR SHAP": ("Stability", "LR-SHAP"),
    "Stability across rounds: RF SHAP": ("Stability", "RF-SHAP"),
    "Stability across rounds: LR Perm": ("Stability", "LR-PI"),
    "Stability across rounds: RF Perm": ("Stability", "RF-PI"),
}
ORDER = list(COMP)
PCOMP = {"SHAP: LR vs RF": "SHAP: LR vs RF", "Perm: LR vs RF": "PI: LR vs RF", "LR: SHAP vs Perm": "LR: SHAP vs PI",
         "RF: SHAP vs Perm": "RF: SHAP vs PI", "stability LR-SHAP": "LR-SHAP", "stability RF-SHAP": "RF-SHAP",
         "stability LR-Perm": "LR-PI", "stability RF-Perm": "RF-PI"}

# latex / markdown helpers
def latex_table(df, caption, label, colfmt, header=None, notes=None, size=r"\small"):
    lines = [r"\begin{table}[t]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule"]
    lines += header if header else [" & ".join(df.columns) + r" \\"]
    lines.append(r"\midrule")
    for _, r in df.iterrows():
        if r.iloc[0] == "__MID__":
            lines.append(r"\midrule"); continue
        lines.append(" & ".join(str(v) for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        lines += [r"\par\smallskip", r"\begin{minipage}{0.95\linewidth}\footnotesize " + notes + r"\end{minipage}"]
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"

def esc(s):
    return str(s).replace("&", r"\&").replace("%", r"\%")

md = ["# Results tables (preview)\n", "LaTeX versions are in `tables/*.tex` (need `\\usepackage{booktabs}`). "
      "Values come unchanged from the result files in all.txt unless a note says they were derived.\n"]
def md_table(title, df, note=None):
    md.append(f"\n## {title}\n")
    md.append(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))
    if note:
        md.append(f"\n\n_{note}_\n")
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"

# Table 1: performance
ps = csv("performance_summary.csv").rename(columns={"Unnamed: 0": "metric"}).set_index("metric")
MET = [("acc", "Accuracy"), ("balacc", "Balanced accuracy"), ("f1", "Macro F1"), ("auc", "AUC (OvR)")]
rows = []
for m, nm in [("LR", "Logistic regression"), ("RF", "Random forest")]:
    row = {"Model": nm}
    for k, lab in MET:
        row[lab] = ps.loc[f"{m}_{k}", "mean"]; row[lab + " SD"] = ps.loc[f"{m}_{k}", "sd_over_rounds"]
    rows.append(row)
rows.append({"Model": "Chance level", "Accuracy": 0.25, "Balanced accuracy": 0.25, "Macro F1": np.nan, "AUC (OvR)": 0.50})
t1 = pd.DataFrame(rows)
t1.round(4).to_csv(os.path.join(TAB, "table1_model_performance.csv"), index=False)
fmt_sd = lambda r, lab: "--" if pd.isna(r[lab]) else (f"{r[lab]:.3f}" + ("" if pd.isna(r.get(lab + " SD")) else f" $\\pm$ {r[lab + ' SD']:.3f}"))
t1l = pd.DataFrame([[r.Model] + [fmt_sd(r, lab) for _, lab in MET] for _, r in t1.iterrows()], columns=["Model"] + [l for _, l in MET])
open(os.path.join(TAB, "table1_model_performance.tex"), "w", encoding="utf-8").write(latex_table(
    t1l, "Classification performance on the four-class diagnosis task (mean $\\pm$ SD over 50 test folds: stratified 5-fold cross-validation repeated 10 times).",
    "tab:performance", "lcccc",
    notes="AUC is one-vs-rest; F1 is macro-averaged. Chance level assumes four balanced classes (30/28/31/31 patients). "
          "SDs are over folds, which share training patients, so they understate the uncertainty of the mean."))
md_table("Table 1. Model performance (mean ± SD over 50 folds)", t1l.replace(r" \$\\pm\$ ", " ± ", regex=True))

# Table 3b: within-data correlation (script 03 part 1)
wd = csv("within_data_correlations.csv")
WLAB = {"LRvsRF_SHAP": ("Across models", "SHAP: LR vs RF", "Mean of LR and RF"), "LRvsRF_Perm": ("Across models", "PI: LR vs RF", "Mean of LR and RF"),
        "SHAPvsPerm_LR": ("Across methods", "LR: SHAP vs PI", "LR"), "SHAPvsPerm_RF": ("Across methods", "RF: SHAP vs PI", "RF"),
        "stability_LR_SHAP": ("Stability", "LR-SHAP", "LR"), "stability_RF_SHAP": ("Stability", "RF-SHAP", "RF"),
        "stability_LR_Perm": ("Stability", "LR-PI", "LR"), "stability_RF_Perm": ("Stability", "RF-PI", "RF")}
t3b = pd.DataFrame([{"Type": WLAB[r.consistency_measure][0], "Consistency measure": WLAB[r.consistency_measure][1],
                     "Balanced accuracy of": WLAB[r.consistency_measure][2], "Spearman r": r.spearman_r, "Folds": r.n_rounds} for _, r in wd.iterrows()])
t3b.to_csv(os.path.join(TAB, "table3b_within_data_correlation.csv"), index=False)
lt, prev = [], None
for _, r in t3b.iterrows():
    if prev and r.Type != prev:
        lt.append(["__MID__", "", "", ""])
    lt.append([r.Type if r.Type != prev else "", r["Consistency measure"], r["Balanced accuracy of"], f"{r['Spearman r']:+.3f}"])
    prev = r.Type
open(os.path.join(TAB, "table3b_within_data_correlation.tex"), "w", encoding="utf-8").write(latex_table(
    pd.DataFrame(lt), "Within the real data: rank correlation between a fold's balanced accuracy and the consistency of its explanations (50 folds).",
    "tab:within", "lllc", header=[r"Type & Consistency measure & Balanced accuracy of & Spearman $r$ \\"],
    notes=r"Fold balanced accuracy only ranges from 0.79 to 0.98, so this tests a narrow performance range; Table~\ref{tab:noise} widens it by adding label noise. "
          r"Folds share patients, so the 50 values are not independent and no $p$-values are given."))
_md3b = lambda: md_table("Table 3b. Within-data correlation: fold performance vs fold consistency", t3b,
         "Fold balanced accuracy ranges only 0.79–0.98. Folds are not independent, so no p-values.")


# Table 2: agreement vs null
ag = agree[agree["data"] == "REAL labels"].set_index("comparison")
ex = excess.set_index("comparison")
rows = []
for grp in ["Across models", "Across methods", "Stability"]:
    for c in [c for c in ORDER if COMP[c][0] == grp]:
        a, e = ag.loc[c], ex.loc[c]
        rows.append({"group": grp, "comparison": COMP[c][1],
                     "spearman_real": a.spearman, "spearman_round_lo": a.spearman_lo, "spearman_round_hi": a.spearman_hi,
                     "spearman_null_mean": e.spearman_null_mean, "spearman_null_min": e.spearman_null_min, "spearman_null_max": e.spearman_null_max,
                     "spearman_excess": e.spearman_excess, "spearman_above_all_nulls": e.spearman_real_above_all_nulls,
                     "top5_real": a.jaccard_top5, "top5_null_mean": e.jaccard_top5_null_mean, "top5_null_min": e.jaccard_top5_null_min,
                     "top5_null_max": e.jaccard_top5_null_max, "top5_excess": e.jaccard_top5_excess,
                     "top5_above_all_nulls": e.jaccard_top5_real_above_all_nulls})
t2 = pd.DataFrame(rows)
t2.to_csv(os.path.join(TAB, "table2_agreement_vs_null.csv"), index=False)
star = lambda b: r"$^{\dagger}$" if str(b) == "True" else ""
lt, prev = [], None
for _, r in t2.iterrows():
    if prev and r.group != prev:
        lt.append(["__MID__"] + [""] * 7)
    first = r.group if r.group != prev else ""
    lt.append([first, r.comparison,
               f"{f2(r.spearman_real)} [{f2(r.spearman_round_lo)}, {f2(r.spearman_round_hi)}]",
               f"{f2(r.spearman_null_mean)} [{f2(r.spearman_null_min)}, {f2(r.spearman_null_max)}]",
               f"{r.spearman_excess:+.2f}{star(r.spearman_above_all_nulls)}",
               f2(r.top5_real), f"{f2(r.top5_null_mean)} [{f2(r.top5_null_min)}, {f2(r.top5_null_max)}]",
               f"{r.top5_excess:+.2f}{star(r.top5_above_all_nulls)}"])
    prev = r.group
lt.append(["__MID__"] + [""] * 7)
lt.append(["Random rankings", "chance (17 features)", "0.00", "--", "--", "0.19", "--", "--"])
t2l = pd.DataFrame(lt)
hdr = [r" & & \multicolumn{3}{c}{Spearman $\rho$ (full ranking)} & \multicolumn{3}{c}{Top-5 Jaccard} \\",
       r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
       r"Type & Comparison & Real [2.5--97.5\%] & Null mean [min, max] & Excess & Real & Null mean [min, max] & Excess \\"]
open(os.path.join(TAB, "table2_agreement_vs_null.tex"), "w", encoding="utf-8").write(latex_table(
    t2l, "Agreement between feature-importance explanations with the real labels and with shuffled labels (null).",
    "tab:agreement", "llcccccc", header=hdr, size=r"\scriptsize",
    notes=r"PI = permutation importance. Real values: mean over 50 folds (stability: 400 sampled fold pairs); brackets give the 2.5th--97.5th "
          r"percentile over folds, which share patients and are not confidence intervals. Null: 20 label permutations of 10 folds each; "
          r"brackets give the range of the 20 permutation means. Excess = real $-$ null mean. "
          r"$^{\dagger}$ real value exceeds all 20 null values (permutation $p \le 0.048$)."))
t2m = pd.DataFrame([dict(zip(["Type", "Comparison", "Spearman real [2.5–97.5%]", "Spearman null mean [min, max]", "Spearman excess",
                              "Top-5 real", "Top-5 null mean [min, max]", "Top-5 excess"],
                             [str(v).replace(r"$^{\dagger}$", " †") for v in row])) for row in lt if row[0] != "__MID__"])
md_table("Table 2. Explanation agreement vs the shuffled-label null", t2m,
         "† real value above all 20 null permutations (p ≤ 0.048). Brackets on real values are fold-to-fold spread, not CIs.")

# Table 3: label noise
t3 = noise.rename(columns={"label_noise": "Labels re-shuffled", "balanced_acc": "Balanced accuracy", "LRvsRF_SHAP": "SHAP: LR vs RF",
                           "LRvsRF_Perm": "PI: LR vs RF", "SHAPvsPerm": "SHAP vs PI", "stability_SHAP": "Stability SHAP",
                           "stability_Perm": "Stability PI"})
t3.to_csv(os.path.join(TAB, "table3_label_noise.csv"), index=False)
t3l = t3.copy()
t3l["Labels re-shuffled"] = t3l["Labels re-shuffled"].map(lambda v: f"{int(v * 100)}\\%")
for c in t3l.columns[1:]:
    t3l[c] = t3l[c].map(f2)
hdr3 = [r"Labels & Balanced & \multicolumn{3}{c}{Agreement (Spearman $\rho$)} & \multicolumn{2}{c}{Stability (Spearman $\rho$)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
        r"re-shuffled & accuracy & SHAP: LR vs RF & PI: LR vs RF & SHAP vs PI & SHAP & PI \\"]
open(os.path.join(TAB, "table3_label_noise.tex"), "w", encoding="utf-8").write(latex_table(
    t3l, "Predictive performance and explanation consistency when a growing share of labels is re-shuffled.",
    "tab:noise", "ccccccc", header=hdr3,
    notes=r"0\% = real labels (50 folds); other levels use 10 folds each, with a single noise draw per level. 100\% = fully shuffled labels. "
          r"Balanced accuracy and SHAP-vs-PI agreement are averaged over LR and RF; stability is averaged over the two models and is the "
          r"mean Spearman correlation of a fold's ranking with every other fold."))
t3m = t3.copy(); t3m["Labels re-shuffled"] = t3m["Labels re-shuffled"].map(lambda v: f"{int(v*100)}%")
md_table("Table 3. Label-noise degradation", t3m)
_md3b()

# Table 4: expert rules
nums = lambda pat: [float(x) for x in re.search(pat, rlog).groups()]
lr = nums(r"LR\s+real labels: ([\d.]+)\s+\(range over rounds ([\d.]+)-([\d.]+)\)\s+\|\s+shuffled-labels control: ([\d.]+)\s+\(range over rounds ([\d.]+)-([\d.]+)\)")
rf = nums(r"RF\s+real labels: ([\d.]+)\s+\(range over rounds ([\d.]+)-([\d.]+)\)\s+\|\s+shuffled-labels control: ([\d.]+)\s+\(range over rounds ([\d.]+)-([\d.]+)\)")
lrrf = nums(r"real labels: ([\d.]+)\s+\(range over rounds ([\d.]+)-([\d.]+)\)\s+\|\s+shuffled: ([\d.]+)\s+\(range over rounds ([\d.]+)-([\d.]+)\)")
both90 = int(((rules["LR_matches_rule_%"] >= 90) & (rules["RF_matches_rule_%"] >= 90)).sum())
contra = int(((rules["LR_matches_rule_%"] < 50) | (rules["RF_matches_rule_%"] < 50)).sum())
t4 = pd.DataFrame([
    {"Measure": "SHAP direction matches expert rule, LR", "Real labels": lr[0], "Real range": f"{lr[1]:.2f}–{lr[2]:.2f}", "Shuffled labels": lr[3], "Shuffled range": f"{lr[4]:.2f}–{lr[5]:.2f}"},
    {"Measure": "SHAP direction matches expert rule, RF", "Real labels": rf[0], "Real range": f"{rf[1]:.2f}–{rf[2]:.2f}", "Shuffled labels": rf[3], "Shuffled range": f"{rf[4]:.2f}–{rf[5]:.2f}"},
    {"Measure": "LR and RF SHAP directions agree", "Real labels": lrrf[0], "Real range": f"{lrrf[1]:.2f}–{lrrf[2]:.2f}", "Shuffled labels": lrrf[3], "Shuffled range": f"{lrrf[4]:.2f}–{lrrf[5]:.2f}"},
])
t4.to_csv(os.path.join(TAB, "table4_expert_rule_alignment.csv"), index=False)
t4l = pd.DataFrame([[esc(r.Measure), f"{r['Real labels']:.2f} ({r['Real range'].replace('–', '--')})",
                     f"{r['Shuffled labels']:.2f} ({r['Shuffled range'].replace('–', '--')})"] for _, r in t4.iterrows()])
open(os.path.join(TAB, "table4_expert_rule_alignment.tex"), "w", encoding="utf-8").write(latex_table(
    t4l, "Agreement of SHAP effect directions with the symptom directions of the expert rule system (Zolfagharnasab et al., 2025), over 37 (class, symptom) pairs.",
    "tab:rules", "lcc", header=[r"Measure & Real labels (range) & Shuffled labels (range) \\"],
    notes=rf"Share of the 37 pairs with an explicit rule direction, per cross-validation fold (mean and range over folds); 0.50 = coin flip. "
          rf"The rules match the raw-data direction in 22 of 22 pairs with a clear prevalence difference ($\ge 0.15$). "
          rf"Both models match the rule in $\ge 90\%$ of folds for {both90} of 37 pairs; at least one model contradicts it in most folds for {contra} pairs. "
          r"Per-pair values: Table~\ref{tab:rules-pairs} and Figure~\ref{fig:rules}."))
md_table("Table 4. Expert-rule direction alignment (summary)", t4,
         f"37 pairs with an explicit rule. Rules match raw data in 22/22 pairs with a clear difference. Both models ≥90% match: {both90}/37; at least one model <50%: {contra}/37.")

# Table S1: every rule pair
t4b = rules.copy()
t4b["symptom"] = t4b["symptom"].map(fname)
t4b["Rule direction"] = t4b["expert_sign"].map({1: "present", -1: "absent"})
t4b = t4b[["class", "symptom", "Rule direction", "raw_data_diff", "LR_matches_rule_%", "RF_matches_rule_%"]]
t4b.columns = ["Class", "Symptom", "Rule direction", "Raw prevalence difference", "LR match (% of folds)", "RF match (% of folds)"]
t4b.to_csv(os.path.join(TAB, "tableS1_rule_pairs.csv"), index=False)
lt, prev = [], None
for _, r in t4b.iterrows():
    if prev and r.Class != prev:
        lt.append(["__MID__"] + [""] * 5)
    flag = lambda v: rf"\textbf{{{v}}}" if v < 50 else str(v)
    lt.append([r.Class if r.Class != prev else "", esc(r.Symptom), r["Rule direction"], f"{r['Raw prevalence difference']:+.2f}",
               flag(r["LR match (% of folds)"]), flag(r["RF match (% of folds)"])])
    prev = r.Class
open(os.path.join(TAB, "tableS1_rule_pairs.tex"), "w", encoding="utf-8").write(latex_table(
    pd.DataFrame(lt), "Per-pair agreement between SHAP effect direction and the expert rule.", "tab:rules-pairs", "lllccc",
    header=[r"Class & Symptom & Rule: symptom & Raw prevalence & LR match & RF match \\",
            r" & & supports class if & difference & (\% folds) & (\% folds) \\"], size=r"\scriptsize",
    notes=r"Raw prevalence difference: share of patients with the symptom in the class minus in the other classes (positive = more common in the class). "
          r"Bold: the model contradicts the rule in most folds ($<50\%$). Three (class, symptom) pairs have no rule and are omitted."))
md_table("Table S1. Expert-rule alignment per (class, symptom) pair", t4b)

# Table 5: per class
P = {m: np.diag(conf[m]) / conf[m].sum(axis=0) for m in conf}
R_ = {m: np.diag(conf[m]) / conf[m].sum(axis=1) for m in conf}
F = {m: 2 * P[m] * R_[m] / (P[m] + R_[m]) for m in conf}
pc = pconf.set_index("class")
t5 = pd.DataFrame([{"Class": c, "n": n,
                    "LR precision": P["LR"][i], "LR recall": R_["LR"][i], "LR F1": F["LR"][i],
                    "RF precision": P["RF"][i], "RF recall": R_["RF"][i], "RF F1": F["RF"][i],
                    "Confusion rate": pc.loc[c, "confusion_rate"], "Most confused with": pc.loc[c, "most_confused_with"],
                    "Mean excess agreement (Spearman)": pc.loc[c, "mean_excess_agreement_spearman"]}
                   for i, (c, n) in enumerate(zip(CLASSES, [30, 28, 31, 31]))])
t5.round(3).to_csv(os.path.join(TAB, "table5_per_class.csv"), index=False)
t5l = pd.DataFrame([[r.Class, r.n, f2(r["LR precision"]), f2(r["LR recall"]), f2(r["LR F1"]), f2(r["RF precision"]), f2(r["RF recall"]),
                     f2(r["RF F1"]), f2(r["Confusion rate"]), r["Most confused with"], f2(r["Mean excess agreement (Spearman)"])] for _, r in t5.iterrows()])
hdr5 = [r" & & \multicolumn{3}{c}{Logistic regression} & \multicolumn{3}{c}{Random forest} & & & Mean excess \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Class & $n$ & Prec. & Rec. & F1 & Prec. & Rec. & F1 & Confusion rate & Most confused with & agreement \\"]
open(os.path.join(TAB, "table5_per_class.tex"), "w", encoding="utf-8").write(latex_table(
    t5l, "Per-class classification results and excess explanation agreement.", "tab:perclass", "lcccccccccc", header=hdr5, size=r"\scriptsize",
    notes=r"Precision, recall and F1 computed from the confusion matrices pooled over the 50 test folds (each patient appears 10 times). "
          r"Confusion rate: share of the class's test predictions (LR and RF pooled) assigned to another class. "
          r"Mean excess agreement: mean over the eight per-class comparisons of real minus null-mean Spearman $\rho$ (Table~\ref{tab:perclass-agree}). "
          r"Across the four classes, confusion rate and excess agreement have rank correlation $-0.40$ (four points; descriptive only)."))
md_table("Table 5. Per-class results", t5.round(3), "Precision and F1 derived here from the pooled confusion matrices; recall matches the saved per-class file.")

# Table 6: per-class agreement
sp = pclass[pclass["metric"].str.endswith("spearman")].copy()
sp["comp"] = sp["metric"].str.replace(" | spearman", "", regex=False).map(PCOMP)
compord = ["SHAP: LR vs RF", "PI: LR vs RF", "LR: SHAP vs PI", "RF: SHAP vs PI", "LR-SHAP", "RF-SHAP", "LR-PI", "RF-PI"]
t6 = sp.pivot(index="comp", columns="class", values="excess").loc[compord, CLASSES]
t6r = sp.pivot(index="comp", columns="class", values="real").loc[compord, CLASSES]
t6s = sp.pivot(index="comp", columns="class", values="real_above_all_nulls").loc[compord, CLASSES]
out6 = sp[["class", "comp", "real", "null_mean", "null_min", "null_max", "excess", "real_above_all_nulls"]]
out6.to_csv(os.path.join(TAB, "table6_per_class_agreement.csv"), index=False)
lt = []
grp = {"SHAP: LR vs RF": "Across models", "LR: SHAP vs PI": "Across methods", "LR-SHAP": "Stability"}
for c in compord:
    if c in grp and c != "SHAP: LR vs RF":
        lt.append(["__MID__"] + [""] * 5)
    lt.append([grp.get(c, ""), c] + [f"{t6r.loc[c, k]:.2f} ({t6.loc[c, k]:+.2f}){'' if str(t6s.loc[c, k]) == 'True' else '$^{*}$'}" for k in CLASSES])
open(os.path.join(TAB, "table6_per_class_agreement.tex"), "w", encoding="utf-8").write(latex_table(
    pd.DataFrame(lt), r"Per-class explanation agreement: real Spearman $\rho$ (excess over the shuffled-label null mean).", "tab:perclass-agree",
    "llcccc", header=[r"Type & Comparison & " + " & ".join(CLASSES) + r" \\"], size=r"\scriptsize",
    notes=r"Class-specific explanations: per-class SHAP and one-vs-rest AUC-drop permutation importance. Null: 20 label permutations. "
          r"$^{*}$ real value does not exceed all 20 null values."))
t6m = pd.DataFrame([[r[1]] + [str(v).replace("$^{*}$", " *") for v in r[2:]] for r in lt if r[0] != "__MID__"], columns=["Comparison"] + CLASSES)
md_table("Table 6. Per-class agreement: real Spearman (excess over null)", t6m, "* real value not above all 20 nulls.")

# Table S2: feature ranks
ts2 = ranks.copy(); ts2["feature"] = ts2["feature"].map(fname)
ts2.columns = ["Feature", "LR-SHAP", "RF-SHAP", "LR-PI", "RF-PI"]
ts2.to_csv(os.path.join(TAB, "tableS2_feature_ranks.csv"), index=False)
ts2l = ts2.copy(); ts2l["Feature"] = ts2l["Feature"].map(esc)
for c in ts2l.columns[1:]:
    ts2l[c] = ts2l[c].map(lambda v: f"{v:.1f}")
open(os.path.join(TAB, "tableS2_feature_ranks.tex"), "w", encoding="utf-8").write(latex_table(
    ts2l, "Average importance rank of each symptom (1 = most important; mean over 50 folds).", "tab:ranks", "lcccc", size=r"\scriptsize",
    notes="Sorted by LR-SHAP rank. PI = permutation importance."))
md_table("Table S2. Average feature rank", ts2)
open(os.path.join(OUT, "tables_preview.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")

# Figures
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
MM = 1 / 25.4
W2, W1 = 180 * MM, 88 * MM
INK, INK2, GRID = "#000000", "#4d4d4d", "#d9d9d9"
BLUE, VERM, GREEN, PURPLE, ORANGE = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"
NULLC, NULLM = "#bdbdbd", "#525252"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.0, "legend.frameon": False, "legend.handlelength": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 150})
def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=600)
    plt.close(fig)
def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")
seq = plt.get_cmap("Blues")
div = plt.get_cmap("RdBu")
def txtcol(rgba):  # white text on dark cells
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else INK

# Figure 1: agreement vs null
fig, axes = plt.subplots(1, 2, figsize=(W2, 72 * MM), sharey=True)
labels = [COMP[c][1] for c in ORDER]
ypos = np.arange(len(ORDER))[::-1].astype(float)
ypos[4:] -= 0.8; ypos[:2] += 0.8
for k, (ax, m, chance, xl) in enumerate(zip(axes, ["spearman", "jaccard_top5"], [0.0, 0.19],
                                             ["Spearman's $\\rho$ (full 17-feature ranking)", "Jaccard index (top-5 features)"])):
    for y, c in zip(ypos, ORDER):
        e, a = ex.loc[c], ag.loc[c]
        ax.add_patch(plt.Rectangle((e[f"{m}_null_min"], y - 0.17), e[f"{m}_null_max"] - e[f"{m}_null_min"], 0.34,
                                   fc=NULLC, ec="none", zorder=1))
        ax.plot([e[f"{m}_null_mean"]] * 2, [y - 0.17, y + 0.17], color=NULLM, lw=1.2, zorder=2)
        ax.errorbar(a[m], y, xerr=[[a[m] - a[f"{m}_lo"]], [a[f"{m}_hi"] - a[m]]], fmt="o", ms=3.6, color=BLUE,
                    mfc=BLUE, mec=BLUE, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=3)
    ax.axvline(chance, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_xlim(-0.25 if m == "spearman" else 0, 1.0)
    ax.set_ylim(ypos.min() - 0.7, ypos.max() + 0.9)
    ax.set_xlabel(xl)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    panel(ax, "ab"[k], x=0.0, y=1.0)
axes[0].set_yticks(ypos, labels)
for y, g in [(ypos[0], "Across models"), (ypos[2], "Across methods"), (ypos[4], "Stability across folds")]:
    axes[0].text(-0.03, y + 0.55, g, ha="right", va="center", fontsize=7, fontweight="bold", transform=axes[0].get_yaxis_transform())
handles = [Line2D([], [], marker="o", color=BLUE, ms=3.6, lw=0.8, label="Real labels: mean and 2.5–97.5th percentile over folds"),
           Patch(fc=NULLC, ec="none", label="Shuffled-label null: range of 20 permutations"),
           Line2D([], [], color=NULLM, lw=1.2, marker="|", ms=7, ls="none", label="Null mean"),
           Line2D([], [], color=INK2, lw=0.6, ls=(0, (3, 2)), label="Two random rankings")]
fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.005), columnspacing=1.4)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.5)
save(fig, "fig1_agreement_vs_null")

# Figure 2: label noise
x = noise["label_noise"] * 100
fig, axes = plt.subplots(1, 3, figsize=(W2, 55 * MM), sharex=True)
lk = dict(lw=1.0, marker="o", ms=3.2)
ax = axes[0]
ax.plot(x, noise["balanced_acc"], color=INK, **lk)
ax.axhline(0.25, color=INK2, lw=0.6, ls=(0, (3, 2))); ax.text(0, 0.22, "Chance", fontsize=6.5, color=INK2, ha="left", va="top")
ax.set_ylim(0, 1.0); ax.set_ylabel("Balanced accuracy")
ax = axes[1]
for col, colr, mk, lab in [("LRvsRF_SHAP", BLUE, "o", "SHAP: LR vs RF"), ("LRvsRF_Perm", VERM, "s", "PI: LR vs RF"), ("SHAPvsPerm", GREEN, "^", "SHAP vs PI")]:
    ax.plot(x, noise[col], color=colr, lw=1.0, marker=mk, ms=3.2, label=lab)
ax.set_ylabel("Agreement (Spearman's $\\rho$)")
ax.legend(loc="lower left", handlelength=1.8)
ax = axes[2]
for col, colr, mk, lab in [("stability_SHAP", BLUE, "o", "SHAP"), ("stability_Perm", VERM, "s", "PI")]:
    ax.plot(x, noise[col], color=colr, lw=1.0, marker=mk, ms=3.2, label=lab)
ax.set_ylabel("Stability (Spearman's $\\rho$)")
ax.legend(loc="lower left", handlelength=1.8)
for k, ax in enumerate(axes):
    if k:
        ax.axhline(0, color=INK2, lw=0.5); ax.set_ylim(-0.25, 1.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_xlim(-5, 105)
    ax.set_xlabel("Labels re-shuffled (%)")
    panel(ax, "abc"[k], x=-0.2, y=1.0)
fig.tight_layout(w_pad=3.0)
save(fig, "fig2_label_noise")

# Figure 3: expert rules
syms = list(dict.fromkeys(rules["symptom"]))
fig, axes = plt.subplots(2, 1, figsize=(W2, 92 * MM), sharex=True)
for k, (ax, mdl) in enumerate(zip(axes, ["LR", "RF"])):
    M = np.full((len(CLASSES), len(syms)), np.nan)
    sign = np.zeros_like(M)
    for _, r in rules.iterrows():
        M[CLASSES.index(r["class"]), syms.index(r.symptom)] = r[f"{mdl}_matches_rule_%"]
        sign[CLASSES.index(r["class"]), syms.index(r.symptom)] = r.expert_sign
    im = ax.imshow(np.ma.masked_invalid(M), cmap=div, vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="#f2f2f2", ec="#c8c8c8", hatch="////", lw=0))
                ax.text(j, i, "No rule", ha="center", va="center", fontsize=6, color=INK2,
                        bbox=dict(fc="#f2f2f2", ec="none", pad=0.6))
            else:
                v = int(M[i, j])
                ax.text(j, i, f"{v} ({'+' if sign[i, j] > 0 else '−'})", ha="center", va="center", fontsize=6,
                        color=txtcol(div(v / 100)))
    ax.set_xticks(np.arange(len(syms) + 1) - .5, minor=True); ax.set_yticks(np.arange(5) - .5, minor=True)
    ax.grid(which="minor", color="white", lw=1.0); ax.tick_params(which="minor", length=0)
    ax.set_yticks(range(4), ["Normal", "Bipolar I", "Bipolar II", "Depression"]); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel({"LR": "Logistic regression", "RF": "Random forest"}[mdl], fontsize=7, labelpad=4)
    panel(ax, "ab"[k], x=-0.005, y=1.01)
axes[1].set_xticks(range(len(syms)), [fname(s) for s in syms], rotation=35, ha="right", rotation_mode="anchor")
cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.015, ticks=[0, 25, 50, 75, 100])
cb.set_label("Folds in which the SHAP direction matches the rule (%)", fontsize=6.5); cb.outline.set_linewidth(0.4)
cb.ax.tick_params(labelsize=6.5, width=0.4, length=2)
save(fig, "fig3_expert_rule_alignment")

# Figure 4: per class
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W2, 62 * MM), gridspec_kw={"width_ratios": [1.55, 1]})
vals = t6.values.astype(float)
im = ax.imshow(vals, cmap=seq, vmin=0, vmax=0.75, aspect="auto")
for i in range(t6.shape[0]):
    for j in range(t6.shape[1]):
        v = vals[i, j]; above = str(t6s.values[i, j]) == "True"
        ax.text(j, i, f"{v:.2f}{'' if above else '*'}", ha="center", va="center", fontsize=6.5, color=txtcol(seq(v / 0.75)))
ax.set_xticks(range(4), ["Normal", "Bipolar I", "Bipolar II", "Depression"])
ax.set_yticks(range(8), compord); ax.tick_params(length=0)
ax.set_xticks(np.arange(5) - .5, minor=True); ax.set_yticks(np.arange(9) - .5, minor=True)
ax.grid(which="minor", color="white", lw=1.0); ax.tick_params(which="minor", length=0)
for s in ax.spines.values():
    s.set_visible(False)
for yb in (1.5, 3.5):
    ax.axhline(yb, color="white", lw=3)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.outline.set_linewidth(0.4)
cb.ax.tick_params(labelsize=6.5, width=0.4, length=2)
cb.set_label("Excess agreement (real − null mean, $\\rho$)", fontsize=6.5)
panel(ax, "a", x=-0.01, y=1.01)
pcs = pconf.set_index("class").loc[CLASSES]
ax2.scatter(pcs.confusion_rate, pcs.mean_excess_agreement_spearman, s=16, color=BLUE, zorder=3)
nice = {"Normal": "Normal", "Bipolar Type-1": "Bipolar I", "Bipolar Type-2": "Bipolar II", "Depression": "Depression"}
offs = {"Normal": (5, -6), "Bipolar Type-1": (-5, 5), "Bipolar Type-2": (5, -3), "Depression": (-5, 5)}
for c in CLASSES:
    ax2.annotate(nice[c], (pcs.loc[c, "confusion_rate"], pcs.loc[c, "mean_excess_agreement_spearman"]), xytext=offs[c],
                 textcoords="offset points", fontsize=6.5, ha="left" if offs[c][0] > 0 else "right")
ax2.set_xlim(0.04, 0.17); ax2.set_ylim(0.2, 0.55)
ax2.set_xlabel("Confusion rate (LR and RF pooled)"); ax2.set_ylabel("Mean excess agreement ($\\rho$)")
ax2.text(0.97, 0.05, "Spearman's $r$ = −0.40 ($n$ = 4)", transform=ax2.transAxes, ha="right", fontsize=6.5, color=INK2)
panel(ax2, "b", x=-0.2, y=1.01)
fig.tight_layout(w_pad=2.5)
save(fig, "fig4_per_class_agreement")

# Figure 5: confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(140 * MM, 60 * MM), sharey=True)
short = ["Normal", "BD-I", "BD-II", "MDD"]
for k, (ax, mdl) in enumerate(zip(axes, ["LR", "RF"])):
    C = conf[mdl]; Rn = C / C.sum(axis=1, keepdims=True)
    im = ax.imshow(Rn, cmap=seq, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{Rn[i, j]:.2f}\n({C[i, j]})", ha="center", va="center", fontsize=6.5, color=txtcol(seq(Rn[i, j])), linespacing=1.1)
    ax.set_xticks(range(4), short); ax.set_yticks(range(4), short); ax.tick_params(length=0)
    ax.set_xticks(np.arange(5) - .5, minor=True); ax.set_yticks(np.arange(5) - .5, minor=True)
    ax.grid(which="minor", color="white", lw=1.0); ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Predicted class")
    panel(ax, "ab"[k], x=-0.01, y=1.01)
    ax.text(0.5, 1.01, {"LR": "Logistic regression", "RF": "Random forest"}[mdl], transform=ax.transAxes, ha="center", va="bottom", fontsize=7)
axes[0].set_ylabel("True class")
cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.03); cb.outline.set_linewidth(0.4)
cb.ax.tick_params(labelsize=6.5, width=0.4, length=2)
cb.set_label("Proportion of true class", fontsize=6.5)
save(fig, "fig5_confusion_matrices")

# Figure S1: feature ranks
r6 = ts2.set_index("Feature")
r6 = r6.loc[r6.mean(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(W1, 80 * MM))
yy = np.arange(len(r6))[::-1]
cols = {"LR-SHAP": BLUE, "RF-SHAP": GREEN, "LR-PI": VERM, "RF-PI": PURPLE}
mk = {"LR-SHAP": "o", "RF-SHAP": "s", "LR-PI": "D", "RF-PI": "^"}
for y, (_, row) in zip(yy, r6.iterrows()):
    ax.plot([row.min(), row.max()], [y, y], color=GRID, lw=1.0, zorder=1)
for kk in cols:
    ax.scatter(r6[kk], yy, s=12, color=cols[kk], marker=mk[kk], lw=0, label=kk, zorder=3)
ax.set_yticks(yy, r6.index); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlim(0.5, 17.5); ax.set_xticks([1, 5, 9, 13, 17])
ax.set_xlabel("Mean importance rank (1 = most important)")
ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=4, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.2)
save(fig, "figS1_feature_ranks")

# copy of the data used for the tables
for n, df in [("average_feature_ranks", ranks), ("excess_with_range", excess), ("harvard_agreement_results", agree),
              ("performance_vs_consistency", noise), ("per_class_agreement", pclass), ("per_class_confusion_vs_agreement", pconf),
              ("rules_direction_pairs", rules), ("performance_summary", ps), ("within_data_correlations", wd)]:
    df.to_csv(os.path.join(DAT, n + ".csv"), index=False)
for mdl in conf:
    pd.DataFrame(conf[mdl], index=CLASSES, columns=CLASSES).to_csv(os.path.join(DAT, f"confusion_{mdl}.csv"))
print("done")
