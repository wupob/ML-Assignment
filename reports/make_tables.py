"""Turn the CSV results written by the notebook into LaTeX tables (reports/tables/*.tex)."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "latex", "tables")
os.makedirs(OUT, exist_ok=True)


def write(name, body):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(body)


def bold_max(series, fmt="{:.3f}"):
    m = series.max()
    return [("\\textbf{" + fmt.format(v) + "}") if abs(v - m) < 1e-12 else fmt.format(v) for v in series]


# ---- test results
t = pd.read_csv(os.path.join(HERE, "test_results.csv"))
lines = []
for _, r in t.iterrows():
    method = r["method"].replace("baseline grid 1-3", "Baseline: grid 1--3")
    rule = "--" if r["rule"] == "-" else r["rule"]
    f1d = "--" if r["F1 diff vs baseline [95% CI]"] == "-" else r["F1 diff vs baseline [95% CI]"]
    aud = "--" if r["AUC diff vs grid [95% CI]"] == "-" else r["AUC diff vs grid [95% CI]"]
    lines.append(f"{method} & {rule} & {r['precision']:.3f} & {r['recall']:.3f} & {r['f1']:.3f} & "
                 f"{r['roc_auc']:.3f} & {f1d} & {aud} \\\\")
write("test.tex", "\n".join(lines) + "\n")

# ---- ablation
a = pd.read_csv(os.path.join(HERE, "ablation_results.csv"))
order = ["all", "no_race_level", "no_categorical", "no_form", "grid_quali_only"]
label = {"all": "All features", "no_race_level": "Without race-level variables",
         "no_categorical": "Without categorical variables", "no_form": "Without recent form",
         "grid_quali_only": "Grid + qualifying position only"}
lines = []
for fs in order:
    row = a[a["feature_set"] == fs].set_index("model")
    cells = [f"{row.loc[m, 'roc_auc']:.3f}" for m in ["logreg", "svm", "rf"]]
    cells += [f"{row.loc[m, 'f1_top3']:.3f}" for m in ["logreg", "svm", "rf"]]
    lines.append(label[fs] + " & " + " & ".join(cells) + " \\\\")
write("ablation.tex", "\n".join(lines) + "\n")

# ---- tuning
tu = pd.read_csv(os.path.join(HERE, "tuning_results.csv"))
names = {"logreg": "LogReg", "svm": "SVM", "rf": "RF"}
lines = []
for m in ["logreg", "svm", "rf"]:
    g = tu[tu["model"] == m]
    best = g["roc_auc"].idxmax()
    for i, r in g.iterrows():
        p = r["params"].replace("{", "").replace("}", "").replace("'", "").replace("_", "\\_")
        auc = f"\\textbf{{{r['roc_auc']:.3f}}}" if i == best else f"{r['roc_auc']:.3f}"
        lines.append(f"{names[m]} & {p} & {auc} & {r['f1_tuned_thr']:.3f} & {r['f1_top3']:.3f} \\\\")
    lines.append("\\midrule")
write("tuning.tex", "\n".join(lines[:-1]) + "\n")

# ---- top preprocessing configurations
c = pd.read_csv(os.path.join(HERE, "config_results.csv")).sort_values("roc_auc", ascending=False).head(8)
lines = [f"{r['model']} & {r['imputer']} & {'yes' if r['indicator'] else 'no'} & {r['scaler']} & {r['pca']} & "
         f"{r['roc_auc']:.3f} & {r['f1_tuned_thr']:.3f} & {r['f1_top3']:.3f} \\\\" for _, r in c.iterrows()]
write("configs_top.tex", "\n".join(lines) + "\n")

# ---- factor means
c = pd.read_csv(os.path.join(HERE, "config_results.csv"))
lines = []
for col, lab in [("imputer", "Imputer"), ("indicator", "Missing indicator"), ("scaler", "Scaler"),
                 ("pca", "PCA"), ("model", "Model")]:
    g = c.groupby(col)[["roc_auc", "f1_tuned_thr", "f1_top3"]].mean()
    for j, (k, r) in enumerate(g.iterrows()):
        first = f"\\multirow{{{len(g)}}}{{*}}{{{lab}}}" if j == 0 else ""
        lines.append(f"{first} & {k} & {r['roc_auc']:.3f} & {r['f1_tuned_thr']:.3f} & {r['f1_top3']:.3f} \\\\")
    lines.append("\\midrule")
write("factors.tex", "\n".join(lines[:-1]) + "\n")

# ---- MLP top configurations
mlp = pd.read_csv(os.path.join(HERE, "mlp_results.csv")).sort_values("roc_auc", ascending=False)
fmt = lambda r: (f"{r['hidden']} & {r['alpha']:g} & {r['lr']:g} & {r['roc_auc']:.3f} & "
                 f"{r['f1_tuned_thr']:.3f} & {r['f1_top3']:.3f} \\\\")
lines = ([fmt(r) for _, r in mlp.head(5).iterrows()] + ["\\midrule"]
         + [fmt(r) for _, r in mlp.tail(2).iterrows()])
write("mlp.tex", "\n".join(lines) + "\n")
print("tables written to", OUT)
