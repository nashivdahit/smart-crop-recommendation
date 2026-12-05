"""Crop recommendation experiment for the thesis (Chapters 3-5).

Usage:
    python crop_experiment.py Crop_recommendation.csv [thesis.docx]

The CSV must have the seven feature columns (N, P, K, temperature, humidity, ph, rainfall)
and a crop label column named 'label'. Every number written to disk comes from the data you pass in.
If a thesis .docx is given, a filled copy is saved as '<name>_with_results.docx'.
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

warnings.filterwarnings("ignore")
SEED = 42
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
SCORING = {"accuracy": "accuracy", "precision": "precision_macro",
           "recall": "recall_macro", "f1": "f1_macro"}


def build_models():
    scaled = lambda clf: Pipeline([("scale", StandardScaler()), ("clf", clf)])
    return {
        "Random Forest": Pipeline([("clf", RandomForestClassifier(n_estimators=200, random_state=SEED))]),
        "Decision Tree": Pipeline([("clf", DecisionTreeClassifier(random_state=SEED))]),
        "Support Vector Machine": scaled(SVC(kernel="rbf", random_state=SEED)),
        "Gaussian Naive Bayes": Pipeline([("clf", GaussianNB())]),
        "K-Nearest Neighbors": scaled(KNeighborsClassifier(n_neighbors=5)),
        "Logistic Regression": scaled(LogisticRegression(max_iter=2000, random_state=SEED)),
    }


def audit(df, out):
    info = {"rows": int(len(df)), "columns": list(df.columns),
            "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
            "duplicate_rows": int(df.duplicated().sum()),
            "n_classes": int(df["label"].nunique()),
            "class_counts": {str(k): int(v) for k, v in df["label"].value_counts().items()},
            "feature_summary": df[FEATURES].describe().round(3).to_dict()}
    json.dump(info, open(os.path.join(out, "audit.json"), "w"), indent=2)
    ax = df["label"].value_counts().plot(kind="bar", figsize=(10, 4))
    ax.set_ylabel("Records"); plt.tight_layout()
    plt.savefig(os.path.join(out, "class_distribution.png"), dpi=170); plt.close()
    return info


def run(csv, out="results"):
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    low = {c.lower(): c for c in df.columns}
    df = df.rename(columns={low[f.lower()]: f for f in FEATURES + ["label"] if f.lower() in low})
    missing = [c for c in FEATURES + ["label"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns: {missing}")
    info = audit(df, out)

    le = LabelEncoder(); y = le.fit_transform(df["label"]); X = df[FEATURES].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows, models = [], build_models()
    for name, pipe in models.items():
        r = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=SCORING)
        rows.append({"Model": name, **{f"{m}_mean": r[f"test_{m}"].mean() for m in SCORING},
                     **{f"{m}_sd": r[f"test_{m}"].std() for m in SCORING}})
        print(f"{name}: macro F1 {rows[-1]['f1_mean']:.4f} +/- {rows[-1]['f1_sd']:.4f}")
    cvres = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    cvres.to_csv(os.path.join(out, "cv_results.csv"), index=False)

    # Selection rule from Section 3.8: highest mean CV macro F1; if models are within one SD
    # of the best, prefer the simpler (and faster) model.
    SIMPLICITY = ["Gaussian Naive Bayes", "Logistic Regression", "Decision Tree",
                  "K-Nearest Neighbors", "Support Vector Machine", "Random Forest"]
    top = cvres[cvres["f1_mean"] >= cvres.iloc[0]["f1_mean"] - cvres.iloc[0]["f1_sd"]]
    best = min(top["Model"], key=SIMPLICITY.index)
    print("Models within one SD of the best:", list(top["Model"]), "-> selected:", best)
    final = build_models()[best].fit(X_tr, y_tr)          # refit on full training set
    pred = final.predict(X_te)                            # single look at the test set
    p, r_, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
    test = {"selected_model": best, "accuracy": accuracy_score(y_te, pred),
            "macro_precision": p, "macro_recall": r_, "macro_f1": f, "n_test": int(len(y_te))}
    json.dump(test, open(os.path.join(out, "test_metrics.json"), "w"), indent=2)
    pd.DataFrame(classification_report(y_te, pred, target_names=le.classes_, output_dict=True,
                                       zero_division=0)).T.to_csv(os.path.join(out, "classification_report.csv"))
    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=le.classes_).plot(
        ax=ax, xticks_rotation=90, colorbar=False)
    plt.tight_layout(); plt.savefig(os.path.join(out, "confusion_matrix.png"), dpi=170); plt.close()

    joblib.dump({"pipeline": final, "classes": list(le.classes_), "features": FEATURES}, os.path.join(out, "crop_pipeline.joblib"))
    ranges = {f_: [float(df[f_].min()), float(df[f_].max())] for f_ in FEATURES}
    json.dump(ranges, open(os.path.join(out, "feature_ranges.json"), "w"), indent=2)
    return cvres, test, out


def fill_docx(docx_in, cvres, test, out):
    from docx import Document
    from docx.shared import Inches
    d = Document(docx_in)
    for tb in d.tables:
        head = [c.text.strip() for c in tb.rows[0].cells]
        if head[:2] == ["Model", "Accuracy"] and any("Precision" in h for h in head):
            lookup = {r["Model"]: r for _, r in cvres.iterrows()}
            for row in tb.rows[1:]:
                m = lookup.get(row.cells[0].text.strip())
                if m is None: continue
                vals = [f"{m['accuracy_mean']:.4f} ± {m['accuracy_sd']:.4f}", f"{m['precision_mean']:.4f}",
                        f"{m['recall_mean']:.4f}", f"{m['f1_mean']:.4f} ± {m['f1_sd']:.4f}"]
                for cell, v in zip(row.cells[1:], vals):
                    pp = cell.paragraphs[0]
                    if pp.runs: pp.runs[0].text = v
                    else: pp.add_run(v)
            break
    para = d.add_paragraph(f"Held-out test result for {test['selected_model']}: accuracy {test['accuracy']:.4f}, "
                           f"macro precision {test['macro_precision']:.4f}, macro recall {test['macro_recall']:.4f}, "
                           f"macro F1 {test['macro_f1']:.4f} (n = {test['n_test']}).")
    d.add_picture(os.path.join(out, "confusion_matrix.png"), width=Inches(5.5))
    d.add_paragraph("Confusion matrix of the selected model on the held-out test set.")
    new = os.path.splitext(docx_in)[0] + "_with_results.docx"
    d.save(new); return new


if __name__ == "__main__":
    if len(sys.argv) < 2: raise SystemExit(__doc__)
    cvres, test, out = run(sys.argv[1])
    print(json.dumps(test, indent=2))
    if len(sys.argv) > 2: print("Saved:", fill_docx(sys.argv[2], cvres, test, out))
