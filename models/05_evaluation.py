"""R4 evaluation. Run from the project root: python models\\05_evaluation.py
Reads existing results and saved models. Does not train or tune anything."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)

FIG = Path("results/figures")
TAB = Path("results/tables")
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

FEATURES = ["ApplicantIncome", "CoapplicantIncome", "Credit_History",
            "LoanAmount", "Loan_Amount_Term"]


def to01(values):
    """Turn Y/N or 1/0 labels into 1/0."""
    out = pd.Series(values).astype(str).str.strip().map(
        {"Y": 1, "N": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    if out.isna().any():
        raise ValueError("Unknown label found in predictions or target")
    return out.astype(int).to_numpy()


def metrics(y, p):
    return {
        "Accuracy": accuracy_score(y, p),
        "Precision": precision_score(y, p, zero_division=0),
        "Recall": recall_score(y, p, zero_division=0),
        "F1_Approved": f1_score(y, p, zero_division=0),
        "F1_Rejected": f1_score(y, p, pos_label=0, zero_division=0),
        "Macro_F1": f1_score(y, p, average="macro", zero_division=0),
        "False_Approvals": int(((y == 0) & (p == 1)).sum()),
        "False_Rejections": int(((y == 1) & (p == 0)).sum()),
    }


def save_matrix(y, p, title, filename):
    cm = confusion_matrix(y, p, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Rejected", "Approved"]).plot(
        cmap="Blues", colorbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIG / filename, dpi=200)
    plt.close()


# 1. Validation comparison
val = pd.read_csv("results/validation_predictions.csv")
y_val = to01(val["Actual"])
rows = []
for col in [c for c in val.columns if c.endswith("_pred")]:
    name = col[:-5]
    p = to01(val[col])
    rows.append({"Model": name, **metrics(y_val, p)})
    save_matrix(y_val, p, f"Validation: {name}", f"cm_val_{name}.png")

table = pd.DataFrame(rows).sort_values("Macro_F1", ascending=False).round(4)
table.to_csv(TAB / "evaluation_validation.csv", index=False)
print("\n=== VALIDATION ===")
print(table.to_string(index=False))

ax = table.set_index("Model")[["F1_Approved", "F1_Rejected", "Macro_F1"]].plot.bar(
    figsize=(10, 5))
ax.set_ylim(0, 1)
ax.set_title("Model comparison (validation set)")
ax.set_xlabel("")
plt.xticks(rotation=30, ha="right")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG / "model_comparison_f1.png", dpi=200)
plt.close()

# 2. Final test (reads saved predictions only)
test = pd.read_csv("results/final_test_predictions.csv")
y_test = to01(test["Actual"])
final = pd.DataFrame([
    {"Model": "Final_Model", **metrics(y_test, to01(test["Predicted"]))},
    {"Model": "Always_Approve", **metrics(y_test, to01([1] * len(y_test)))},
]).round(4)
final.to_csv(TAB / "evaluation_test.csv", index=False)
save_matrix(y_test, to01(test["Predicted"]), "Final test", "cm_final_test.png")
print("\n=== FINAL TEST ===")
print(final.to_string(index=False))

# 3. Overfitting check: train F1 against validation F1
train_df = pd.read_csv("data/split/loan_train_70.csv")
val_df = pd.read_csv("data/split/loan_validation_15.csv")
gaps = []
for path in sorted(Path("models/saved_models").glob("*.pkl")):
    try:
        model = joblib.load(path)
        scores = []
        for df in (train_df, val_df):
            pred = model.predict(df[FEATURES])
            scores.append(f1_score(to01(df["Loan_Status"]), to01(pred)))
        gaps.append({"Model_File": path.stem, "Train_F1": scores[0],
                     "Validation_F1": scores[1], "Gap": scores[0] - scores[1]})
    except Exception as error:
        print(f"Skipped {path.name}: {error}")

if gaps:
    gap_table = pd.DataFrame(gaps).round(4)
    gap_table.to_csv(TAB / "evaluation_overfitting.csv", index=False)
    print("\n=== OVERFITTING CHECK ===")
    print(gap_table.to_string(index=False))

best = joblib.load("models/saved_models/best_overall_model.pkl")
print("\nSaved best model:", best)