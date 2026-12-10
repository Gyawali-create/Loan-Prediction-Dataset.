import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

# 1. Load ONLY train and validation data (keep test_isolated untouched!)
train_df = pd.read_csv("data/split/loan_train_70.csv")
val_df = pd.read_csv("data/split/loan_validation_15.csv")

features = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "Credit_History",
    "LoanAmount",
    "Loan_Amount_Term",
]
target = "Loan_Status"

X_train, y_train = train_df[features], train_df[target]
X_val, y_val = val_df[features], val_df[target]

# Detect whether target is 'Y'/'N' or 1/0 safely across all pandas versions
pos_label = "Y" if "Y" in y_val.values else 1

# 2. Define the 5 models inside Pipelines
# StandardScaler is required for Logistic Regression so large incomes don't dominate Credit_History (0/1)
models = {
    "Dummy_Baseline": Pipeline([
        ("model", DummyClassifier(strategy="most_frequent"))
    ]),
    "Logistic_Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(random_state=42))
    ]),
    "Decision_Tree": Pipeline([
        ("model", DecisionTreeClassifier(random_state=42))
    ]),
    "Random_Forest": Pipeline([
        ("model", RandomForestClassifier(random_state=42))
    ]),
    "Gradient_Boosting": Pipeline([
        ("model", GradientBoostingClassifier(random_state=42))
    ]),
}

# Create output folders if they don't exist
os.makedirs("models/saved_models", exist_ok=True)
os.makedirs("results", exist_ok=True)

metrics_list = []
predictions_df = pd.DataFrame({"Actual": y_val})

# 3. Train, evaluate on validation, and save artifacts
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_val)
    
    # Save trained model file (.pkl)
    model_path = f"models/saved_models/{name.lower()}.pkl"
    joblib.dump(pipe, model_path)
    
    # Store predictions for Soniya (R4)
    predictions_df[f"{name}_pred"] = y_pred
    
    # Calculate evaluation metrics (F1-score is primary metric per Section 8)
    metrics_list.append({
        "Model": name,
        "F1_Score": round(f1_score(y_val, y_pred, pos_label=pos_label), 4),
        "Accuracy": round(accuracy_score(y_val, y_pred), 4),
        "Precision": round(precision_score(y_val, y_pred, pos_label=pos_label, zero_division=0), 4),
        "Recall": round(recall_score(y_val, y_pred, pos_label=pos_label), 4),
    })

# 4. Sort by F1_Score (highest first) and export CSVs
metrics_df = pd.DataFrame(metrics_list).sort_values(by="F1_Score", ascending=False)
metrics_df.to_csv("results/validation_metrics.csv", index=False)
predictions_df.to_csv("results/validation_predictions.csv", index=False)

print("\n--- VALIDATION RESULTS (SORTED BY F1-SCORE) ---")
print(metrics_df.to_string(index=False))
print("\nSaved .pkl models to models/saved_models/ and CSVs to results/")