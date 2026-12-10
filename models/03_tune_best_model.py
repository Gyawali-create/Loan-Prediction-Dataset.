import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, make_scorer

# 1. Load train and validation sets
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

# Fix: Check if 'Y' is in the target values directly instead of checking dtype == object
pos_label = "Y" if "Y" in y_val.values else 1
f1_scorer = make_scorer(f1_score, pos_label=pos_label)

# 2. Define hyperparameter grids to prevent overfitting (important per Section 9)
param_grids = {
    "Random_Forest_Tuned": (
        RandomForestClassifier(random_state=42),
        {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 8, None],
            "min_samples_split": [2, 5, 10],
        },
    ),
    "Gradient_Boosting_Tuned": (
        GradientBoostingClassifier(random_state=42),
        {
            "n_estimators": [50, 100, 150],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [2, 3, 4],
        },
    ),
}

# Load existing validation results to append tuned models
metrics_df = pd.read_csv("results/validation_metrics.csv")
predictions_df = pd.read_csv("results/validation_predictions.csv")

best_overall_f1 = metrics_df["F1_Score"].max()
best_model_obj = None
best_model_name = None

# 3. Run GridSearchCV on training data only, then check validation F1
for name, (estimator, grid) in param_grids.items():
    search = GridSearchCV(
        estimator=estimator,
        param_grid=grid,
        scoring=f1_scorer,
        cv=5,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    
    best_est = search.best_estimator_
    y_pred = best_est.predict(X_val)
    val_f1 = round(f1_score(y_val, y_pred, pos_label=pos_label), 4)
    
    print(f"\n{name} Best Params: {search.best_params_}")
    print(f"{name} Validation F1-Score: {val_f1}")
    
    # Save individual tuned model and predictions
    joblib.dump(best_est, f"models/saved_models/{name.lower()}.pkl")
    predictions_df[f"{name}_pred"] = y_pred
    
    new_row = pd.DataFrame([{
        "Model": name,
        "F1_Score": val_f1,
        "Accuracy": round(accuracy_score(y_val, y_pred), 4),
        "Precision": round(precision_score(y_val, y_pred, pos_label=pos_label, zero_division=0), 4),
        "Recall": round(recall_score(y_val, y_pred, pos_label=pos_label), 4),
    }])
    metrics_df = pd.concat([metrics_df, new_row], ignore_index=True)

# 4. Save updated comparison table and select overall validation winner
metrics_df = metrics_df.drop_duplicates(subset=["Model"], keep="last").sort_values(by="F1_Score", ascending=False)
metrics_df.to_csv("results/validation_metrics.csv", index=False)
predictions_df.to_csv("results/validation_predictions.csv", index=False)

winner_name = metrics_df.iloc[0]["Model"]
winner_path = f"models/saved_models/{winner_name.lower()}.pkl"
joblib.dump(joblib.load(winner_path), "models/saved_models/best_overall_model.pkl")

print("\n--- UPDATED VALIDATION LEADERBOARD ---")
print(metrics_df.to_string(index=False))
print(f"\nSaved current validation winner ({winner_name}) as models/saved_models/best_overall_model.pkl")