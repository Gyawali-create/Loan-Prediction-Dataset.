import joblib
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, confusion_matrix

# 1. Load the isolated test set (touched ONLY ONCE at the end)
test_df = pd.read_csv("data/split/loan_test_isolated_15.csv")

features = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "Credit_History",
    "LoanAmount",
    "Loan_Amount_Term",
]
target = "Loan_Status"

X_test, y_test = test_df[features], test_df[target]

# Fix: Check if 'Y' is in the target values directly instead of checking dtype == object
pos_label = "Y" if "Y" in y_test.values else 1

# 2. Load the confirmed winning model
best_model = joblib.load("models/saved_models/best_overall_model.pkl")

# 3. Generate final unbiased predictions
y_test_pred = best_model.predict(X_test)

# 4. Save final test predictions and metrics for Soniya (R4) and the final report
final_preds_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_test_pred,
})
final_preds_df.to_csv("results/final_test_predictions.csv", index=False)

final_metrics = pd.DataFrame([{
    "F1_Score": round(f1_score(y_test, y_test_pred, pos_label=pos_label), 4),
    "Accuracy": round(accuracy_score(y_test, y_test_pred), 4),
    "Precision": round(precision_score(y_test, y_test_pred, pos_label=pos_label, zero_division=0), 4),
    "Recall": round(recall_score(y_test, y_test_pred, pos_label=pos_label), 4),
}])
final_metrics.to_csv("results/final_test_metrics.csv", index=False)

print("\n=== FINAL ISOLATED TEST RESULTS ===")
print(final_metrics.to_string(index=False))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))