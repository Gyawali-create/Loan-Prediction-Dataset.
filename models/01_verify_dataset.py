import pandas as pd

# 1. Paths to the split datasets created by R2 (Dipak)
splits = {
    "Train (70%)": "data/split/loan_train_70.csv",
    "Validation (15%)": "data/split/loan_validation_15.csv",
    "Test Isolated (15%)": "data/split/loan_test_isolated_15.csv",
}

# 2. The exact 5 features and target from Section 3 of your Topic Form
expected_features = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "Credit_History",
    "LoanAmount",
    "Loan_Amount_Term",
]
target = "Loan_Status"

for name, path in splits.items():
    print("=" * 50)
    print(f"CHECKING: {name} -> {path}")
    df = pd.read_csv(path)
    
    # Check shape and columns
    print(f"Shape: {df.shape}")
    missing_cols = [col for col in expected_features + [target] if col not in df.columns]
    if missing_cols:
        print(f"ERROR - Missing expected columns: {missing_cols}")
        print(f"Available columns: {df.columns.tolist()}")
        continue
    
    # Check missing values in our 5 features + target
    null_counts = df[expected_features + [target]].isnull().sum()
    print("\nMissing values in selected columns:")
    print(null_counts)
    
    # Check target encoding ('Y'/'N' vs 1/0) and class balance
    print(f"\nTarget ({target}) value counts:")
    print(df[target].value_counts())