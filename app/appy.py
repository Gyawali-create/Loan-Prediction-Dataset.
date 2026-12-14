import joblib
import pandas as pd
import streamlit as st

FEATURES = ["ApplicantIncome", "CoapplicantIncome", "Credit_History",
            "LoanAmount", "Loan_Amount_Term"]

st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦")
st.title("Loan Approval Prediction System")
st.write("Group 4 · Logistic Regression model. Enter the applicant details and click **Predict**.")


@st.cache_resource
def load_model():
    return joblib.load("models/saved_models/best_overall_model.pkl")


model = load_model()

col1, col2 = st.columns(2)
with col1:
    applicant_income = st.number_input("Applicant income", min_value=0, value=4000, step=100)
    coapplicant_income = st.number_input("Co-applicant income", min_value=0, value=0, step=100)
    loan_amount = st.number_input("Loan amount", min_value=0, value=120, step=10)
with col2:
    credit_history = st.selectbox(
        "Credit history", [1, 0],
        format_func=lambda x: "1 - meets guidelines (good)" if x == 1 else "0 - does not meet guidelines")
    loan_term = st.selectbox("Loan term (months)", [360, 180, 480, 300, 240, 120, 84, 60, 36, 12])

if st.button("Predict"):
    X = pd.DataFrame([[applicant_income, coapplicant_income, credit_history, loan_amount, loan_term]],
                     columns=FEATURES)

    classes = list(model.classes_)
    approved_label = "Y" if "Y" in classes else 1      # works for Y/N or 1/0 models
    prob_approved = model.predict_proba(X)[0][classes.index(approved_label)]

    if prob_approved >= 0.5:
        st.success(f"Prediction: APPROVED  (probability {prob_approved:.0%})")
    else:
        st.error(f"Prediction: REJECTED  (probability of approval {prob_approved:.0%})")
    st.progress(float(prob_approved))

st.caption("Educational demo. It supports the first assessment only and is not a real bank decision.")