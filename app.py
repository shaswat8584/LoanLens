"""Streamlit app for LoanLens loan approval prediction."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "loanlens_model.joblib"
FAVICON_PATH = BASE_DIR / "favicon.svg"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(
    page_title="LoanLens",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else None,
    layout="centered",
)
st.title("LoanLens — Loan Approval Predictor")
st.caption("Gaussian Naive Bayes with squared Credit Score & DTI Ratio features")

model = load_model()

with st.form("loan_form"):
    c1, c2 = st.columns(2)
    with c1:
        income = st.number_input("Applicant Income", min_value=0.0, value=10000.0, step=500.0)
        co_income = st.number_input("Coapplicant Income", min_value=0.0, value=2000.0, step=500.0)
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        dependents = st.number_input("Dependents", min_value=0, max_value=10, value=1)
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700)
        existing_loans = st.number_input("Existing Loans", min_value=0, max_value=20, value=1)
        emp_status = st.selectbox("Employment Status", ["Salaried", "Self-employed", "Contract", "Unemployed"])
        marital = st.selectbox("Marital Status", ["Married", "Single"])
        dti = st.slider("DTI Ratio", min_value=0.0, max_value=1.0, value=0.30, step=0.01)
    with c2:
        savings = st.number_input("Savings", min_value=0.0, value=10000.0, step=500.0)
        collateral = st.number_input("Collateral Value", min_value=0.0, value=25000.0, step=500.0)
        loan_amt = st.number_input("Loan Amount", min_value=100.0, value=20000.0, step=500.0)
        loan_term = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60, 72, 84], index=3)
        purpose = st.selectbox("Loan Purpose", ["Home", "Personal", "Education", "Car", "Business"])
        education = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
        area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        emp_cat = st.selectbox("Employer Category", ["Private", "Government", "MNC", "Business", "Unemployed"])

    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "Applicant_Income": income,
        "Coapplicant_Income": co_income,
        "Age": age,
        "Dependents": dependents,
        "Existing_Loans": existing_loans,
        "Savings": savings,
        "Collateral_Value": collateral,
        "Loan_Amount": loan_amt,
        "Loan_Term": loan_term,
        "DTI_Ratio_sq": dti ** 2,
        "Credit_Score_sq": credit_score ** 2,
        "Education_Level": education,
        "Employment_Status": emp_status,
        "Marital_Status": marital,
        "Loan_Purpose": purpose,
        "Property_Area": area,
        "Gender": gender,
        "Employer_Category": emp_cat,
    }])
    prob = float(model.predict_proba(row)[0, 1])
    pred = int(model.predict(row)[0])
    if pred == 1:
        st.success(f"Approved (approval probability: {prob:.1%})")
    else:
        st.error(f"Not Approved (approval probability: {prob:.1%})")
