import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Approval Predictor")

CUTOFF = 0.5  # change this if you chose a different cutoff in your notebook (e.g., 0.65)

@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

st.title("Loan Approval Predictor")
st.write("Enter an applicant's information to estimate the chance of loan approval.")

reason = st.selectbox("Reason for loan", [
    "cover_an_unexpected_cost", "credit_card_refinancing", "debt_conslidation",
    "home_improvement", "major_purchase", "other"])
requested = st.number_input("Requested loan amount ($)", min_value=1000, max_value=500000, value=40000, step=1000)
fico = st.slider("FICO score", 300, 850, 680)
status = st.selectbox("Employment status", ["full_time", "part_time", "unemployed"])
sector = st.selectbox("Employment sector", [
    "Unknown", "communication_services", "consumer_discretionary", "consumer_staples",
    "energy", "financials", "health_care", "industrials", "information_technology",
    "materials", "real_estate", "utilities"])
income = st.number_input("Monthly gross income ($)", min_value=0, max_value=100000, value=5000, step=100)
housing = st.number_input("Monthly housing payment ($)", min_value=0, max_value=20000, value=1500, step=50)
bankrupt = st.selectbox("Ever bankrupt or foreclosed?", ["No", "Yes"])

if st.button("Predict approval"):
    row = pd.DataFrame([{
        "Reason": reason,
        "Requested_Loan_Amount": requested,
        "FICO_score": fico,
        "Employment_Status": status,
        "Employment_Sector": sector,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": 1 if bankrupt == "Yes" else 0,
    }])
    # One-hot encode the same way as the notebook, then match the model's exact columns
    row = pd.get_dummies(row, dtype=int)
    row = row.reindex(columns=model.feature_names_in_, fill_value=0)

    prob = model.predict_proba(row)[0, 1]
    st.metric("Approval probability", f"{prob:.1%}")
    if prob >= CUTOFF:
        st.success("Likely to be APPROVED")
    else:
        st.error("Likely to be DENIED")
    st.caption(f"Cutoff used: {CUTOFF}. Probabilities come from a class-weighted decision tree, so they run higher than real-world approval rates.")
