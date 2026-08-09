import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Credit Scoring Prediction System",
    page_icon="💳",
    layout="wide"
)

# -----------------------------
# Load Trained Model
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("credit_scoring_model.pkl")

model = load_model()

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

.main{
    background-color:#f5f7fb;
}

.title{
    font-size:40px;
    font-weight:bold;
    color:#003366;
}

.subtitle{
    font-size:18px;
    color:#555555;
}

.stButton>button{
    background:#0056b3;
    color:white;
    border-radius:10px;
    height:55px;
    width:100%;
    font-size:18px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#003d82;
    color:white;
}

.result-good{
    background:#d4edda;
    padding:20px;
    border-radius:10px;
    color:#155724;
    font-size:20px;
    font-weight:bold;
}

.result-bad{
    background:#f8d7da;
    padding:20px;
    border-radius:10px;
    color:#721c24;
    font-size:20px;
    font-weight:bold;
}

.metric-card{
    background:white;
    padding:15px;
    border-radius:10px;
    box-shadow:0px 0px 8px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("Project Information")

st.sidebar.markdown("""
### Credit Scoring Prediction System

**Objective**

Predict an individual's creditworthiness using historical financial data.

---

### Machine Learning Model

- Random Forest Classifier

---

### Features Used

- Revolving Utilization
- Age
- 30-59 Days Past Due
- Debt Ratio
- Monthly Income
- Open Credit Lines
- 90 Days Late
- Real Estate Loans
- 60-89 Days Past Due
- Dependents

---

Developed using

- Python
- Scikit-learn
- Streamlit
""")

# -----------------------------
# Main Heading
# -----------------------------
st.markdown(
    "<div class='title'>💳 Credit Scoring Prediction System</div>",
    unsafe_allow_html=True
)

st.markdown(
"""
<div class='subtitle'>

Predict whether an individual is likely to become financially delinquent
based on historical financial information.

</div>
""",
unsafe_allow_html=True
)

st.markdown("---")

# -----------------------------
# Input Section
# -----------------------------
st.subheader("Enter Customer Information")

col1, col2 = st.columns(2)

with col1:

    revolving = st.number_input(
        "Revolving Utilization Of Unsecured Lines",
        min_value=0.0,
        value=0.50,
        step=0.01,
        format="%.2f"
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=120,
        value=35
    )

    late3059 = st.number_input(
        "Number Of Time 30-59 Days Past Due Not Worse",
        min_value=0,
        value=0
    )

    debt_ratio = st.number_input(
        "Debt Ratio",
        min_value=0.0,
        value=0.50,
        step=0.01,
        format="%.2f"
    )

    monthly_income = st.number_input(
        "Monthly Income ($)",
        min_value=0,
        value=5000
    )

with col2:

    open_credit = st.number_input(
        "Number Of Open Credit Lines And Loans",
        min_value=0,
        value=8
    )

    late90 = st.number_input(
        "Number Of Times 90 Days Late",
        min_value=0,
        value=0
    )

    real_estate = st.number_input(
        "Number Real Estate Loans Or Lines",
        min_value=0,
        value=1
    )

    late6089 = st.number_input(
        "Number Of Time 60-89 Days Past Due Not Worse",
        min_value=0,
        value=0
    )

    dependents = st.number_input(
        "Number Of Dependents",
        min_value=0,
        value=1
    )

st.markdown("<br>", unsafe_allow_html=True)
# ----------------------------------------
# Prediction Button
# ----------------------------------------

if st.button("Predict Creditworthiness"):

    # Create input dataframe in the EXACT order
    # used during model training

    input_data = pd.DataFrame({
        "RevolvingUtilizationOfUnsecuredLines":[revolving],
        "age":[age],
        "NumberOfTime30-59DaysPastDueNotWorse":[late3059],
        "DebtRatio":[debt_ratio],
        "MonthlyIncome":[monthly_income],
        "NumberOfOpenCreditLinesAndLoans":[open_credit],
        "NumberOfTimes90DaysLate":[late90],
        "NumberRealEstateLoansOrLines":[real_estate],
        "NumberOfTime60-89DaysPastDueNotWorse":[late6089],
        "NumberOfDependents":[dependents]
    })

    # Prediction
    prediction = model.predict(input_data)[0]

    # Prediction Probability
    probability = model.predict_proba(input_data)[0][1]

    st.markdown("---")

    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            label="Probability of Default",
            value=f"{probability*100:.2f}%"
        )

    with col2:

        st.metric(
            label="Prediction",
            value="High Risk" if prediction == 1 else "Low Risk"
        )

    st.markdown("---")

    # Risk Level
    if probability < 0.30:

        risk = "🟢 LOW RISK"
        color = "green"

    elif probability < 0.70:

        risk = "🟡 MEDIUM RISK"
        color = "orange"

    else:

        risk = "🔴 HIGH RISK"
        color = "red"

    st.markdown(
        f"""
        <div style="
        background-color:white;
        padding:25px;
        border-radius:12px;
        box-shadow:0px 0px 12px rgba(0,0,0,0.15);
        ">

        <h2 style="color:{color};">
        {risk}
        </h2>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Credit Assessment")

    if prediction == 0:

        st.success(
            """
            The applicant appears **creditworthy** based on the
            financial information provided.

            The estimated probability of default is low, suggesting
            that the applicant is likely to meet future credit obligations.
            """
        )

    else:

        st.error(
            """
            The applicant is classified as **high credit risk**.

            The model predicts a higher likelihood of future
            financial delinquency. Additional financial review
            is recommended before approving credit.
            """
        )

    st.markdown("---")

    st.subheader("Input Summary")

    st.dataframe(
        input_data,
        use_container_width=True
    )
    # -------------------------------------------------------
# Footer
# -------------------------------------------------------

st.markdown("---")

st.markdown("""
<div style='text-align:center;
            padding:15px;
            color:gray;
            font-size:15px;'>

Credit Scoring Prediction System<br>

Machine Learning Project | Random Forest Classifier<br>

Predicting an individual's creditworthiness using historical financial data.

</div>
""", unsafe_allow_html=True)


# -------------------------------------------------------
# About the Features
# -------------------------------------------------------

with st.expander("📖 Feature Description"):

    st.markdown("""

### Input Features

**1. Revolving Utilization Of Unsecured Lines**

Percentage of available unsecured credit currently being used.

---

**2. Age**

Applicant's age in years.

---

**3. Number Of Time 30–59 Days Past Due**

Number of times payment was 30–59 days overdue.

---

**4. Debt Ratio**

Monthly debt payments divided by monthly income.

---

**5. Monthly Income**

Applicant's monthly income.

---

**6. Number Of Open Credit Lines And Loans**

Total number of active credit accounts.

---

**7. Number Of Times 90 Days Late**

Number of times payment exceeded 90 days overdue.

---

**8. Number Real Estate Loans Or Lines**

Number of mortgage or real-estate related loans.

---

**9. Number Of Time 60–89 Days Past Due**

Number of times payment was 60–89 days overdue.

---

**10. Number Of Dependents**

Total number of financial dependents.

""")


# -------------------------------------------------------
# Prediction Guide
# -------------------------------------------------------

with st.expander("📊 Prediction Guide"):

    st.markdown("""

### Risk Interpretation

🟢 **Low Risk**

The applicant is likely to repay future credit obligations.

---

🟡 **Medium Risk**

Moderate financial risk. Additional financial review is recommended.

---

🔴 **High Risk**

High probability of future delinquency. Credit approval should be considered carefully.

""")



