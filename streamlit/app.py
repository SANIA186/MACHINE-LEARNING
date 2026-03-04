import streamlit as st
import pandas as pd
import joblib


# Page Configuration

st.set_page_config(
    page_title="Employee Attrition Prediction",
    layout="centered"
)


# Load Model & Features

model = joblib.load("attrition_model.pkl")
features = joblib.load("model_features.pkl")


# Title

st.title("🔍 Employee Attrition Prediction")
st.write(
    "This application predicts whether an employee is likely to leave the company "
    "based on demographic, work, and satisfaction-related factors."
)

st.sidebar.header("Employee Details")


# Input Dictionary

input_data = {}


# Sidebar Inputs (Human-friendly)

st.sidebar.subheader("🧑 Personal Information")

input_data["Age"] = st.sidebar.slider("Age", 18, 60, 30)
input_data["Gender"] = st.sidebar.selectbox("Gender", [0, 1])

st.sidebar.subheader("🏢 Work Information")

input_data["BusinessTravel"] = st.sidebar.selectbox(
    "Business Travel Frequency",
    [0, 1, 2],
    format_func=lambda x: ["Non-Travel", "Travel Rarely", "Travel Frequently"][x]
)

input_data["DistanceFromHome"] = st.sidebar.slider("Distance From Home (km)", 1, 30, 10)
input_data["JobLevel"] = st.sidebar.selectbox("Job Level", [1, 2, 3, 4, 5])
input_data["OverTime"] = st.sidebar.selectbox("OverTime", [0, 1], format_func=lambda x: "Yes" if x else "No")
input_data["YearsAtCompany"] = st.sidebar.slider("Years at Company", 0, 40, 5)

st.sidebar.subheader("😊 Satisfaction Metrics")

input_data["EnvironmentSatisfaction"] = st.sidebar.selectbox("Environment Satisfaction", [1, 2, 3, 4])
input_data["JobSatisfaction"] = st.sidebar.selectbox("Job Satisfaction", [1, 2, 3, 4])
input_data["WorkLifeBalance"] = st.sidebar.selectbox("Work Life Balance", [1, 2, 3, 4])

st.sidebar.subheader("💰 Compensation")

input_data["MonthlyIncome"] = st.sidebar.slider("Monthly Income", 1000, 30000, 5000)


# Handle Remaining Features

for col in features:
    if col not in input_data:
        input_data[col] = 0


# Convert to DataFrame

input_df = pd.DataFrame([input_data])[features]

st.subheader("📊 Input Data")
st.dataframe(input_df)


# Prediction

if st.button("🔮 Predict Attrition"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("📌 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ High Attrition Risk\n\nProbability: {probability:.2%}")
    else:
        st.success(f"✅ Low Attrition Risk\n\nProbability: {(1 - probability):.2%}")


# Footer

st.markdown("---")
st.caption("Employee Attrition Prediction using Machine Learning & Streamlit")