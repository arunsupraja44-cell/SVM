import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Bank Churn Prediction App")

# Load saved model, scaler, and feature list
model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

st.title("Bank Customer Churn Prediction (SVM Model)")
st.write("Fill the customer details to predict churn.")

# -----------------------------
# INPUT FIELDS
# -----------------------------
credit_score = st.number_input("Credit Score", 300, 900, 600)
age = st.number_input("Age", 18, 100, 35)
tenure = st.number_input("Tenure", 0, 10, 3)
balance = st.number_input("Balance", 0.0, 300000.0, 50000.0)
num_products = st.selectbox("Number of Products", [1,2,3,4])
has_cr_card = st.selectbox("Has Credit Card?", [0,1])
is_active = st.selectbox("Is Active Member?", [0,1])
salary = st.number_input("Estimated Salary", 0.0, 300000.0, 50000.0)

geography = st.selectbox("Geography", ["France","Germany","Spain"])
gender = st.selectbox("Gender", ["Female","Male"])

# -----------------------------
# CREATE EMPTY FEATURE TEMPLATE
# -----------------------------
input_data = pd.DataFrame(columns=feature_names)
input_data.loc[0] = 0  # Fill with zeros

# Fill numeric features
input_data.at[0, "CreditScore"] = credit_score
input_data.at[0, "Age"] = age
input_data.at[0, "Tenure"] = tenure
input_data.at[0, "Balance"] = balance
input_data.at[0, "NumOfProducts"] = num_products
input_data.at[0, "HasCrCard"] = has_cr_card
input_data.at[0, "IsActiveMember"] = is_active
input_data.at[0, "EstimatedSalary"] = salary

# Fill categorical one-hot encoded fields
if geography == "Germany":
    input_data.at[0, "Geography_Germany"] = 1
elif geography == "Spain":
    input_data.at[0, "Geography_Spain"] = 1

if gender == "Male":
    input_data.at[0, "Gender_Male"] = 1

# -----------------------------
# SCALE AND PREDICT
# -----------------------------
scaled_input = scaler.transform(input_data)

if st.button("Predict Churn"):
    pred = model.predict(scaled_input)[0]

    if pred == 1:
        st.error("⚠ The customer is likely to EXIT the bank!")
    else:
        st.success("✅ The customer is likely to STAY with the bank.")

st.caption("Created by Supraja")
