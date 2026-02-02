import streamlit as st
import pickle
import numpy as np
import pandas as pd

st.set_page_config(page_title="Credit Card Fraud Detection", layout="centered")

st.title("🪪 Credit Card Fraud Detection System")

with open(r"C:\Users\HP\OneDrive\IWT\Desktop\INTERSHIP PROGRAM\fraud_model.pkl", "rb") as file:
    model = pickle.load(file)



st.write("Enter Your transaction values:")

columns = [
    "Time","V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
    "V11","V12","V13","V14","V15","V16","V17","V18","V19",
    "V20","V21","V22","V23","V24","V25","V26","V27","V28","Amount"
]

user_input = []

for col in columns:
    val = st.number_input(col, value=0.0)
    user_input.append(val)

if st.button("Check Fraud"):
    data = np.array(user_input).reshape(1, -1)
    prob = model.predict_proba(data)[0][1]
    pred = "It is a FRAUD 🚨" if prob > 0.3 else "It is not a FRAUD ✅"

    st.subheader(pred)
    st.write(f"Fraud Probability: **{prob*100:.2f}%**")