import streamlit as st
import joblib
import numpy as np

model = joblib.load("models/isolation_forest.pkl")

st.title("AI Credit Card Fraud Detection")

amount = st.number_input("Transaction Amount")

if st.button("Check Fraud"):
    features = np.zeros((1,30))
    features[0][0] = amount

    prediction = model.predict(features)

    if prediction[0] == -1:
        st.error("Fraud Transaction Detected")
    else:
        st.success("Normal Transaction")