import streamlit as st
import numpy as np
import pickle
import logging

logging.getLogger("streamlit").setLevel(logging.ERROR)

# Load model and scaler
model = pickle.load(open("logistic_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Diabetes Prediction App")

st.sidebar.header("Enter Patient Data")

Pregnancies = st.sidebar.number_input("Pregnancies", 0, 20, 1)
Glucose = st.sidebar.number_input("Glucose", 0, 300, 120)
BloodPressure = st.sidebar.number_input("Blood Pressure", 0, 200, 70)
SkinThickness = st.sidebar.number_input("Skin Thickness", 0, 100, 20)
Insulin = st.sidebar.number_input("Insulin", 0, 900, 80)
BMI = st.sidebar.number_input("BMI", 0.0, 70.0, 25.0)
DPF = st.sidebar.number_input("Diabetes Pedigree Function", 0.0, 5.0, 0.5)
Age = st.sidebar.number_input("Age", 1, 120, 30)

features = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                      Insulin, BMI, DPF, Age]])

if st.button("Predict"):
    scaled = scaler.transform(features)
    prediction = model.predict(scaled)
    probability = model.predict_proba(scaled)[0][1]

    if prediction[0] == 1:
        st.error(f"High risk of diabetes ({probability*100:.2f}%)")
    else:
        st.success(f"Low risk of diabetes ({probability*100:.2f}%)")
