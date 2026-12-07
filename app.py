import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("heart_failure_model.joblib")

st.set_page_config(page_title="Heart Failure AI", page_icon="❤️")

st.title("Heart Failure Prediction App")
st.write("Enter patient information to get a prediction.")

st.sidebar.title("Project Information")
st.sidebar.write("Student: Rahma Bisher Fathi")
st.sidebar.write("Model: Random Forest")

st.subheader("Patient Information")

age = st.number_input("Age", 1, 120, 60)
anaemia = st.selectbox("Anaemia", [0, 1])
creatinine_phosphokinase = st.number_input("Creatinine Phosphokinase", 0, 10000, 250)
diabetes = st.selectbox("Diabetes", [0, 1])
ejection_fraction = st.number_input("Ejection Fraction", 1, 100, 38)
high_blood_pressure = st.selectbox("High Blood Pressure", [0, 1])
platelets = st.number_input("Platelets", 0.0, 1000000.0, 250000.0)
serum_creatinine = st.number_input("Serum Creatinine", 0.1, 20.0, 1.0)
serum_sodium = st.number_input("Serum Sodium", 100, 200, 137)
sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
smoking = st.selectbox("Smoking", [0, 1])
time = st.number_input("Follow-up Time", 1, 300, 100)

if st.button("Predict"):
    patient = pd.DataFrame([{
        "age": age,
        "anaemia": anaemia,
        "creatinine_phosphokinase": creatinine_phosphokinase,
        "diabetes": diabetes,
        "ejection_fraction": ejection_fraction,
        "high_blood_pressure": high_blood_pressure,
        "platelets": platelets,
        "serum_creatinine": serum_creatinine,
        "serum_sodium": serum_sodium,
        "sex": sex,
        "smoking": smoking,
        "time": time
    }])

    prediction = model.predict(patient)[0]
    probability = model.predict_proba(patient)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Prediction: Higher risk in the dataset")
    else:
        st.success("Prediction: Lower risk in the dataset")

    st.write("Prediction probability:")
    st.write(f"{max(probability) * 100:.2f}%")

st.subheader("Model Comparison")

comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Accuracy": [81.67, 83.33]
})

st.table(comparison)

st.info("Educational project only. This app is not a medical diagnosis tool.")
