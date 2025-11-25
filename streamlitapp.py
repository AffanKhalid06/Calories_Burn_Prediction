import streamlit as st
import pandas as pd
import numpy as np
import joblib

MODEL_PATH = "model_pipeline_ols.pkl"

try:
    model = joblib.load(MODEL_PATH)
except:
    st.error("Model file not found! Upload model_pipeline_ols.pkl in the same folder.")
    st.stop()

st.title("Gym Calories Burn Prediction App")
st.write("""
Enter your workout details and personal information below, and the model will predict 
the calories you're expected to burn in this session.
""")

# User Inputs

col1, col2 = st.columns(2)

with col1:
    Age = st.number_input("Age (years)", min_value=10, max_value=80, value=25)
    Weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0)
    Height = st.number_input("Height (m)", min_value=1.2, max_value=2.2, value=1.70)
    Session_Duration = st.number_input("Session Duration (hours)", min_value=0.1, max_value=4.0, value=1.0)
    Water_Intake = st.number_input("Water Intake (liters)", min_value=0.5, max_value=6.0, value=2.0)

with col2:
    Max_BPM = st.number_input("Max BPM", min_value=80, max_value=220, value=170)
    Avg_BPM = st.number_input("Avg BPM", min_value=60, max_value=200, value=130)
    Resting_BPM = st.number_input("Resting BPM", min_value=40, max_value=120, value=70)
    Fat_Percentage = st.number_input("Body Fat %", min_value=5.0, max_value=45.0, value=18.0)
    Workout_Frequency = st.number_input("Workout Frequency (days/week)", min_value=1, max_value=7, value=4)

# Categorical inputs
Gender = st.selectbox("Gender", ["Female", "Male"])
Workout_Type = st.selectbox("Workout Type", ["Cardio", "Strength", "HIIT", "Yoga"])
Experience_Level = st.selectbox("Experience Level (1=Beginner, 2=Intermediate, 3=Expert)", [1, 2, 3])

BMI = Weight / (Height * Height)


input_data = pd.DataFrame({
    "Age": [Age],
    "Gender": [Gender],
    "Weight (kg)": [Weight],
    "Height (m)": [Height],
    "Max_BPM": [Max_BPM],
    "Avg_BPM": [Avg_BPM],
    "Resting_BPM": [Resting_BPM],
    "Session_Duration (hours)": [Session_Duration],
    "Workout_Type": [Workout_Type],
    "Fat_Percentage": [Fat_Percentage],
    "Water_Intake (liters)": [Water_Intake],
    "Workout_Frequency (days/week)": [Workout_Frequency],
    "Experience_Level": [Experience_Level],
    "BMI": [BMI]
})


if st.button("Predict Calories Burned"):
    prediction = model.predict(input_data)[0]
    st.success(f"Estimated Calories Burned: **{prediction:.2f} kcal**")

    st.write("### Your Input Data")
    st.dataframe(input_data)
