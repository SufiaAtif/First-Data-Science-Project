# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load artifacts
rf_model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoders.pkl")          # dict
model_features = joblib.load("model_features.pkl")  # list of column names used in training

st.title("Student Depression Prediction App")
st.write("Predicts whether a student is likely to be depressed based on inputs.")

def user_input_features():
    gender = st.selectbox("Gender", ("Male", "Female"))
    age = st.number_input("Age", min_value=15, max_value=75, value=25)
    academic_pressure = st.slider("Academic Pressure (1-5)", 1, 5, 3)
    work_pressure = st.slider("Work Pressure (0-2)", 0, 2, 0)
    cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    study_satisfaction = st.slider("Study Satisfaction (1-5)", 1, 5, 3)
    job_satisfaction = st.slider("Job Satisfaction (1-5)", 1, 5, 3)
    sleep_duration = st.selectbox("Sleep Duration", ["<5 hours", "5-6 hours", "6-7 hours", "7-8 hours", ">8 hours"])
    dietary_habits = st.selectbox("Dietary Habits", ["Poor", "Average", "Good", "Very Good"])
    degree = st.selectbox("Degree", ["B.Tech", "M.Tech", "BBA", "MBA", "Other"])
    suicidal_thoughts = st.selectbox("Ever had suicidal thoughts?", ["Yes", "No"])
    work_study_hours = st.number_input("Work/Study Hours per day", 0, 24, 8)
    financial_stress = st.slider("Financial Stress (1-5)", 1, 5, 3)
    family_history = st.selectbox("Family History of Mental Illness", ["Yes", "No"])
    # Optional city & profession - include blanks if not selected
    city = st.text_input("City (optional) — type as seen in dataset or leave blank)")
    profession = st.text_input("Profession (optional) — type as seen in dataset or leave blank)")

    data = {
        "Gender": [gender],
        "Age": [age],
        "Academic Pressure": [academic_pressure],
        "Work Pressure": [work_pressure],
        "CGPA": [cgpa],
        "Study Satisfaction": [study_satisfaction],
        "Job Satisfaction": [job_satisfaction],
        "Work/Study Hours": [work_study_hours],
        "Financial Stress": [financial_stress],
        "Have you ever had suicidal thoughts ?": [suicidal_thoughts],
        "Family History of Mental Illness": [family_history],
        "Sleep Duration": [sleep_duration],
        "Dietary Habits": [dietary_habits],
        "Degree": [degree],
        "City": [city],
        "Profession": [profession]
    }

    input_df = pd.DataFrame(data)
    return input_df

input_raw = user_input_features()
st.subheader("Raw Inputs")
st.write(input_raw)

# Preprocessing to match training pipeline
# -------------------------------------------------------------
# ✔ FIXED PREPROCESSING FUNCTION
# -------------------------------------------------------------
def preprocess_input(df_input, encoders, scaler, model_features):
    X = df_input.copy()

    # 1) ENGINEERED FEATURES
    X['Stress_Score'] = X['Academic Pressure'] + X['Work Pressure'] + X['Financial Stress']
    X['Satisfaction_Score'] = X['Study Satisfaction'] + X['Job Satisfaction']

    # 2) LABEL ENCODING (safe)
    for col, le in encoders.items():
        if col in X.columns:
            def safe_map(v):
                try:
                    return le.transform([v])[0]
                except:
                    return 0   # fallback
            X[col] = X[col].astype(str).apply(safe_map)

    # 3) ONE-HOT MATCHING TRAINING COLUMNS
    categorical_cols = ['Sleep Duration', 'Dietary Habits', 'Degree', 'City', 'Profession']

    for col in categorical_cols:
        if col in X.columns:

            # possible training columns
            train_cols = [c for c in model_features if c.startswith(col + '_')]

            # create 0-filled vector
            one_hot = {c: 0 for c in train_cols}

            # value user selected
            value = X[col].iloc[0]
            dummy_name = f"{col}_{value}"

            # if this dummy exists in training → activate it
            if dummy_name in one_hot:
                one_hot[dummy_name] = 1

            # add to dataframe
            for k, v in one_hot.items():
                X[k] = v

            X.drop(columns=[col], inplace=True)

    # 4) REINDEX to full model feature list
    X = X.reindex(columns=model_features, fill_value=0)

    # 5) SCALE NUMERIC COLUMNS
    if hasattr(scaler, "feature_names_in_"):
        num_cols = scaler.feature_names_in_
        X[num_cols] = scaler.transform(X[num_cols])

    return X

X_proc = preprocess_input(input_raw, encoders, scaler, model_features)

st.subheader("Processed Input (ready for model)")
st.write(X_proc)

# Prediction
prediction = rf_model.predict(X_proc)
prediction_prob = rf_model.predict_proba(X_proc)

st.subheader("Prediction")
st.write("Depressed" if int(prediction[0]) == 1 else "Not Depressed")

st.subheader("Prediction probability (class 0 / class 1)")
st.write(prediction_prob)
