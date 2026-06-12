"""
Heart Disease Prediction - Streamlit Web Dashboard
-----------------------------------------------------
Run with:  streamlit run app.py

This dashboard:
  1. Lets a user enter a patient's medical details.
  2. Loads the pre-trained ML model (model.pkl), scaler (scaler.pkl)
     and feature column order (feature_columns.pkl).
  3. Predicts whether the patient is likely to have heart disease.
  4. Shows the model's overall performance (from metrics.json) and
     basic dataset exploration charts for demo purposes.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Page config
# ------------------------------------------------------------
st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")

# ------------------------------------------------------------
# Load saved artifacts
# ------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    with open("metrics.json", "r") as f:
        metrics = json.load(f)
    return model, scaler, feature_columns, metrics

@st.cache_data
def load_data():
    return pd.read_csv("dataset.csv")

model, scaler, feature_columns, metrics = load_artifacts()
dataset = load_data()

NUMERIC_COLS = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
CATEGORICAL_COLS = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

# ------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------
st.sidebar.title("❤️ Heart Disease Predictor")
page = st.sidebar.radio("Navigate", ["Prediction", "Model Performance", "Data Exploration"])

# ==============================================================
# PAGE 1: PREDICTION
# ==============================================================
if page == "Prediction":
    st.title("Heart Disease Risk Prediction")
    st.write("Enter the patient's details below and click **Predict** to check the risk of heart disease.")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=20, max_value=100, value=50)
        sex = st.selectbox("Sex", options=[("Male", 1), ("Female", 0)], format_func=lambda x: x[0])[1]
        cp = st.selectbox(
            "Chest Pain Type (cp)",
            options=[(0, "Typical Angina"), (1, "Atypical Angina"), (2, "Non-anginal Pain"), (3, "Asymptomatic")],
            format_func=lambda x: f"{x[0]} - {x[1]}"
        )[0]
        trestbps = st.number_input("Resting Blood Pressure (trestbps)", min_value=80, max_value=220, value=120)

    with col2:
        chol = st.number_input("Serum Cholesterol (chol)", min_value=100, max_value=600, value=200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", options=[(0, "No"), (1, "Yes")], format_func=lambda x: f"{x[0]} - {x[1]}")[0]
        restecg = st.selectbox(
            "Resting ECG Result (restecg)",
            options=[(0, "Normal"), (1, "ST-T abnormality"), (2, "LV hypertrophy")],
            format_func=lambda x: f"{x[0]} - {x[1]}"
        )[0]
        thalach = st.number_input("Max Heart Rate Achieved (thalach)", min_value=60, max_value=220, value=150)

    with col3:
        exang = st.selectbox("Exercise Induced Angina (exang)", options=[(0, "No"), (1, "Yes")], format_func=lambda x: f"{x[0]} - {x[1]}")[0]
        oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
        slope = st.selectbox(
            "Slope of ST Segment (slope)",
            options=[(0, "Upsloping"), (1, "Flat"), (2, "Downsloping")],
            format_func=lambda x: f"{x[0]} - {x[1]}"
        )[0]
        ca = st.selectbox("Number of Major Vessels (ca)", options=[0, 1, 2, 3, 4])
        thal = st.selectbox(
            "Thalassemia (thal)",
            options=[(0, "Unknown"), (1, "Normal"), (2, "Fixed Defect"), (3, "Reversible Defect")],
            format_func=lambda x: f"{x[0]} - {x[1]}"
        )[0]

    if st.button("Predict", type="primary"):
        # Build a single-row dataframe matching the original dataset structure
        input_dict = {
            'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
            'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
            'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
        }
        input_df = pd.DataFrame([input_dict])

        # Apply the same preprocessing pipeline (get_dummies + scaling)
        input_processed = pd.get_dummies(input_df, columns=CATEGORICAL_COLS)

        # Align columns with training feature set (fill missing dummy columns with 0)
        for col in feature_columns:
            if col not in input_processed.columns:
                input_processed[col] = 0
        input_processed = input_processed[feature_columns]

        # Scale numeric columns using the SAME scaler fitted during training
        input_processed[NUMERIC_COLS] = scaler.transform(input_processed[NUMERIC_COLS])

        prediction = model.predict(input_processed)[0]
        proba = model.predict_proba(input_processed)[0] if hasattr(model, "predict_proba") else None

        st.markdown("---")
        if prediction == 1:
            st.error("⚠️ The model predicts **High Risk of Heart Disease**.")
        else:
            st.success("✅ The model predicts **Low Risk of Heart Disease**.")

        if proba is not None:
            st.write(f"Confidence — No Disease: **{proba[0]*100:.2f}%**, Heart Disease: **{proba[1]*100:.2f}%**")

        st.caption("Note: This is a prediction made by a machine learning model trained on the UCI Heart Disease dataset, and is for academic demonstration purposes only — not actual medical advice.")

# ==============================================================
# PAGE 2: MODEL PERFORMANCE
# ==============================================================
elif page == "Model Performance":
    st.title("Model Performance & Comparison")

    best = metrics["best"]
    comparison = metrics["comparison"]

    st.subheader(f"Best Model: {best['model_name']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{best['accuracy']*100:.2f}%")
    c2.metric("Precision", f"{best['precision']*100:.2f}%")
    c3.metric("Recall", f"{best['recall']*100:.2f}%")
    c4.metric("F1 Score", f"{best['f1_score']*100:.2f}%")

    st.subheader("Confusion Matrix (Test Set)")
    cm = np.array(best["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.matshow(cm, cmap='Blues', alpha=0.7)
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, str(val), ha='center', va='center', fontsize=14)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No Disease", "Disease"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No Disease", "Disease"])
    st.pyplot(fig)

    st.subheader("Comparison Across Models (Test Set)")
    comp_df = pd.DataFrame(comparison).T
    comp_df = comp_df.rename(columns={
        "validation_accuracy": "Validation Acc",
        "test_accuracy": "Test Acc",
        "test_precision": "Precision",
        "test_recall": "Recall",
        "test_f1": "F1 Score"
    })
    st.dataframe((comp_df * 100).round(2).astype(str) + "%")

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    comp_df["Test Acc"].plot(kind="bar", ax=ax2, color="#d62728")
    ax2.set_ylabel("Test Accuracy")
    ax2.set_title("Model Comparison - Test Accuracy")
    plt.xticks(rotation=20)
    st.pyplot(fig2)

# ==============================================================
# PAGE 3: DATA EXPLORATION
# ==============================================================
else:
    st.title("Dataset Exploration (EDA)")
    st.write("A quick look at the dataset used to train this model (UCI Heart Disease dataset, 303 records).")

    st.subheader("Sample Data")
    st.dataframe(dataset.head(10))

    st.subheader("Statistical Summary")
    st.dataframe(dataset.describe())

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Target Class Distribution")
        fig, ax = plt.subplots()
        dataset['target'].value_counts().plot(kind='bar', color=['green', 'red'], ax=ax)
        ax.set_xticklabels(['No Disease (0)', 'Disease (1)'], rotation=0)
        ax.set_ylabel("Count")
        st.pyplot(fig)

    with col2:
        st.subheader("Age Distribution")
        fig, ax = plt.subplots()
        dataset['age'].plot(kind='hist', bins=15, color='skyblue', ax=ax)
        ax.set_xlabel("Age")
        st.pyplot(fig)

    st.subheader("Feature Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 8))
    cax = ax.matshow(dataset.corr(), cmap='coolwarm')
    fig.colorbar(cax)
    ax.set_xticks(range(len(dataset.columns)))
    ax.set_yticks(range(len(dataset.columns)))
    ax.set_xticklabels(dataset.columns, rotation=90)
    ax.set_yticklabels(dataset.columns)
    st.pyplot(fig)
