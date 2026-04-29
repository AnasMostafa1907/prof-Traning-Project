import streamlit as st
import numpy as np
import joblib

# 1. LOAD MODELS & TOOLS
@st.cache_resource # Keeps models in memory for faster loading
def load_assets():
    models = {
        "Decision Tree": joblib.load("dt_model.pkl"),
        "Naive Bayes": joblib.load("nb_model.pkl"),
        "Random Forest": joblib.load("rf_model.pkl"),
        "Neural Network": joblib.load("mlp_model.pkl")
    }
    return models, joblib.load("scaler.pkl"), joblib.load("label_encoder.pkl")

models, scaler, le = load_assets()

# 2. PAGE SETUP
st.set_page_config(page_title="Grade Predictor", page_icon="🎓")
st.title("🎓 Student Final Grade Prediction")

# 3. INPUT FORM
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        attendance = st.number_input("Attendance (%)", 0.0, 100.0, 85.0)
        seventh = st.number_input("7th Week Grade (0–30)", 0.0, 30.0, 20.0)
        twelfth = st.number_input("12th Week Grade (0–20)", 0.0, 20.0, 15.0)
    with col2:
        coursework = st.number_input("Coursework (0–10)", 0.0, 10.0, 8.0)
        how_hard = st.slider("Course Difficulty (1–5)", 1, 5, 3)
    
    submit = st.form_submit_button("Predict Final Grade")

# 4. PREDICTION LOGIC
if submit:
    total_score = seventh + twelfth + coursework
    # Prepare input data
    X = np.array([[attendance, seventh, twelfth, coursework, how_hard, total_score]])
    X_scaled = scaler.transform(X)

    st.subheader("Predictions:")
    
    for name, model in models.items():
        # Predict Class
        pred_idx = model.predict(X_scaled)
        grade = le.inverse_transform(pred_idx)[0]
        
        # Calculate Confidence
        if hasattr(model, "predict_proba"):
            prob = np.max(model.predict_proba(X_scaled)) * 100
            st.success(f"**{name}**: {grade} (Confidence: {prob:.2f}%)")
        else:
            st.success(f"**{name}**: {grade}")

st.caption("⚠️ Predictions are estimates based on historical data.")