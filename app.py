import sys
import os
import subprocess

# Auto-install joblib and dependencies if missing (e.g., on Streamlit Cloud)
try:
    import joblib
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "joblib"])
    import joblib

try:
    import pandas as pd
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas"])
    import pandas as pd

try:
    import scikit_learn
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])

import numpy as np
import streamlit as st

# Base Directory Resolution for Deployment Compatibility
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def get_file_path(filename):
    """Finds file relative to current script directory or workspace root."""
    path1 = os.path.join(BASE_DIR, filename)
    path2 = os.path.join(os.getcwd(), filename)
    if os.path.exists(path1):
        return path1
    elif os.path.exists(path2):
        return path2
    return filename

# Set Page Config
st.set_page_config(
    page_title="Maternal Health Risk Triage Tool",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Healthcare Styling CSS
st.markdown("""
<style>
    body { font-family: 'Inter', sans-serif; background-color: #F8FAFC; }
    .header-title { color: #0F172A; font-size: 2.2rem; font-weight: 800; margin-bottom: 0px; }
    .header-sub { color: #64748B; font-size: 1.05rem; margin-bottom: 25px; }
    .input-card { background-color: #FFFFFF; padding: 24px; border-radius: 12px; border: 1px solid #E2E8F0; margin-bottom: 20px; }
    .result-card-high { background-color: #FEF2F2; border-left: 8px solid #EF4444; padding: 24px; border-radius: 12px; margin-bottom: 20px; }
    .result-card-mid { background-color: #FFFBEB; border-left: 8px solid #F59E0B; padding: 24px; border-radius: 12px; margin-bottom: 20px; }
    .result-card-low { background-color: #ECFDF5; border-left: 8px solid #10B981; padding: 24px; border-radius: 12px; margin-bottom: 20px; }
    .badge-high { background-color: #EF4444; color: white; padding: 6px 14px; border-radius: 20px; font-weight: 700; }
    .badge-mid { background-color: #F59E0B; color: white; padding: 6px 14px; border-radius: 20px; font-weight: 700; }
    .badge-low { background-color: #10B981; color: white; padding: 6px 14px; border-radius: 20px; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# Load Trained Model Artifacts
@st.cache_resource
def load_model_pipeline():
    scaler_path = get_file_path('scaler.joblib')
    model_path = get_file_path('best_rbf_svm.joblib')
    
    scaler = joblib.load(scaler_path)
    model = joblib.load(model_path)
    return scaler, model

scaler, model = load_model_pipeline()
inv_risk_map = {0: 'Low Risk', 1: 'Mid Risk', 2: 'High Risk'}

# Header Banner
st.markdown('<div class="header-title">🩺 Maternal Health Risk Decision Support</div>', unsafe_allow_html=True)
st.markdown('<div class="header-sub">Antenatal Clinical Risk Stratification Tool for Rapid Patient Triage</div>', unsafe_allow_html=True)

# Preset Patient Selector Buttons
st.markdown("##### ⚡ Quick Clinical Presets")
preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)

if 'age' not in st.session_state:
    st.session_state.age, st.session_state.sys_bp, st.session_state.dia_bp = 28, 120, 80
    st.session_state.bs, st.session_state.body_temp, st.session_state.heart_rate = 7.0, 98.6, 76

with preset_col1:
    if st.button("🟢 Normal Pregnancy", use_container_width=True):
        st.session_state.age, st.session_state.sys_bp, st.session_state.dia_bp = 25, 110, 70
        st.session_state.bs, st.session_state.body_temp, st.session_state.heart_rate = 6.0, 98.0, 72

with preset_col2:
    if st.button("🟡 Moderate Risk", use_container_width=True):
        st.session_state.age, st.session_state.sys_bp, st.session_state.dia_bp = 32, 130, 85
        st.session_state.bs, st.session_state.body_temp, st.session_state.heart_rate = 8.0, 98.6, 80

with preset_col3:
    if st.button("🔴 Gestational Diabetes (High)", use_container_width=True):
        st.session_state.age, st.session_state.sys_bp, st.session_state.dia_bp = 35, 125, 80
        st.session_state.bs, st.session_state.body_temp, st.session_state.heart_rate = 15.0, 98.6, 86

with preset_col4:
    if st.button("🚨 Severe Preeclampsia (High)", use_container_width=True):
        st.session_state.age, st.session_state.sys_bp, st.session_state.dia_bp = 38, 160, 100
        st.session_state.bs, st.session_state.body_temp, st.session_state.heart_rate = 11.0, 99.2, 92

# Main Form Inputs Area
col_left, col_right = st.columns([1.1, 1], gap="large")

with col_left:
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.subheader("📋 Enter Patient Vital Signs")
    
    col_a, col_b = st.columns(2)
    with col_a:
        age = st.number_input("Maternal Age (years)", min_value=10, max_value=70, value=st.session_state.age)
        sys_bp = st.number_input("Systolic BP (mmHg)", min_value=70, max_value=200, value=st.session_state.sys_bp)
        dia_bp = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=130, value=st.session_state.dia_bp)

    with col_b:
        bs = st.number_input("Blood Sugar (mmol/L)", min_value=3.0, max_value=25.0, value=float(st.session_state.bs), step=0.1)
        body_temp = st.number_input("Body Temperature (°F)", min_value=95.0, max_value=105.0, value=float(st.session_state.body_temp), step=0.1)
        heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=150, value=st.session_state.heart_rate)

    patient_id = st.text_input("Patient ID / Name (Optional)", value="PT-2026-0842")
    st.markdown('</div>', unsafe_allow_html=True)

# Run Inference with Trained Scaler and RBF Kernel SVM Model
input_df = pd.DataFrame([[age, sys_bp, dia_bp, bs, body_temp, heart_rate]],
                        columns=['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate'])
input_scaled = scaler.transform(input_df)
pred_class = model.predict(input_scaled)[0]
pred_probs = model.predict_proba(input_scaled)[0]

with col_right:
    st.subheader("📊 Model Triage Output")
    
    if pred_class == 2: # High Risk
        st.markdown(f"""
        <div class="result-card-high">
            <span class="badge-high">🚨 HIGH RISK PREDICTION ({pred_probs[2]*100:.1f}% Confidence)</span>
            <p style="margin-top: 10px;"><b>Action:</b> Immediate Emergency Specialist Referral required within 24 hours.</p>
        </div>
        """, unsafe_allow_html=True)
    elif pred_class == 1: # Mid Risk
        st.markdown(f"""
        <div class="result-card-mid">
            <span class="badge-mid">⚠️ MID RISK PREDICTION ({pred_probs[1]*100:.1f}% Confidence)</span>
            <p style="margin-top: 10px;"><b>Action:</b> Increased monitoring at local health clinic; follow-up visit in 2 weeks.</p>
        </div>
        """, unsafe_allow_html=True)
    else: # Low Risk
        st.markdown(f"""
        <div class="result-card-low">
            <span class="badge-low">✅ LOW RISK PREDICTION ({pred_probs[0]*100:.1f}% Confidence)</span>
            <p style="margin-top: 10px;"><b>Action:</b> Continue standard routine antenatal care schedule.</p>
        </div>
        """, unsafe_allow_html=True)

    # Class Probability Progress Bars
    st.write(f"🟢 Low Risk: {pred_probs[0]*100:.1f}%")
    st.progress(int(pred_probs[0]*100))
    st.write(f"🟡 Mid Risk: {pred_probs[1]*100:.1f}%")
    st.progress(int(pred_probs[1]*100))
    st.write(f"🔴 High Risk: {pred_probs[2]*100:.1f}%")
    st.progress(int(pred_probs[2]*100))
