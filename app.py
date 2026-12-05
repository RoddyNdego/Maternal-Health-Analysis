import streamlit as st
import pandas as pd
import numpy as np
import joblib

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
    /* Global Fonts & Background */
    body {
        font-family: 'Inter', sans-serif;
        background-color: #F8FAFC;
    }
    .header-title {
        color: #0F172A;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0px;
    }
    .header-sub {
        color: #64748B;
        font-size: 1.05rem;
        margin-bottom: 25px;
    }
    /* Cards */
    .input-card {
        background-color: #FFFFFF;
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        border: 1px solid #E2E8F0;
        margin-bottom: 20px;
    }
    .result-card-high {
        background-color: #FEF2F2;
        border-left: 8px solid #EF4444;
        padding: 24px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .result-card-mid {
        background-color: #FFFBEB;
        border-left: 8px solid #F59E0B;
        padding: 24px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .result-card-low {
        background-color: #ECFDF5;
        border-left: 8px solid #10B981;
        padding: 24px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .badge-high {
        background-color: #EF4444;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1rem;
        display: inline-block;
    }
    .badge-mid {
        background-color: #F59E0B;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1rem;
        display: inline-block;
    }
    .badge-low {
        background-color: #10B981;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1rem;
        display: inline-block;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

# Load Trained Model Artifacts
@st.cache_resource
def load_model_pipeline():
    scaler = joblib.load('/home/user/workspace/scaler.joblib')
    model = joblib.load('/home/user/workspace/best_rbf_svm.joblib')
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
    st.session_state.age = 28
    st.session_state.sys_bp = 120
    st.session_state.dia_bp = 80
    st.session_state.bs = 7.0
    st.session_state.body_temp = 98.6
    st.session_state.heart_rate = 76

with preset_col1:
    if st.button("🟢 Normal Pregnancy", use_container_width=True):
        st.session_state.age = 25
        st.session_state.sys_bp = 110
        st.session_state.dia_bp = 70
        st.session_state.bs = 6.0
        st.session_state.body_temp = 98.0
        st.session_state.heart_rate = 72

with preset_col2:
    if st.button("🟡 Moderate Risk", use_container_width=True):
        st.session_state.age = 32
        st.session_state.sys_bp = 130
        st.session_state.dia_bp = 85
        st.session_state.bs = 8.0
        st.session_state.body_temp = 98.6
        st.session_state.heart_rate = 80

with preset_col3:
    if st.button("🔴 Gestational Diabetes (High)", use_container_width=True):
        st.session_state.age = 35
        st.session_state.sys_bp = 125
        st.session_state.dia_bp = 80
        st.session_state.bs = 15.0
        st.session_state.body_temp = 98.6
        st.session_state.heart_rate = 86

with preset_col4:
    if st.button("🚨 Severe Preeclampsia (High)", use_container_width=True):
        st.session_state.age = 38
        st.session_state.sys_bp = 160
        st.session_state.dia_bp = 100
        st.session_state.bs = 11.0
        st.session_state.body_temp = 99.2
        st.session_state.heart_rate = 92

st.markdown("<br>", unsafe_allow_html=True)

# Main Form Area
col_left, col_right = st.columns([1.1, 1], gap="large")

with col_left:
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.subheader("📋 Enter Patient Vital Signs")
    
    col_a, col_b = st.columns(2)
    with col_a:
        age = st.number_input("Maternal Age (years)", min_value=10, max_value=70, value=st.session_state.age, key='inp_age')
        sys_bp = st.number_input("Systolic BP (mmHg)", min_value=70, max_value=200, value=st.session_state.sys_bp, key='inp_sys')
        dia_bp = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=130, value=st.session_state.dia_bp, key='inp_dia')

    with col_b:
        bs = st.number_input("Blood Sugar (mmol/L)", min_value=3.0, max_value=25.0, value=float(st.session_state.bs), step=0.1, key='inp_bs')
        body_temp = st.number_input("Body Temperature (°F)", min_value=95.0, max_value=105.0, value=float(st.session_state.body_temp), step=0.1, key='inp_temp')
        heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=150, value=st.session_state.heart_rate, key='inp_hr')

    patient_id = st.text_input("Patient ID / Name (Optional)", value="PT-2026-0842")
    st.markdown('</div>', unsafe_allow_html=True)

# Model Inference Execution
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
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="badge-high">🚨 HIGH RISK PREDICTION</span>
                <span style="font-size: 1.3rem; font-weight: 700; color: #991B1B;">{pred_probs[2]*100:.1f}% Confidence</span>
            </div>
            <h3 style="color: #991B1B; margin-top: 15px; margin-bottom: 5px;">Patient: {patient_id}</h3>
            <p style="color: #7F1D1D; font-size: 1rem; line-height: 1.5;">
                <b>Recommended Clinical Action:</b><br/>
                • <b>Immediate Emergency Specialist Referral</b> required within 24 hours.<br/>
                • Schedule emergency maternal-fetal assessment.<br/>
                • Administer blood pressure and blood glucose monitoring protocol.
            </p>
        </div>
        """, unsafe_allow_html=True)
    elif pred_class == 1: # Mid Risk
        st.markdown(f"""
        <div class="result-card-mid">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="badge-mid">⚠️ MID RISK PREDICTION</span>
                <span style="font-size: 1.3rem; font-weight: 700; color: #92400E;">{pred_probs[1]*100:.1f}% Confidence</span>
            </div>
            <h3 style="color: #92400E; margin-top: 15px; margin-bottom: 5px;">Patient: {patient_id}</h3>
            <p style="color: #78350F; font-size: 1rem; line-height: 1.5;">
                <b>Recommended Clinical Action:</b><br/>
                • Heightened clinic monitoring.<br/>
                • Follow-up antenatal visit scheduled in <b>2 weeks</b>.<br/>
                • Provide dietary and lifestyle guidance for glucose/BP management.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else: # Low Risk
        st.markdown(f"""
        <div class="result-card-low">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span class="badge-low">✅ LOW RISK PREDICTION</span>
                <span style="font-size: 1.3rem; font-weight: 700; color: #065F46;">{pred_probs[0]*100:.1f}% Confidence</span>
            </div>
            <h3 style="color: #065F46; margin-top: 15px; margin-bottom: 5px;">Patient: {patient_id}</h3>
            <p style="color: #064E3B; font-size: 1rem; line-height: 1.5;">
                <b>Recommended Clinical Action:</b><br/>
                • Continue standard routine antenatal care schedule.<br/>
                • Next routine clinic visit in <b>4 weeks</b>.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Class Probability Gauge Bar
    st.markdown("##### Predicted Risk Distribution")
    p_low, p_mid, p_high = pred_probs[0]*100, pred_probs[1]*100, pred_probs[2]*100
    
    st.write(f"🟢 **Low Risk:** {p_low:.1f}%")
    st.progress(int(p_low))
    st.write(f"🟡 **Mid Risk:** {p_mid:.1f}%")
    st.progress(int(p_mid))
    st.write(f"🔴 **High Risk:** {p_high:.1f}%")
    st.progress(int(p_high))

    # Physiological Key Trigger Warnings
    st.markdown("##### 🔍 Primary Clinical Risk Drivers")
    triggers = []
    if bs >= 10.0:
        triggers.append(f"⚠️ **Severe Blood Sugar Elevation ({bs} mmol/L)** - Hyperglycemia risk")
    elif bs >= 7.5:
        triggers.append(f"⚠️ **Elevated Blood Sugar ({bs} mmol/L)** - Gestational glucose intolerance")
        
    if sys_bp >= 140 or dia_bp >= 90:
        triggers.append(f"⚠️ **Hypertension Threshold Met ({sys_bp}/{dia_bp} mmHg)** - Preeclampsia risk")
    elif sys_bp >= 130 or dia_bp >= 85:
        triggers.append(f"⚠️ **Borderline High Blood Pressure ({sys_bp}/{dia_bp} mmHg)**")
        
    if age >= 35:
        triggers.append(f"⚠️ **Advanced Maternal Age ({age} yrs)**")
        
    if not triggers:
        st.success("✅ All vital signs within normal baseline clinical thresholds.")
    else:
        for t in triggers:
            st.markdown(t)

# Footer
st.markdown("<hr>", unsafe_allow_html=True)
st.caption("DataHarbor Analytics Clinical Decision Support System | CS4232 Machine Learning Model (RBF Kernel SVM, Trained on UCI Maternal Health Risk Dataset)")
