import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="KidneyGuard AI", page_icon="🩺", layout="wide")

st.markdown(
    """
    <style>
        :root {
            --bg: #f3f8ff;
            --panel: rgba(255,255,255,0.82);
            --primary: #2563eb;
            --primary-strong: #1d4ed8;
            --secondary: #06b6d4;
            --success: #10b981;
            --danger: #ef4444;
            --warning: #f59e0b;
            --text: #0f172a;
            --muted: #52607a;
            --border: rgba(148, 163, 184, 0.28);
            --shadow: rgba(30, 64, 175, 0.16);
        }

        html, body, [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at top left, rgba(59, 130, 246, 0.12), transparent 32%),
                        radial-gradient(circle at bottom right, rgba(14, 165, 233, 0.10), transparent 28%),
                        linear-gradient(180deg, #eff7ff 0%, #f8fbff 32%, #edf6ff 100%);
            color: var(--text);
        }

        .stApp {
            color: var(--text);
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }

        .top-banner {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 42%, #0ea5e9 100%);
            border-radius: 24px;
            padding: 2rem 2rem 1.6rem 2rem;
            box-shadow: 0 18px 45px rgba(37, 99, 235, 0.22);
            margin-bottom: 1.25rem;
            border: 1px solid rgba(255,255,255,0.15);
        }

        .top-banner::after {
            content: "";
            position: absolute;
            inset: 0;
            background: radial-gradient(circle at top right, rgba(255,255,255,0.18), transparent 35%);
            pointer-events: none;
        }

        .top-banner h1 {
            position: relative;
            z-index: 1;
            margin: 0;
            color: white;
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: -0.04em;
        }

        .top-banner p {
            position: relative;
            z-index: 1;
            margin: 0.7rem 0 0 0;
            color: rgba(255,255,255,0.82);
            font-size: 1.02rem;
        }

        .info-chip {
            position: relative;
            z-index: 1;
            display: inline-block;
            background: rgba(255,255,255,0.12);
            color: white;
            border: 1px solid rgba(255,255,255,0.22);
            border-radius: 999px;
            padding: 0.42rem 0.9rem;
            font-size: 0.72rem;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin-top: 0.8rem;
            backdrop-filter: blur(8px);
        }

        .panel-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin: 1.2rem 0 1.6rem 0;
        }

        .mini-panel {
            background: rgba(255,255,255,0.8);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 8px 22px var(--shadow);
        }

        .mini-panel .label {
            color: var(--muted);
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
        }

        .mini-panel .value {
            margin-top: 0.4rem;
            font-size: 1.8rem;
            font-weight: 800;
            color: var(--text);
        }

        .mini-panel .note {
            margin-top: 0.3rem;
            font-size: 0.8rem;
            color: var(--muted);
        }

        .section-card {
            background: rgba(255,255,255,0.82);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
        }

        .section-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.35rem;
        }

        .eyebrow {
            color: var(--muted);
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
        }

        .section-title {
            margin: 0.1rem 0 0 0;
            color: var(--text);
            font-size: 1.25rem;
            font-weight: 800;
            letter-spacing: -0.03em;
        }

        .status-pill {
            display: inline-block;
            background: rgba(16, 185, 129, 0.08);
            color: #047857;
            border: 1px solid rgba(16, 185, 129, 0.2);
            border-radius: 999px;
            padding: 0.36rem 0.72rem;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        .metric-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.96), rgba(240,247,255,0.96));
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem;
            text-align: center;
            box-shadow: 0 12px 22px rgba(15, 23, 42, 0.06);
        }

        .metric-card .label {
            color: var(--muted);
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
        }

        .metric-card .value {
            margin-top: 0.45rem;
            font-size: 1.7rem;
            font-weight: 800;
            color: var(--text);
        }

        .prediction-panel {
            background: linear-gradient(135deg, rgba(255,255,255,0.96), rgba(239,246,255,0.98));
            border: 1px solid rgba(96, 165, 250, 0.18);
            border-radius: 22px;
            padding: 1.5rem 1.3rem;
            box-shadow: 0 18px 30px rgba(59, 130, 246, 0.08);
            margin-top: 1rem;
            margin-bottom: 1rem;
        }

        .prediction-title {
            font-size: 1rem;
            font-weight: 700;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.5rem;
        }

        .summary-table {
            border-radius: 14px;
            overflow: hidden;
        }

        h2 {
            color: var(--text);
            margin-bottom: 0.4rem;
            letter-spacing: -0.03em;
        }

        .stButton > button {
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
            color: white;
            border: none;
            border-radius: 14px;
            font-weight: 700;
            padding: 0.8rem 1.15rem;
            box-shadow: 0 10px 25px rgba(37, 99, 235, 0.22);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 14px 30px rgba(37, 99, 235, 0.26);
        }

        div[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f8fbff 0%, #eef6ff 100%);
        }

        .sidebar-section {
            background: rgba(255,255,255,0.82);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
        }

        .stSelectbox > div > div,
        .stNumberInput > div > div,
        .stTextInput > div > div {
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.28);
        }

        div[data-testid="stNumberInput"] label,
        div[data-testid="stSelectbox"] label,
        div[data-testid="stTextInput"] label {
            color: #1e293b !important;
            font-size: 0.82rem !important;
            font-weight: 700 !important;
            margin-bottom: 0.4rem !important;
        }

        div[data-testid="stNumberInput"] > div > div,
        div[data-testid="stSelectbox"] > div > div,
        div[data-testid="stTextInput"] > div > div {
            background: rgba(255,255,255,0.92) !important;
            border: 1px solid rgba(148, 163, 184, 0.38) !important;
            border-radius: 14px !important;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04) !important;
        }

        div[data-testid="stNumberInput"] input,
        div[data-testid="stSelectbox"] input,
        div[data-testid="stSelectbox"] div[role="combobox"],
        div[data-testid="stTextInput"] input {
            background: transparent !important;
            color: #0f172a !important;
            font-size: 1rem !important;
            font-weight: 600 !important;
        }

        div[data-testid="stNumberInput"] div[data-baseweb="input"] {
            background: transparent !important;
        }

        div[data-testid="stSelectbox"] div[role="button"],
        div[data-testid="stSelectbox"] div[data-baseweb="select"] {
            background: transparent !important;
            border: none !important;
        }

        .stDataFrame {
            border-radius: 16px;
        }

        .stAlert {
            border-radius: 14px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_resources():
    return joblib.load("kidney_model.pkl"), joblib.load("feature_names.pkl")

model, feature_names = load_resources()

st.markdown(
    """
    <div class="top-banner">
        <h1>🩺 KidneyGuard AI</h1>
        <p>Chronic Kidney Disease risk assessment using clinical indicators.</p>
        <div class="info-chip">AI Clinical Screening</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("KidneyGuard AI")
    st.caption("Early CKD risk assessment")

    st.markdown("""
    <div class="sidebar-section">
        <strong>About</strong><br>
        Educational ML project using a Random Forest model for kidney disease prediction.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-section">
        <strong>Clinical notes</strong><br>
        - Use patient lab values<br>
        - Prediction is supportive, not diagnostic<br>
        - Confirm with a physician
    </div>
    """, unsafe_allow_html=True)

st.markdown(
    """
    <div class="section-card">
        <div class="section-header">
            <div>
                <div class="eyebrow">Assessment</div>
                <h3 class="section-title">Clinical evaluation</h3>
            </div>
            <span class="status-pill">Ready</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="panel-grid">
        <div class="mini-panel">
            <div class="label">Clinical Focus</div>
            <div class="value">CKD</div>
            <div class="note">Risk screening</div>
        </div>
        <div class="mini-panel">
            <div class="label">Model</div>
            <div class="value">RF</div>
            <div class="note">Random forest</div>
        </div>
        <div class="mini-panel">
            <div class="label">Care Level</div>
            <div class="value">AI</div>
            <div class="note">Supportive assessment</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("Patient Information")
st.caption("Complete the form below to assess the risk of chronic kidney disease.")

with st.form("ckd_form"):
    c1, c2 = st.columns(2)

    with c1:
        age = st.number_input("Age", min_value=1.0, max_value=120.0, value=45.0, step=1.0)
        bp = st.number_input("Blood Pressure", min_value=40.0, max_value=200.0, value=80.0, step=1.0)
        sg = st.selectbox("Specific Gravity", [1.005, 1.010, 1.015, 1.020, 1.025])
        al = st.selectbox("Albumin", [0, 1, 2, 3, 4, 5])
        su = st.selectbox("Sugar", [0, 1, 2, 3, 4, 5])
        rbc = 0 if st.selectbox("Red Blood Cells", ["Normal", "Abnormal"]) == "Normal" else 1
        pc = 0 if st.selectbox("Pus Cell", ["Normal", "Abnormal"]) == "Normal" else 1
        pcc = 0 if st.selectbox("Pus Cell Clumps", ["Not Present", "Present"]) == "Not Present" else 1
        ba = 0 if st.selectbox("Bacteria", ["Not Present", "Present"]) == "Not Present" else 1
        bgr = st.number_input("Blood Glucose Random", min_value=50.0, max_value=500.0, value=120.0, step=1.0)
        bu = st.number_input("Blood Urea", min_value=1.0, max_value=400.0, value=36.0, step=1.0)
        sc = st.number_input("Serum Creatinine", min_value=0.1, max_value=20.0, value=1.2, step=0.1)

    with c2:
        sod = st.number_input("Sodium", min_value=100.0, max_value=180.0, value=140.0, step=1.0)
        pot = st.number_input("Potassium", min_value=1.0, max_value=10.0, value=4.5, step=0.1)
        hemo = st.number_input("Hemoglobin", min_value=3.0, max_value=20.0, value=14.0, step=0.1)
        pcv = st.number_input("Packed Cell Volume", min_value=10.0, max_value=60.0, value=40.0, step=1.0)
        wc = st.number_input("White Blood Cell Count", min_value=1000.0, max_value=30000.0, value=8000.0, step=100.0)
        rc = st.number_input("Red Blood Cell Count", min_value=1.0, max_value=10.0, value=5.0, step=0.1)
        htn = 1 if st.selectbox("Hypertension", ["No", "Yes"]) == "Yes" else 0
        dm = 1 if st.selectbox("Diabetes Mellitus", ["No", "Yes"]) == "Yes" else 0
        cad = 1 if st.selectbox("Coronary Artery Disease", ["No", "Yes"]) == "Yes" else 0
        appet = 1 if st.selectbox("Appetite", ["Poor", "Good"]) == "Good" else 0
        pe = 1 if st.selectbox("Pedal Edema", ["No", "Yes"]) == "Yes" else 0
        ane = 1 if st.selectbox("Anemia", ["No", "Yes"]) == "Yes" else 0

    submitted = st.form_submit_button("Predict CKD", use_container_width=True)

if submitted:
    vals = [age, bp, sg, al, su, rbc, pc, pcc, ba, bgr, bu, sc, sod, pot, hemo, pcv, wc, rc, htn, dm, cad, appet, pe, ane]
    df = pd.DataFrame([vals], columns=feature_names)
    pred = model.predict(df)[0]

    if hasattr(model, "predict_proba"):
        confidence = float(np.max(model.predict_proba(df))) * 100
    else:
        confidence = 0.0

    risk = "CKD Detected" if pred == 1 else "No CKD Detected"
    is_risk = pred == 1

    st.markdown(
        f"""
        <div class="prediction-panel">
            <div class="prediction-title">Prediction Result</div>
            <div style="font-size: 2rem; font-weight: 800; color: {'#dc2626' if is_risk else '#16a34a'}; margin-bottom: 0.4rem;">{risk}</div>
            <div style="color: #4b5563; font-size: 1rem;">Model confidence: <strong>{confidence:.2f}%</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            """
            <div class="metric-card">
                <div class="label">Risk</div>
                <div class="value">%.2f%%</div>
            </div>
            """ % confidence,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            """
            <div class="metric-card">
                <div class="label">Status</div>
                <div class="value">%s</div>
            </div>
            """ % ("High" if is_risk else "Low"),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            """
            <div class="metric-card">
                <div class="label">Action</div>
                <div class="value">%s</div>
            </div>
            """ % ("Consult Doctor" if is_risk else "Monitor"),
            unsafe_allow_html=True,
        )

    if pred == 1:
        st.error("This result suggests possible chronic kidney disease. Please consult a nephrologist for further evaluation.")
    else:
        st.success("This result indicates no CKD signal based on the entered values. Maintain healthy habits and routine health checkups.")

    st.subheader("Input Summary")
    summary = df.T.rename(columns={0: "Value"})
    st.dataframe(summary, use_container_width=True)

st.caption("Educational project only. Not a medical diagnosis.")