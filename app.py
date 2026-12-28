import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="EV Efficiency", page_icon="⚡", layout="wide")

# ---- Styling ----
st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0f2027, #203a43, #2c5364); }
h1, h2, h3, p, label, .stMarkdown { color: #ffffff !important; }
.result {
    background: rgba(255,255,255,0.12);
    border-radius: 20px;
    padding: 40px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.25);
}
.result h1 { font-size: 64px; margin: 0; color: #00e5a0 !important; }
.result p { font-size: 18px; margin: 0; }
</style>
""", unsafe_allow_html=True)

# The file holds both the model and the column names it was trained on
model, cols = joblib.load("EV_Model.pkl")
makes = [c.replace("Make_", "") for c in cols if c.startswith("Make_")]
classes = [c.replace("Vehicle class_", "") for c in cols if c.startswith("Vehicle class_")]

st.title("⚡ EV Efficiency Predictor")


# ---- Sidebar inputs ----
with st.sidebar:
    st.header("🚗 Vehicle details")
    make = st.selectbox("Make", makes)
    vclass = st.selectbox("Vehicle class", classes)
    year = st.slider("Model year", 2012, 2026, 2024)
    motor = st.slider(
        "Motor power (kW)", 35, 930, 150,
        help="Power of the electric motor. Higher means faster acceleration.",
    )
    recharge = st.slider("Recharge time (h)", 0.5, 30.0, 8.0, step=0.5)
    go = st.button("Predict", type="primary", use_container_width=True)

# ---- Result ----
if go:
    row = dict.fromkeys(cols, 0)
    row.update({
        "Model year": year, "Motor (kW)": motor,
        "Recharge time (h)": recharge,
        f"Make_{make}": 1, f"Vehicle class_{vclass}": 1,
    })
    UNIT = "km/kWh"
    pred = float(model.predict(pd.DataFrame([row], columns=cols))[0])
    cars = pd.read_csv("EV_data.csv")
    all_eff = 100 / cars["Combined (kWh/100 km)"]
    score = (all_eff < pred).mean() * 100
    units = 100 / pred

    st.markdown(
        f'<div class="result"><p>PREDICTED EFFICIENCY PERCENTAGE</p>'
        f'<h1>{score:.0f}%</h1>'
        f'<p>100 km uses about {units:.0f} units ({pred:.2f} km/kWh)</p>'
        f'<p>{make} · {vclass}</p></div>',
        unsafe_allow_html=True,
    )
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Model year", year)
    c2.metric("Motor", f"{motor} kW")
    c3.metric("Charge time", f"{recharge} h")
else:
    st.info("👈 Choose the details and click Predict.")