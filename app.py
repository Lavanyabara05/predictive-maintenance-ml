from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "failure_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def add_features(d):
    # Must match add_features in the notebook
    d = d.copy()
    d["Temp difference"] = d["Process temperature"] - d["Air temperature"]
    d["Power"] = d["Torque"] * d["Rotational speed"] * 2 * np.pi / 60
    d["Strain"] = d["Torque"] * d["Tool wear"]
    return d


st.set_page_config(page_title="Machine Failure Predictor")
saved = load_model()

st.title("Machine Failure Predictor")
st.write("Set the sensor readings to estimate the risk of machine failure.")

left, right = st.columns(2)
with left:
    quality = st.selectbox("Product quality", ["Low", "Medium", "High"])
    air = st.slider("Air temperature (K)", 295.0, 305.0, 300.0, 0.1)
    process = st.slider("Process temperature (K)", 305.0, 314.0, 310.0, 0.1)
with right:
    speed = st.slider("Rotational speed (rpm)", 1150, 2900, 1500, 10)
    torque = st.slider("Torque (Nm)", 3.0, 77.0, 40.0, 0.5)
    wear = st.slider("Tool wear (minutes)", 0, 255, 100, 1)

row = pd.DataFrame([{
    "Air temperature": air,
    "Process temperature": process,
    "Rotational speed": speed,
    "Torque": torque,
    "Tool wear": wear,
    "Type_L": int(quality == "Low"),
    "Type_M": int(quality == "Medium"),
}])
row = add_features(row)[saved["features"]]

risk = float(saved["model"].predict_proba(row)[0, 1])

st.metric("Failure risk score", f"{risk:.2f}")
if risk >= saved["threshold"]:
    st.error("Alarm: inspect this machine.")
else:
    st.success("No alarm: this looks like normal operation.")

st.caption(
    f"The alarm goes off at a score of {saved['threshold']:.2f} or higher. "
    "Demo trained on the synthetic AI4I 2020 dataset, not for real equipment."
)
