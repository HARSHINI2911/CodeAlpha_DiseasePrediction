
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Multi-Disease Risk Checker", page_icon="🩺")
st.title("🩺 Multi-Disease Risk Checker")
st.caption("Predicts risk using machine learning. For learning purposes only, not medical advice.")

bundle = joblib.load("disease_models.joblib")
disease = st.selectbox("Choose a disease", list(bundle.keys()))
info = bundle[disease]

st.subheader("Enter patient values")
values = []
cols = st.columns(2)
for i, f in enumerate(info["features"]):
    with cols[i % 2]:
        v = st.number_input(f, min_value=float(info["min"][i]),
                            max_value=float(info["max"][i]),
                            value=float(info["mean"][i]))
        values.append(v)

if st.button("Check risk"):
    X_in = pd.DataFrame([values], columns=info["features"])
    proba = info["model"].predict_proba(X_in)[0]
    classes = list(info["model"].classes_)
    risk = proba[classes.index(info["risk_class"])] * 100
    st.metric("Risk probability", f"{risk:.1f}%")
    st.progress(int(risk))
    if risk >= 50:
        st.error("High risk. Please consult a doctor.")
    else:
        st.success("Low risk.")
