"""Streamlit front end for the Smart Crop Recommendation System.
Run after crop_experiment.py:  streamlit run crop_app.py
Expects results/crop_pipeline.joblib and results/feature_ranges.json.
"""
import json
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Smart Crop Recommendation", layout="centered")

@st.cache_resource
def load():
    bundle = joblib.load("results/crop_pipeline.joblib")
    ranges = json.load(open("results/feature_ranges.json"))
    return bundle, ranges

bundle, ranges = load()
LABELS = {"N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)", "temperature": "Temperature",
          "humidity": "Humidity (%)", "ph": "Soil pH", "rainfall": "Rainfall"}
HARD = {"humidity": (0.0, 100.0), "ph": (0.0, 14.0)}

st.title("Smart Crop Recommendation System")
st.write("Enter the seven soil and environmental values to receive a crop suggestion.")
values, errors = {}, []
for f in bundle["features"]:
    lo, hi = ranges[f]
    text = st.text_input(f"{LABELS[f]}  (dataset range {lo:g} to {hi:g})", key=f)
    if text.strip() == "":
        values[f] = None
        continue
    try:
        v = float(text)
    except ValueError:
        errors.append(f"{LABELS[f]} must be a number."); values[f] = None; continue
    low, high = HARD.get(f, (lo, hi))
    if not (low <= v <= high):
        errors.append(f"{LABELS[f]} must be between {low:g} and {high:g}.")
    values[f] = v

if st.button("Recommend crop"):
    if any(v is None for v in values.values()) and not errors:
        errors.append("Please fill in all seven fields.")
    if errors:
        for e in errors: st.error(e)
    else:
        x = np.array([[values[f] for f in bundle["features"]]])
        crop = bundle["pipeline"].predict(x)[0]
        st.success(f"Suggested crop: {bundle['classes'][int(crop)]}")
        st.caption("This is a decision-support suggestion based on one public dataset. It is not a guarantee, "
                   "and it should be weighed against local agronomic advice.")
