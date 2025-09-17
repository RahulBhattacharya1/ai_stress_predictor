import os
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# -------------------------
# Basic page config
# -------------------------
st.set_page_config(page_title="AI Stress Prediction Dashboard", layout="wide")
st.title("AI Stress Prediction Dashboard")
st.caption("Predict stress level from tech usage, sleep, and lifestyle patterns")

# -------------------------
# Load model (cached)
# -------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    model_fp = os.path.join("models", "model_stress_rf.joblib")
    if not os.path.exists(model_fp):
        st.error("Model file not found at models/model_stress_rf.joblib")
        st.stop()
    return joblib.load(model_fp)

pipe = load_model()

# -------------------------
# Define feature schema
# -------------------------
NUM_FEATS = [
    "daily_screen_time_hours","phone_usage_hours","laptop_usage_hours","tablet_usage_hours","tv_usage_hours",
    "social_media_hours","work_related_hours","entertainment_hours","gaming_hours",
    "sleep_duration_hours","sleep_quality","mood_rating",
    "physical_activity_hours_per_week","mental_health_score","caffeine_intake_mg_per_day",
    "weekly_anxiety_score","weekly_depression_score","mindfulness_minutes_per_day","age"
]

CAT_FEATS = []
# These may or may not exist in uploaded file; we support them if present in the trained pipeline
POSSIBLE_CATS = ["gender","location_type","uses_wellness_apps","eats_healthy"]
for c in POSSIBLE_CATS:
    CAT_FEATS.append(c)

ALL_FEATS = NUM_FEATS + CAT_FEATS

# -------------------------
# Sidebar: prediction mode
# -------------------------
mode = st.sidebar.radio("Mode", ["Single input", "Batch CSV"])

# -------------------------
# Single input UI
# -------------------------
def single_input_form():
    with st.form("single"):
        c1, c2, c3 = st.columns(3)
        with c1:
            daily_screen_time_hours = st.number_input("Daily screen time (hrs)", 0.0, 24.0, 6.0, 0.5)
            phone_usage_hours = st.number_input("Phone usage (hrs)", 0.0, 24.0, 3.0, 0.5)
            laptop_usage_hours = st.number_input("Laptop usage (hrs)", 0.0, 24.0, 3.0, 0.5)
            tablet_usage_hours = st.number_input("Tablet usage (hrs)", 0.0, 24.0, 0.5, 0.5)
            tv_usage_hours = st.number_input("TV usage (hrs)", 0.0, 24.0, 1.0, 0.5)
            age = st.number_input("Age", 10, 100, 30, 1)

        with c2:
            social_media_hours = st.number_input("Social media (hrs)", 0.0, 24.0, 2.0, 0.5)
            work_related_hours = st.number_input("Work-related (hrs)", 0.0, 24.0, 4.0, 0.5)
            entertainment_hours = st.number_input("Entertainment (hrs)", 0.0, 24.0, 1.0, 0.5)
            gaming_hours = st.number_input("Gaming (hrs)", 0.0, 24.0, 0.5, 0.5)
            sleep_duration_hours = st.number_input("Sleep duration (hrs)", 0.0, 24.0, 7.0, 0.5)
            sleep_quality = st.number_input("Sleep quality (1–10)", 1.0, 10.0, 7.0, 1.0)

        with c3:
            mood_rating = st.number_input("Mood rating (1–10)", 1.0, 10.0, 6.0, 1.0)
            physical_activity_hours_per_week = st.number_input("Physical activity (hrs/week)", 0.0, 50.0, 3.0, 0.5)
            mental_health_score = st.number_input("Mental health score (0–100)", 0.0, 100.0, 60.0, 1.0)
            caffeine_intake_mg_per_day = st.number_input("Caffeine (mg/day)", 0.0, 1000.0, 150.0, 10.0)
            weekly_anxiety_score = st.number_input("Weekly anxiety score (0–21)", 0.0, 21.0, 6.0, 1.0)
            weekly_depression_score = st.number_input("Weekly depression score (0–27)", 0.0, 27.0, 5.0, 1.0)
            mindfulness_minutes_per_day = st.number_input("Mindfulness (min/day)", 0.0, 180.0, 10.0, 5.0)

        st.markdown("Optional categoricals (leave blank if unknown):")
        c4, c5, c6, c7 = st.columns(4)
        with c4:
            gender = st.selectbox("Gender", ["", "Male", "Female", "Other"])
        with c5:
            location_type = st.selectbox("Location type", ["", "Urban", "Suburban", "Rural"])
        with c6:
            uses_wellness_apps = st.selectbox("Uses wellness apps", ["", "Yes", "No"])
        with c7:
            eats_healthy = st.selectbox("Eats healthy", ["", "Yes", "No"])

        submitted = st.form_submit_button("Predict stress")
        if submitted:
            row = {
                "daily_screen_time_hours": daily_screen_time_hours,
                "phone_usage_hours": phone_usage_hours,
                "laptop_usage_hours": laptop_usage_hours,
                "tablet_usage_hours": tablet_usage_hours,
                "tv_usage_hours": tv_usage_hours,
                "social_media_hours": social_media_hours,
                "work_related_hours": work_related_hours,
                "entertainment_hours": entertainment_hours,
                "gaming_hours": gaming_hours,
                "sleep_duration_hours": sleep_duration_hours,
                "sleep_quality": sleep_quality,
                "mood_rating": mood_rating,
                "physical_activity_hours_per_week": physical_activity_hours_per_week,
                "mental_health_score": mental_health_score,
                "caffeine_intake_mg_per_day": caffeine_intake_mg_per_day,
                "weekly_anxiety_score": weekly_anxiety_score,
                "weekly_depression_score": weekly_depression_score,
                "mindfulness_minutes_per_day": mindfulness_minutes_per_day,
                "age": age,
                "gender": gender if gender else np.nan,
                "location_type": location_type if location_type else np.nan,
                "uses_wellness_apps": uses_wellness_apps if uses_wellness_apps else np.nan,
                "eats_healthy": eats_healthy if eats_healthy else np.nan
            }
            X = pd.DataFrame([row])
            yhat = float(pipe.predict(X)[0])
            st.subheader(f"Predicted stress level: {yhat:.2f}")

            # Simple banding for readability
            if yhat < 3:
                band = "Low"
            elif yhat < 6:
                band = "Medium"
            else:
                band = "High"
            st.metric("Risk band", band)

single_input = (mode == "Single input")
if single_input:
    single_input_form()

# -------------------------
# Batch prediction UI
# -------------------------
if not single_input:
    st.write("Upload a CSV containing feature columns. The model will ignore extra columns and use what it knows.")
    sample_cols = pd.DataFrame({"required_numeric_features": NUM_FEATS})
    st.dataframe(sample_cols, use_container_width=True)

    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        try:
            df_in = pd.read_csv(up)
        except Exception:
            up.seek(0)
            s = up.read().decode("utf-8")
            df_in = pd.read_csv(io.StringIO(s))

        # Keep known columns; fill missing expected columns with NaN
        for c in NUM_FEATS:
            if c not in df_in.columns:
                df_in[c] = np.nan
        for c in POSSIBLE_CATS:
            if c not in df_in.columns:
                df_in[c] = np.nan

        X = df_in[NUM_FEATS + POSSIBLE_CATS]
        preds = pipe.predict(X)
        out = df_in.copy()
        out["predicted_stress_level"] = preds

        st.success(f"Predicted {len(out)} rows.")
        st.dataframe(out.head(20), use_container_width=True)

        # Basic distribution chart
        fig = px.histogram(out, x="predicted_stress_level", nbins=30, title="Predicted Stress Distribution")
        st.plotly_chart(fig, use_container_width=True)

        # Download
        csv = out.to_csv(index=False)
        st.download_button("Download predictions CSV", data=csv, file_name="stress_predictions.csv", mime="text/csv")
