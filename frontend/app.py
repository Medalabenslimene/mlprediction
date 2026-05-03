"""Streamlit frontend for the student churn predictor.

Collects the 16 features the model expects, sends them to the FastAPI
/predict endpoint, and displays the result.
"""

import os
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

NUMERIC_FIELDS = [
    ("tenure_months", "Tenure (months)", 0.0, 1000.0, 12.0),
    ("login_freq_monthly", "Logins per month", 0.0, 60.0, 15.0),
    ("quiz_avg_score", "Quiz average score", 0.0, 100.0, 60.0),
    ("course_progress_pct", "Course progress (%)", 0.0, 100.0, 50.0),
    ("streak_days", "Current streak (days)", 0.0, 365.0, 5.0),
    ("xp_points", "XP points", 0.0, 100000.0, 500.0),
    ("avg_session_duration_min", "Avg session duration (min)", 0.0, 600.0, 25.0),
    ("days_since_last_login", "Days since last login", 0.0, 2000.0, 30.0),
    ("courses_enrolled", "Courses enrolled", 0.0, 100.0, 3.0),
    ("courses_completed", "Courses completed", 0.0, 100.0, 1.0),
    ("forum_posts", "Forum posts", 0.0, 1000.0, 2.0),
    ("monthly_charge", "Monthly charge", 0.0, 1000.0, 20.0),
    ("notifications_unread", "Unread notifications", 0.0, 1000.0, 5.0),
    ("support_tickets", "Support tickets", 0.0, 100.0, 1.0),
]

CATEGORICAL_FIELDS = [
    ("subscription_plan", "Subscription plan"),
    ("student_level", "Student level"),
]


@st.cache_data(ttl=600)
def fetch_schema():
    r = requests.get(f"{API_URL}/schema", timeout=15)
    r.raise_for_status()
    return r.json()


def call_predict(features: dict):
    r = requests.post(
        f"{API_URL}/predict",
        json={"features": features},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


st.set_page_config(page_title="Student Churn Predictor", layout="centered")
st.title("Student Churn Predictor")
st.caption("Fill in the student's profile and engagement metrics, then click Predict.")

with st.sidebar:
    st.subheader("Connection")
    st.write(f"API: `{API_URL}`")
    if st.button("Refresh schema cache"):
        fetch_schema.clear()
        st.rerun()

try:
    schema = fetch_schema()
except Exception as e:
    st.error(f"Cannot reach API at {API_URL}. Set the API_URL env var. Error: {e}")
    st.stop()

choices = schema["categorical_choices"]

with st.form("predict_form"):
    st.subheader("Profile")
    cols = st.columns(2)
    inputs: dict = {}
    for i, (key, label) in enumerate(CATEGORICAL_FIELDS):
        options = choices.get(key, ["UNKNOWN"])
        inputs[key] = cols[i % 2].selectbox(label, options)

    st.subheader("Engagement metrics")
    cols = st.columns(2)
    for i, (key, label, lo, hi, default) in enumerate(NUMERIC_FIELDS):
        inputs[key] = cols[i % 2].number_input(
            label, min_value=lo, max_value=hi, value=default
        )

    submitted = st.form_submit_button("Predict churn", type="primary")

if submitted:
    with st.spinner("Scoring..."):
        try:
            result = call_predict(inputs)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

    prob = result["probability"]
    label = result["label"]

    st.subheader("Result")
    if result["prediction"] == 1:
        st.error(f"Predicted: **{label}** — churn probability {prob:.1%}")
    else:
        st.success(f"Predicted: **{label}** — churn probability {prob:.1%}")

    st.progress(min(max(prob, 0.0), 1.0))
    with st.expander("Inputs sent to API"):
        st.json(inputs)
