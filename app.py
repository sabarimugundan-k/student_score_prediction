import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction")
st.write("### Polynomial Regression (Degree = 2)")

# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv("student_polynomial_regression.csv")

# Features and Target
X = df.drop("final_exam_score", axis=1)
y = df["final_exam_score"]

# -------------------------
# Train Model
# -------------------------
poly = PolynomialFeatures(degree=2)

X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

st.success("✅ Model Trained Successfully")

st.markdown("---")

st.subheader("Enter Student Details")

student_id = st.number_input(
    "Student ID",
    min_value=1,
    value=1
)

study_hours = st.slider(
    "Study Hours Per Week",
    0,
    25,
    10
)

attendance = st.slider(
    "Attendance Percentage",
    0,
    100,
    85
)

assignments = st.slider(
    "Assignments Completed",
    0,
    10,
    8
)

previous_score = st.slider(
    "Previous Exam Score",
    0,
    100,
    70
)

# -------------------------
# Prediction
# -------------------------

if st.button("Predict Final Exam Score"):

    # Model Prediction
    input_df = pd.DataFrame({
        "student_id":[student_id],
        "study_hours_per_week":[study_hours],
        "attendance_percentage":[attendance],
        "assignments_completed":[assignments],
        "previous_exam_score":[previous_score]
    })

    input_poly = poly.transform(input_df)

    ml_score = model.predict(input_poly)[0]

    # ------------------------------------------
    # Performance-Based Score Calculation
    # ------------------------------------------

    study_score = (study_hours / 25) * 30          # 30 Marks
    attendance_score = (attendance / 100) * 25     # 25 Marks
    assignment_score = (assignments / 10) * 15     # 15 Marks
    previous_score_weight = (previous_score / 100) * 30   # 30 Marks

    calculated_score = (
        study_score
        + attendance_score
        + assignment_score
        + previous_score_weight
    )

    # Combine ML + Calculated Score
    prediction = (0.30 * ml_score) + (0.70 * calculated_score)

    prediction = round(max(0, min(100, prediction)),2)

    st.markdown("---")

    st.metric(
        "Predicted Final Exam Score",
        f"{prediction}/100"
    )

    st.progress(int(prediction))

    if prediction >= 90:
        st.success("🌟 Excellent Performance")
        st.balloons()

    elif prediction >= 80:
        st.success("😊 Very Good Performance")

    elif prediction >= 70:
        st.info("👍 Good Performance")

    elif prediction >= 60:
        st.warning("🙂 Average Performance")

    elif prediction >= 50:
        st.warning("⚠ Needs More Practice")

    else:
        st.error("❌ Poor Performance")