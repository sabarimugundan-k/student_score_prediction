import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction System")
st.write("Polynomial Regression Based Student Score Prediction")

st.divider()

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("student_polynomial_regression.csv")

X = df.drop(columns=["student_id", "final_exam_score"])
y = df["final_exam_score"]

# ---------------------------------------------------
# Polynomial Regression Model
# ---------------------------------------------------

poly = PolynomialFeatures(degree=2)

X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

# ---------------------------------------------------
# Inputs
# ---------------------------------------------------

st.subheader("Enter Student Details")

study_hours = st.slider(
    "Study Hours Per Week",
    0,
    20,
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
    75
)

st.divider()

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------

if st.button("Predict Student Performance"):

    # ----------------------------
    # ML Prediction
    # ----------------------------

    input_df = pd.DataFrame({

        "study_hours_per_week":[study_hours],
        "attendance_percentage":[attendance],
        "assignments_completed":[assignments],
        "previous_exam_score":[previous_score]

    })

    input_poly = poly.transform(input_df)

    ml_prediction = model.predict(input_poly)[0]

    # -------------------------------------------------
    # Performance Based Score Calculation
    # -------------------------------------------------

    study_marks = (study_hours/20)*30

    attendance_marks = (attendance/100)*25

    assignment_marks = (assignments/10)*20

    previous_marks = (previous_score/100)*25

    calculated_score = (

        study_marks +
        attendance_marks +
        assignment_marks +
        previous_marks

    )

    # -------------------------------------------------
    # Combine ML + Performance Score
    # -------------------------------------------------

    final_score = (

        (0.30 * ml_prediction) +
        (0.70 * calculated_score)

    )

    final_score = max(0,min(100,final_score))

    final_score = round(final_score,2)

    # -------------------------------------------------
    # Output
    # -------------------------------------------------

    st.success(f"### 📘 Predicted Final Score : {final_score}/100")

    st.progress(int(final_score))

    # -------------------------------------------------
    # Grade
    # -------------------------------------------------

    if final_score>=90:

        grade="A+"
        performance="🌟 Outstanding"

    elif final_score>=80:

        grade="A"
        performance="😊 Excellent"

    elif final_score>=70:

        grade="B+"
        performance="👍 Very Good"

    elif final_score>=60:

        grade="B"
        performance="🙂 Good"

    elif final_score>=50:

        grade="C"
        performance="⚠ Average"

    else:

        grade="F"
        performance="❌ Needs Improvement"

    st.info(f"### Grade : {grade}")

    st.success(performance)

    # -------------------------------------------------
    # Suggestions
    # -------------------------------------------------

    st.subheader("📚 Suggestions")

    if study_hours<10:

        st.write("✔ Increase study hours to at least 12-15 hours/week.")

    if attendance<85:

        st.write("✔ Improve attendance above 90%.")

    if assignments<8:

        st.write("✔ Complete all assignments.")

    if previous_score<70:

        st.write("✔ Revise previous topics before exams.")

    if final_score>=90:

        st.write("🏆 Keep up the excellent work!")

# ---------------------------------------------------
# Dataset
# ---------------------------------------------------

st.divider()

if st.checkbox("Show Dataset"):

    st.dataframe(df)

if st.checkbox("Dataset Statistics"):

    st.write(df.describe())