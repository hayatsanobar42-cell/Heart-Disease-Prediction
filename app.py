import streamlit as st
import pandas as pd
import joblib
from PIL import Image

# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# Load CSS
# -------------------------------

def load_css():
    with open("style.css") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css()

# -------------------------------
# Load Model
# -------------------------------

model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")

# -------------------------------
# Load Dataset
# -------------------------------

df = pd.read_csv("data.csv")

# -------------------------------
# Sidebar
# -------------------------------

st.sidebar.image(
    "https://cdn-icons-png.flaticon.com/512/2966/2966483.png",
    width=120
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "",
    [
        "🏠 Home",
        "🩺 Prediction",
        "📊 Analytics",
        "📈 Model Performance",
        "ℹ About"
    ]
)

# -------------------------------
# HOME PAGE
# -------------------------------

if page=="🏠 Home":

    st.markdown(
    """
    <div class='title'>
    ❤️ Heart Disease Prediction
    </div>
    """,
    unsafe_allow_html=True
    )

    st.write("")

    st.markdown(
    """
    ### 📌 Project Overview

    This Machine Learning application predicts the
    possibility of heart disease using patient
    health information.

    Developed using:

    ✔ Python

    ✔ Scikit-Learn

    ✔ Streamlit

    ✔ Machine Learning

    ✔ Data Visualization

    """
    )

    st.write("---")

    col1,col2,col3,col4 = st.columns(4)

    with col1:

        st.metric(
            "Dataset",
            f"{df.shape[0]} Rows"
        )

    with col2:

        st.metric(
            "Features",
            df.shape[1]-1
        )

    with col3:

        st.metric(
            "Algorithms",
            "5"
        )

    with col4:

        st.metric(
            "Best Model",
            "Random Forest"
        )

    st.write("---")

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.write("---")

    st.subheader("Technology Stack")

    c1,c2,c3,c4 = st.columns(4)

    c1.success("Python")

    c2.success("Pandas")

    c3.success("Scikit-Learn")

    c4.success("Streamlit")
    # -------------------------------
# PREDICTION PAGE
# -------------------------------

elif page == "🩺 Prediction":

    st.title("🩺 Heart Disease Prediction")

    st.write("Enter patient details to predict the risk of heart disease.")

    st.write("---")

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input("Age", 18, 100, 45)

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        cholesterol = st.number_input(
            "Cholesterol",
            100,
            400,
            200
        )

        bp = st.number_input(
            "Blood Pressure",
            80,
            220,
            120
        )

        heart_rate = st.number_input(
            "Heart Rate",
            40,
            200,
            80
        )

        smoking = st.selectbox(
            "Smoking",
            ["No", "Yes"]
        )

        alcohol = st.selectbox(
            "Alcohol Intake",
            ["No", "Yes"]
        )

        exercise = st.slider(
            "Exercise Hours / Week",
            0,
            20,
            3
        )

    with col2:

        family = st.selectbox(
            "Family History",
            ["No", "Yes"]
        )

        diabetes = st.selectbox(
            "Diabetes",
            ["No", "Yes"]
        )

        obesity = st.selectbox(
            "Obesity",
            ["No", "Yes"]
        )

        stress = st.slider(
            "Stress Level",
            1,
            10,
            5
        )

        sugar = st.number_input(
            "Blood Sugar",
            70,
            300,
            120
        )

        angina = st.selectbox(
            "Exercise Induced Angina",
            ["No", "Yes"]
        )

        chest = st.selectbox(
            "Chest Pain Type",
            [
                "Typical",
                "Atypical",
                "Non-anginal",
                "Asymptomatic"
            ]
        )

    # --------------------------
    # Encoding
    # --------------------------

    gender = 1 if gender=="Male" else 0

    smoking = 1 if smoking=="Yes" else 0

    alcohol = 1 if alcohol=="Yes" else 0

    family = 1 if family=="Yes" else 0

    diabetes = 1 if diabetes=="Yes" else 0

    obesity = 1 if obesity=="Yes" else 0

    angina = 1 if angina=="Yes" else 0

    chest_dict = {
        "Typical":0,
        "Atypical":1,
        "Non-anginal":2,
        "Asymptomatic":3
    }

    chest = chest_dict[chest]

    # --------------------------
    # Prediction
    # --------------------------

    if st.button("❤️ Predict"):

        sample = [[

            age,

            gender,

            cholesterol,

            bp,

            heart_rate,

            smoking,

            alcohol,

            exercise,

            family,

            diabetes,

            obesity,

            stress,

            sugar,

            angina,

            chest

        ]]

        sample = scaler.transform(sample)

        prediction = model.predict(sample)[0]

        probability = model.predict_proba(sample)

        confidence = round(
            probability.max()*100,
            2
        )

        st.write("---")

        if prediction == 1:

            st.error("⚠️ High Risk of Heart Disease")

        else:

            st.success("💚 Low Risk of Heart Disease")

        st.info(
            f"Confidence Score : {confidence}%"
        )

        st.progress(confidence/100)

        st.write("---")

        st.subheader("Patient Summary")

        result = {

            "Age":age,

            "Gender":"Male" if gender else "Female",

            "Blood Pressure":bp,

            "Cholesterol":cholesterol,

            "Heart Rate":heart_rate,

            "Stress Level":stress,

            "Blood Sugar":sugar

        }

        st.table(pd.DataFrame(
            result.items(),
            columns=["Feature","Value"]
        ))
        # ============================================
# ANALYTICS PAGE
# ============================================

elif page == "📊 Analytics":

    st.title("📊 Analytics Dashboard")

    st.markdown(
        "Explore the visualizations generated during Exploratory Data Analysis (EDA)."
    )

    st.write("---")

    # -------------------------
    # Dataset Statistics
    # -------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    with col3:
        st.metric("Target", "Heart Disease")

    st.write("---")

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.write("---")

    # -------------------------
    # Graphs
    # -------------------------

    st.subheader("Target Distribution")

    st.image(
        "images/target_distribution.png",
        use_container_width=True
    )

    st.write("---")

    st.subheader("Age Distribution")

    st.image(
        "images/age_distribution.png",
        use_container_width=True
    )

    st.write("---")

    st.subheader("Gender Distribution")

    st.image(
        "images/gender_distribution.png",
        use_container_width=True
    )

    st.write("---")

    st.subheader("Cholesterol Distribution")

    st.image(
        "images/cholesterol_distribution.png",
        use_container_width=True
    )

    st.write("---")

    st.subheader("Blood Pressure Distribution")

    st.image(
        "images/blood_pressure_distribution.png",
        use_container_width=True
    )

    st.write("---")

    st.subheader("Correlation Heatmap")

    st.image(
        "images/correlation_heatmap.png",
        use_container_width=True
    )

    st.write("---")

    st.subheader("Feature Importance")

    st.image(
        "images/feature_importance.png",
        use_container_width=True
    )

    st.write("---")

    st.subheader("Accuracy Comparison")

    st.image(
        "images/accuracy_comparison.png",
        use_container_width=True
    )

    st.write("---")

    st.subheader("Confusion Matrix")

    st.image(
        "images/confusion_matrix.png",
        use_container_width=True
    )

    st.write("---")

    st.subheader("ROC Curve")

    st.image(
        "images/roc_curve.png",
        use_container_width=True
    )

    st.success("✅ All notebook graphs are successfully integrated into the dashboard.")
    # =====================================
# MODEL PERFORMANCE
# =====================================

elif page == "📈 Model Performance":

    st.title("📈 Model Performance")

    st.markdown(
        "Performance comparison of Machine Learning models."
    )

    st.write("---")

    comparison = pd.DataFrame({

        "Model":[
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "KNN",
            "SVM"
        ],

        "Accuracy":[
            0.84,
            0.86,
            0.92,
            0.88,
            0.90
        ]
    })

    st.dataframe(comparison, use_container_width=True)

    st.write("---")

    st.image(
        "images/accuracy_comparison.png",
        use_container_width=True
    )

    st.write("---")

    st.success(
        """
        🏆 Best Model

        Random Forest

        Accuracy : 92%

        Selected for deployment because it
        achieved the highest prediction performance.
        """
    )

    st.write("---")

    st.subheader("Evaluation Metrics")

    c1,c2,c3,c4 = st.columns(4)

    c1.metric("Accuracy","92%")

    c2.metric("Precision","91%")

    c3.metric("Recall","90%")

    c4.metric("F1 Score","90%")
    # =====================================
# ABOUT PAGE
# =====================================

elif page == "ℹ About":

    st.title("ℹ About Project")

    st.write("---")

    st.header("Project Objective")

    st.write("""
This application predicts whether a patient
is at risk of heart disease using Machine Learning.
The objective is to assist healthcare professionals
by providing an early prediction based on
patient health parameters.
""")

    st.write("---")

    st.header("Machine Learning Workflow")

    st.markdown("""
1. Data Collection

2. Data Cleaning

3. Exploratory Data Analysis

4. Feature Engineering

5. Data Preprocessing

6. Model Training

7. Model Evaluation

8. Streamlit Deployment
""")

    st.write("---")

    st.header("Algorithms Used")

    st.markdown("""
- Logistic Regression

- Decision Tree

- Random Forest

- K-Nearest Neighbors

- Support Vector Machine
""")

    st.write("---")

    st.header("Technology Stack")

    st.markdown("""
✔ Python

✔ Pandas

✔ NumPy

✔ Matplotlib

✔ Seaborn

✔ Scikit-Learn

✔ Streamlit

✔ Joblib
""")

    st.write("---")

    st.header("Future Scope")

    st.markdown("""
• Improve model accuracy using XGBoost

• Add Explainable AI (SHAP)

• Deploy on Streamlit Cloud

• Connect with Hospital Database

• Real-Time Patient Monitoring
""")

    st.write("---")

    st.info("👩‍💻 Developed by Sanobar Hayat")
    