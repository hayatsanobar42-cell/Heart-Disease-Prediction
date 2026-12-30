import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

import plotly.express as px

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc
)

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(

    page_title="Heart Disease Prediction",

    page_icon="❤️",

    layout="wide",

    initial_sidebar_state="expanded"

)

# -------------------------------------------------
# LOAD CSS
# -------------------------------------------------

def local_css(file_name):

    with open(file_name) as f:

        st.markdown(

            f"<style>{f.read()}</style>",

            unsafe_allow_html=True

        )

local_css("style.css")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

df = pd.read_csv("data.csv")

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------

model = joblib.load("heart_model.pkl")

scaler = joblib.load("scaler.pkl")

# -------------------------------------------------
# LOAD ARTIFACTS
# -------------------------------------------------

with open("model_artifacts.pkl","rb") as file:

    artifacts = pickle.load(file)

rf = artifacts["model"]

X_test = artifacts["X_test"]

y_test = artifacts["y_test"]

feature_names = artifacts["feature_names"]

feature_importance = artifacts["feature_importance"]

accuracy = artifacts["accuracy"]

precision = artifacts["precision"]

recall = artifacts["recall"]

f1 = artifacts["f1"]

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.image(

"https://cdn-icons-png.flaticon.com/512/2966/2966483.png",

width=120

)

st.sidebar.title("Navigation")

page = st.sidebar.radio(

"",

[

"🏠 Home",

"❤️ Prediction",

"📊 Analytics",

"📈 Model Performance",

"ℹ About"

]

)

st.sidebar.write("---")

st.sidebar.success(

"Heart Disease Prediction"

)

st.sidebar.info(

"""

Developer

Sanobar Hayat

B.Tech CSE

Integral University

"""

)
# ==========================================
# HOME PAGE
# ==========================================

if page=="🏠 Home":

    st.markdown("<h1 style='text-align:center;'>❤️ Heart Disease Prediction using Machine Learning</h1>",unsafe_allow_html=True)

    st.write("")

    st.markdown("""

This application predicts whether a patient is at risk of heart disease using Machine Learning.

The project includes:

- Data Cleaning

- Exploratory Data Analysis

- Machine Learning

- Model Evaluation

- Streamlit Deployment

""")

    st.write("---")

    c1,c2,c3,c4=st.columns(4)

    c1.metric("Dataset",df.shape[0])

    c2.metric("Features",df.shape[1]-1)

    c3.metric("Algorithms",5)

    c4.metric("Best Model","Random Forest")

    st.write("---")

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.write("---")

    csv=df.to_csv(index=False).encode()

    st.download_button(

        "📥 Download Dataset",

        csv,

        "heart_dataset.csv",

        "text/csv"

    )

    st.write("---")

    with st.expander("Dataset Information"):

        st.write(df.describe())

        st.write(df.dtypes)

    st.write("---")

    st.subheader("Technology Stack")

    a,b,c,d,e=st.columns(5)

    a.success("Python")

    b.success("Pandas")

    c.success("Scikit-Learn")

    d.success("Streamlit")

    e.success("Plotly")
    ==========================================
# PREDICTION PAGE
# ==========================================

elif page == "❤️ Prediction":

    st.title("🩺 Heart Disease Prediction")

    st.markdown(
        "Fill in the patient's health details and click **Predict**."
    )

    st.write("---")

    col1, col2 = st.columns(2)

    # -------------------------
    # LEFT SIDE
    # -------------------------

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=45
        )

        gender = st.selectbox(
            "Gender",
            ["Male","Female"]
        )

        cholesterol = st.number_input(
            "Cholesterol",
            min_value=100,
            max_value=500,
            value=200
        )

        bp = st.number_input(
            "Blood Pressure",
            min_value=80,
            max_value=250,
            value=120
        )

        heart_rate = st.number_input(
            "Heart Rate",
            min_value=40,
            max_value=200,
            value=80
        )

        smoking = st.selectbox(
            "Smoking",
            ["No","Yes"]
        )

        alcohol = st.selectbox(
            "Alcohol Intake",
            ["No","Yes"]
        )

    # -------------------------
    # RIGHT SIDE
    # -------------------------

    with col2:

        exercise = st.slider(
            "Exercise Hours",
            0,
            20,
            3
        )

        family = st.selectbox(
            "Family History",
            ["No","Yes"]
        )

        diabetes = st.selectbox(
            "Diabetes",
            ["No","Yes"]
        )

        obesity = st.selectbox(
            "Obesity",
            ["No","Yes"]
        )

        stress = st.slider(
            "Stress Level",
            1,
            10,
            5
        )

        sugar = st.number_input(
            "Blood Sugar",
            50,
            300,
            120
        )

        angina = st.selectbox(
            "Exercise Induced Angina",
            ["No","Yes"]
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

    st.write("---")

    # ==========================
    # Prediction Button
    # ==========================

    if st.button("❤️ Predict Heart Disease"):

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

        sample = pd.DataFrame({

            "Age":[age],

            "Gender":[gender],

            "Cholesterol":[cholesterol],

            "Blood Pressure":[bp],

            "Heart Rate":[heart_rate],

            "Smoking":[smoking],

            "Alcohol Intake":[alcohol],

            "Exercise Hours":[exercise],

            "Family History":[family],

            "Diabetes":[diabetes],

            "Obesity":[obesity],

            "Stress Level":[stress],

            "Blood Sugar":[sugar],

            "Exercise Induced Angina":[angina],

            "Chest Pain Type":[chest]

        })

        sample = scaler.transform(sample)

        prediction = model.predict(sample)[0]

        probability = model.predict_proba(sample)[0]

        confidence = round(max(probability)*100,2)

        st.write("---")

        st.subheader("Prediction Result")

        if prediction == 1:

            st.error("⚠ High Risk of Heart Disease")

            st.progress(confidence/100)

            st.metric(
                "Confidence Score",
                f"{confidence}%"
            )

            st.warning("""
### Recommendation

✔ Consult a Cardiologist

✔ Reduce Cholesterol

✔ Exercise Regularly

✔ Reduce Stress

✔ Avoid Smoking

✔ Maintain Healthy Diet
""")

        else:

            st.success("💚 Low Risk of Heart Disease")

            st.progress(confidence/100)

            st.metric(
                "Confidence Score",
                f"{confidence}%"
            )

            st.success("""
### Recommendation

✔ Continue Healthy Lifestyle

✔ Daily Exercise

✔ Healthy Diet

✔ Regular Health Checkup

✔ Stay Hydrated
""")

        st.write("---")

        st.subheader("Patient Summary")

        summary = pd.DataFrame({

            "Feature":[

                "Age",

                "Gender",

                "Cholesterol",

                "Blood Pressure",

                "Heart Rate",

                "Stress Level"

            ],

            "Value":[

                age,

                "Male" if gender else "Female",

                cholesterol,

                bp,

                heart_rate,

                stress

            ]

        })

        st.table(summary)
        # ======================================================
# 📊 ANALYTICS PAGE
# ======================================================

elif page == "📊 Analytics":

    st.title("📊 Analytics Dashboard")

    st.markdown("### Explore the Heart Disease Dataset")

    st.write("---")

    # ==========================
    # Dataset Statistics
    # ==========================

    c1,c2,c3,c4=st.columns(4)

    c1.metric("Rows",df.shape[0])

    c2.metric("Columns",df.shape[1])

    c3.metric("Missing Values",df.isnull().sum().sum())

    c4.metric("Duplicates",df.duplicated().sum())

    st.write("---")

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.write("---")

    # ==========================
    # Target Distribution
    # ==========================

    st.subheader("Target Distribution")

    fig,ax=plt.subplots(figsize=(6,4))

    sns.countplot(
        data=df,
        x="Heart Disease",
        palette="Set2",
        ax=ax
    )

    st.pyplot(fig)

    # ==========================

    st.subheader("Gender Distribution")

    fig,ax=plt.subplots(figsize=(6,4))

    sns.countplot(
        data=df,
        x="Gender",
        palette="viridis",
        ax=ax
    )

    st.pyplot(fig)

    # ==========================

    st.subheader("Age Distribution")

    fig,ax=plt.subplots(figsize=(7,4))

    sns.histplot(
        df["Age"],
        kde=True,
        color="dodgerblue",
        ax=ax
    )

    st.pyplot(fig)

    # ==========================

    st.subheader("Cholesterol Distribution")

    fig,ax=plt.subplots(figsize=(7,4))

    sns.histplot(
        df["Cholesterol"],
        kde=True,
        color="red",
        ax=ax
    )

    st.pyplot(fig)

    # ==========================

    st.subheader("Blood Pressure Distribution")

    fig,ax=plt.subplots(figsize=(7,4))

    sns.histplot(
        df["Blood Pressure"],
        kde=True,
        color="orange",
        ax=ax
    )

    st.pyplot(fig)

    # ==========================

    st.subheader("Heart Rate Distribution")

    fig,ax=plt.subplots(figsize=(7,4))

    sns.histplot(
        df["Heart Rate"],
        kde=True,
        color="green",
        ax=ax
    )

    st.pyplot(fig)

    # ==========================

    st.subheader("Smoking vs Heart Disease")

    fig,ax=plt.subplots(figsize=(6,4))

    sns.countplot(
        data=df,
        x="Smoking",
        hue="Heart Disease",
        ax=ax
    )

    st.pyplot(fig)

    # ==========================

    st.subheader("Diabetes vs Heart Disease")

    fig,ax=plt.subplots(figsize=(6,4))

    sns.countplot(
        data=df,
        x="Diabetes",
        hue="Heart Disease",
        ax=ax
    )

    st.pyplot(fig)

    # ==========================

    st.subheader("Stress Level")

    fig,ax=plt.subplots(figsize=(7,4))

    sns.boxplot(
        data=df,
        x="Heart Disease",
        y="Stress Level",
        palette="Set3",
        ax=ax
    )

    st.pyplot(fig)

    # ==========================
    # Correlation Heatmap
    # ==========================

    st.subheader("Correlation Heatmap")

    temp=df.copy()

    from sklearn.preprocessing import LabelEncoder

    encoder=LabelEncoder()

    for col in temp.select_dtypes(include="object").columns:

        temp[col]=encoder.fit_transform(temp[col])

    fig,ax=plt.subplots(figsize=(12,8))

    sns.heatmap(
        temp.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

    st.write("---")

    # ==========================
    # Plotly Charts
    # ==========================

    st.subheader("Interactive Age Distribution")

    fig=px.histogram(
        df,
        x="Age",
        color="Heart Disease",
        marginal="box",
        title="Age vs Heart Disease"
    )

    st.plotly_chart(fig,use_container_width=True)

    st.subheader("Interactive Cholesterol Analysis")

    fig=px.box(
        df,
        x="Heart Disease",
        y="Cholesterol",
        color="Heart Disease"
    )

    st.plotly_chart(fig,use_container_width=True)

    st.subheader("Stress Level Analysis")

    fig=px.bar(
        df,
        x="Stress Level",
        color="Heart Disease"
    )

    st.plotly_chart(fig,use_container_width=True)

    st.success("✅ Analytics Dashboard Loaded Successfully")
    # ======================================================
# 📈 MODEL PERFORMANCE
# ======================================================

elif page == "📈 Model Performance":

    st.title("📈 Model Performance Dashboard")

    st.markdown("### Evaluation of Machine Learning Model")

    st.write("---")

    # ===============================
    # Accuracy Cards
    # ===============================

    c1,c2,c3,c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{accuracy*100:.2f}%"
    )

    c2.metric(
        "Precision",
        f"{precision*100:.2f}%"
    )

    c3.metric(
        "Recall",
        f"{recall*100:.2f}%"
    )

    c4.metric(
        "F1 Score",
        f"{f1*100:.2f}%"
    )

    st.write("---")

    # ===============================
    # Accuracy Chart
    # ===============================

    st.subheader("Model Comparison")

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

            accuracy,

            0.88,

            0.90

        ]

    })

    fig = px.bar(

        comparison,

        x="Model",

        y="Accuracy",

        color="Accuracy",

        text="Accuracy",

        title="Model Accuracy Comparison"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.write("---")

    # ===============================
    # Feature Importance
    # ===============================

    st.subheader("Feature Importance")

    importance = pd.DataFrame({

        "Feature":feature_names,

        "Importance":feature_importance

    })

    importance = importance.sort_values(

        by="Importance",

        ascending=False

    )

    fig,ax = plt.subplots(figsize=(8,6))

    sns.barplot(

        data=importance,

        x="Importance",

        y="Feature",

        palette="viridis",

        ax=ax

    )

    st.pyplot(fig)

    st.write("---")

    # ===============================
    # Confusion Matrix
    # ===============================

    st.subheader("Confusion Matrix")

    pred = rf.predict(X_test)

    cm = confusion_matrix(

        y_test,

        pred

    )

    fig,ax = plt.subplots(figsize=(6,5))

    sns.heatmap(

        cm,

        annot=True,

        cmap="Blues",

        fmt="d",

        ax=ax

    )

    ax.set_xlabel("Predicted")

    ax.set_ylabel("Actual")

    st.pyplot(fig)

    st.write("---")

    # ===============================
    # ROC Curve
    # ===============================

    st.subheader("ROC Curve")

    probability = rf.predict_proba(X_test)[:,1]

    fpr,tpr,_ = roc_curve(

        y_test,

        probability

    )

    roc_auc = auc(

        fpr,

        tpr

    )

    fig,ax = plt.subplots(figsize=(6,6))

    ax.plot(

        fpr,

        tpr,

        label=f"AUC = {roc_auc:.2f}",

        linewidth=3

    )

    ax.plot(

        [0,1],

        [0,1],

        '--',

        color="red"

    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title("ROC Curve")

    ax.legend()

    st.pyplot(fig)

    st.write("---")

    # ===============================
    # Feature Importance Table
    # ===============================

    st.subheader("Feature Ranking")

    st.dataframe(

        importance,

        use_container_width=True

    )

    st.write("---")

    # ===============================
    # Final Model Card
    # ===============================

    st.success("""

🏆 Best Performing Model

Random Forest Classifier

✔ Highest Accuracy

✔ Better Generalization

✔ Used for Deployment

""")
    # ============================================================
# ℹ ABOUT PAGE
# ============================================================

elif page == "ℹ About":

    st.title("❤️ About Heart Disease Prediction")

    st.markdown("""
This project predicts whether a patient is at risk of Heart Disease
using Machine Learning algorithms.

It was developed as part of a B.Tech internship project.

The project demonstrates the complete Machine Learning workflow
from data preprocessing to deployment using Streamlit.
""")

    st.write("---")

    st.subheader("🎯 Project Objective")

    st.info("""

✔ Early Prediction

✔ Data Analysis

✔ Machine Learning

✔ Healthcare Decision Support

✔ Interactive Dashboard

""")

    st.write("---")

    st.subheader("⚙ Machine Learning Pipeline")

    st.markdown("""

1️⃣ Data Collection

↓

2️⃣ Data Cleaning

↓

3️⃣ Exploratory Data Analysis

↓

4️⃣ Feature Engineering

↓

5️⃣ Data Preprocessing

↓

6️⃣ Model Training

↓

7️⃣ Model Evaluation

↓

8️⃣ Streamlit Deployment

""")

    st.write("---")

    st.subheader("🛠 Technologies Used")

    tech1,tech2,tech3=st.columns(3)

    tech1.success("Python")

    tech1.success("Pandas")

    tech1.success("NumPy")

    tech2.success("Scikit-Learn")

    tech2.success("Matplotlib")

    tech2.success("Seaborn")

    tech3.success("Plotly")

    tech3.success("Streamlit")

    tech3.success("Joblib")

    st.write("---")

    st.subheader("💡 Future Improvements")

    st.markdown("""

✔ XGBoost

✔ SHAP Explainability

✔ PDF Report

✔ Doctor Recommendation

✔ Cloud Deployment

✔ Real-Time Prediction

✔ User Authentication

""")

    st.write("---")

    st.success("""

👩‍💻 Developer

Sanobar Hayat

B.Tech CSE

Integral University

Machine Learning Internship Project

2026

""")
    st.sidebar.write("---")

st.sidebar.markdown("### 👩‍💻 Developer")

st.sidebar.info("""

Sanobar Hayat

B.Tech CSE

Integral University

Machine Learning

Python

Streamlit

""")
st.write("---")

st.markdown("""

<center>

Made with ❤️ using

Python • Streamlit • Scikit-Learn

© 2026 Sanobar Hayat

</center>

""",unsafe_allow_html=True)
    
    