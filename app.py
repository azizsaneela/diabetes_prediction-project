import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

df = pd.read_csv("diabetes.csv")

st.set_page_config(page_title="Diabetes Dashboard", page_icon="💉", layout="wide")

st.markdown("""
<style>
body {
    background-color: #f5f5f5;  /* light grey background */
    color: #111111;
}
.navbar {
    background-color: #4d4d4d;
    padding: 10px;
    border-radius: 5px;
}
.navbar a {
    color: white;
    text-decoration: none;
    margin: 0px 15px;
    font-weight: bold;
}
.navbar a:hover {
    color: #00bfa5;
}
.card {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 2px 2px 15px rgba(0,0,0,0.1);
    margin-bottom: 20px;
    color: #111111;
}
.metric-card {
    background-color: #ffffff;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 2px 2px 15px rgba(0,0,0,0.1);
    text-align: center;
    margin-bottom: 20px;
    color: #111111;
}
.metric-card h3 {
    font-size: 28px;
    font-weight: bold;
    margin: 0;
    color: #111111;
}
.metric-card p {
    margin: 5px 0 0 0;
    font-size: 16px;
    color: #333333;
}
.prediction-box {
    background-color: #e0e0e0;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 2px 2px 12px rgba(0,0,0,0.1);
    margin-top: 15px;
    color: #111111;
}
.title-style {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    color: #ffffff;  /* white text */
    background-color: #4d4d4d;  /* dark bar behind title */
    padding: 15px;
    border-radius: 10px;
}
.subtitle-style {
    font-size: 18px;
    text-align: center;
    color: #ffffff;  /* white subtitle text */
    background-color: #6e6e6e;  /* slightly lighter grey bar */
    padding: 8px;
    border-radius: 8px;
    margin-bottom: 30px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="navbar">
<a href="#home">Home</a>
<a href="#dataset">Dataset</a>
<a href="#visualizations">Visualizations</a>
<a href="#prediction">Prediction</a>
<a href="#insights">Insights</a>
</div>
""", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

st.markdown('<a name="home"></a>', unsafe_allow_html=True)
st.markdown('<div class="title-style">💉 Diabetes Prediction Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-style">Clean and professional overview of dataset and predictions</div>', unsafe_allow_html=True)

col1, col2, col3, col4, col5 = st.columns(5)

metrics = [
    ("Total Patients", len(df)),
    ("Total Diabetic", df["Outcome"].sum()),
    ("Total Non-Diabetic", len(df)-df["Outcome"].sum()),
    ("Average Glucose", f"{df['Glucose'].mean():.2f}"),
    ("Average BMI", f"{df['BMI'].mean():.2f}")
]

for col, (label, value) in zip([col1, col2, col3, col4, col5], metrics):
    col.markdown(f"""
    <div class="metric-card">
        <h3>{value}</h3>
        <p>{label}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

st.markdown('<a name="dataset"></a>', unsafe_allow_html=True)
st.subheader("Dataset Overview")
st.dataframe(df.head(20))
st.subheader("Summary Statistics")
st.write(df.describe())

st.markdown('<a name="visualizations"></a>', unsafe_allow_html=True)
st.subheader("Visual Explorations")
sns.set_style("whitegrid")

col1, col2 = st.columns(2)
with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Glucose Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df["Glucose"], bins=20, kde=True, color="#00bfa5", ax=ax)
    st.pyplot(fig)

    st.subheader("BMI Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df["BMI"], bins=20, kde=True, color="#ff6f61", ax=ax)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Age Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df["Age"], bins=20, kde=True, color="#f4d35e", ax=ax)
    st.pyplot(fig)

    st.subheader("Outcome Counts")
    fig, ax = plt.subplots()
    sns.countplot(x="Outcome", data=df, palette=["#00bfa5","#ff6f61"], ax=ax)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

st.subheader("Correlation Heatmap")
fig, ax = plt.subplots(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", center=0, linewidths=0.5, ax=ax)
st.pyplot(fig)

st.markdown('<a name="prediction"></a>', unsafe_allow_html=True)
st.header("Predict Diabetes for a Patient")
st.write("Enter patient details below:")

with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    preg = col1.number_input("Pregnancies", 0, 20)
    glucose = col2.number_input("Glucose", 0, 200)
    bp = col1.number_input("Blood Pressure", 0, 150)
    skin = col2.number_input("Skin Thickness", 0, 100)
    insulin = col1.number_input("Insulin", 0, 900)
    bmi = col2.number_input("BMI", 0.0, 70.0)
    dpf = col1.number_input("Diabetes Pedigree Function", 0.0, 3.0)
    age = col2.number_input("Age", 1, 100)
    st.markdown('</div>', unsafe_allow_html=True)

if st.button("Predict Diabetes ✅"):
    data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    data = scaler.transform(data)
    prediction = model.predict(data)
    probability = model.predict_proba(data)[0][1]

    if prediction[0] == 1:
        st.markdown(f'''
        <div class="prediction-box">
            <h4>⚠️ Likely Diabetic</h4>
            <p>Probability: {probability:.2f}</p>
        </div>
        ''', unsafe_allow_html=True)
    else:
        st.markdown(f'''
        <div class="prediction-box">
            <h4>🎉 Not Diabetic</h4>
            <p>Probability: {1-probability:.2f}</p>
        </div>
        ''', unsafe_allow_html=True)

st.markdown('<a name="insights"></a>', unsafe_allow_html=True)
st.subheader("Dataset Insights")
st.write(df[df["Outcome"]==1][["Glucose","BMI","Age"]].describe())

st.subheader("Correlation with Outcome")
fig, ax = plt.subplots(figsize=(7,5))
sns.heatmap(
    df.corr()[["Outcome"]].sort_values(by="Outcome", ascending=False),
    annot=True,
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
    ax=ax
)
st.pyplot(fig)
