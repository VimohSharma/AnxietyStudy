import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ==============================
# Load the tuned Random Forest model
# ==============================
with open("RandomForest_Tuned_Model.pkl", "rb") as f:
    best_rf = pickle.load(f)

# (Optional) Load your linear regression scratch results
# with open("Linear_Reg_Model.pkl", "rb") as f:
#     linear_reg = pickle.load(f)

# ==============================
# Page Title
# ==============================
st.title("Anxiety Level Prediction App")
st.write("""
This app predicts a person's **Anxiety Level (1–10)** based on lifestyle, health, and stress factors.  
It also shows model comparison and feature importance.
""")

# ==============================
# Model Comparison Table
# ==============================
st.subheader("Model Performance Comparison")

# Replace these with your actual metrics
results = {
    "Model": ["Linear Regression (GD)", 
              "Random Forest (baseline)", 
              "Random Forest (tuned)"],
    "Test MSE": [1.33, 1.07, 1.03],   # fill with your values
    "R²": [0.71, 0.76, 0.77],       # fill with your values
    "MAE": [0.92, 0.82, 0.81]       # fill with your values
}
results_df = pd.DataFrame(results)
st.dataframe(results_df)

# ==============================
# Feature Importance
# ==============================
st.subheader("Feature Importance (Random Forest)")
importances = pd.DataFrame({
    "Feature": best_rf.feature_names_in_,
    "Importance": best_rf.feature_importances_
}).sort_values(by="Importance", ascending=True)

fig, ax = plt.subplots(figsize=(6,5))
ax.barh(importances["Feature"], importances["Importance"])
ax.set_title("Feature Importance")
st.pyplot(fig)

# ==============================
# Prediction Form
# ==============================
st.subheader("Enter Details for Prediction")

# Collect inputs
age = st.number_input("Age", min_value=10, max_value=100, value=25)
sleep = st.slider("Sleep Hours", 0, 12, 7)
stress = st.slider("Stress Level (1-10)", 1, 10, 5)
activity = st.slider("Physical Activity (hrs/week)", 0, 20, 3)
alcohol = st.slider("Alcohol Consumption (drinks/week)", 0, 20, 1)
heart_rate = st.slider("Heart Rate (bpm)", 40, 120, 72)
therapy = st.slider("Therapy Sessions (per month)", 0, 10, 0)
diet = st.slider("Diet Quality (1-10)", 1, 10, 5)
col1, col2, col3 = st.columns(3)

with col1:
    smoking = st.checkbox("Smoking") 
    smoking = 1 if smoking else 0    

with col2:
    medication = st.checkbox("Medication")
    medication = 1 if medication else 0

with col3:
    family_history = st.checkbox("Family History of Anxiety")
    family_history = 1 if family_history else 0


# Arrange features in same order as training
input_data = pd.DataFrame([[
    age, sleep, activity, alcohol, smoking, family_history,
    stress, heart_rate, medication, therapy, diet,
]], columns=[
    "Age", "Sleep Hours", "Physical Activity (hrs/week)", "Alcohol Consumption (drinks/week)", 
    "Smoking", "Family History of Anxiety", "Stress Level (1-10)", "Heart Rate (bpm)", 
    "Medication", "Therapy Sessions (per month)", "Diet Quality (1-10)"
])

# Predict
if st.button("Predict Anxiety Level"):
    prediction = best_rf.predict(input_data)[0]
    st.success(f"Predicted Anxiety Level: **{prediction:.2f} / 10**")
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center;">
        <p>Developed by <b>Vimoh Sharma</b> | 
        <a href="https://github.com/VimohSharma" target="_blank">GitHub</a> | 
        <a href="https://linkedin.com/in/vimoh" target="_blank">LinkedIn</a> | 
        <a href="https://sharmavimoh.netlify.app" target="_blank">Portfolio</a>
        </p>
    </div>
    """,
    unsafe_allow_html=True

)
