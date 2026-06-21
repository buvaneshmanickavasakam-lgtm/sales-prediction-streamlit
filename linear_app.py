import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("sales_model.pkl")

# App Title
st.title("📈 Sales Prediction App")
st.write("Predict Sales based on TV Advertising Budget")

# User Input
tv_budget = st.number_input(
    "Enter TV Advertising Budget",
    min_value=0.0,
    value=100.0,
    step=1.0
)

# Prediction Button
if st.button("Predict Sales"):
    input_data = np.array([[tv_budget]])
    prediction = model.predict(input_data)

    st.success(f"Predicted Sales: {prediction[0]:.2f}")

# Footer
st.markdown("---")
st.write("Simple Linear Regression Model - Advertising Dataset")