# import app as st
# import numpy as np
# import joblib

# # Load model
# model = joblib.load("new_pred.pkl")

# # Title
# st.title("🏠 House Price Prediction App")

# st.subheader("Enter House Details")

# # Inputs
# area = st.number_input("Area (sq ft)", min_value=0)
# bedroom = st.number_input("Bedrooms", min_value=0)
# bathroom = st.number_input("Bathrooms", min_value=0)

# # Prediction
# if st.button("Predict Price"):
#     new_house = np.array([[area, bedroom, bathroom]])
#     predicted_price = model.predict(new_house)

#     st.success(f"Predicted Price: ₹ {predicted_price[0]:,.2f}")










import streamlit as st
import numpy as np
import joblib

# Page config
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

# Load model
model = joblib.load("new_pred.pkl")

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        border-radius: 10px;
        height: 3em;
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("🏠 House Price Prediction System")
st.markdown("### Predict house prices using Machine Learning")

# # # Sidebar for input
# st.sidebar.header("Enter Property Details")

# Area = st.sidebar.slider("Area (sq ft)", 500, 5000, 1000)
# Bedroom = st.sidebar.slider("Bedrooms", 1, 10, 2)
# Bathroom = st.sidebar.slider("Bathrooms", 1, 10, 2)

# Main layout columns
# col1, col2 = st.columns(2)

# with col1:
#     st.subheader("📊 Input Summary")
#     st.write(f"**Area:** {"Area"} sq ft")
#     st.write(f"**Bedrooms:** {"Bedroom"}")
#     st.write(f"**Bathrooms:** {"Bathroom"}")

# with col2:
#     st.subheader("💡 Prediction")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Inputs")
    Area = st.slider("Area", 500, 5000, 1000)
    Bedroom = st.slider("Bedrooms", 1, 10, 2)
    Bathroom = st.slider("Bathrooms", 1, 10, 2)

with col2:
    st.subheader("Output")

    if st.button("Predict Price"):
        new_house = np.array([[Area, Bedroom, Bathroom]])
        predicted_price = model.predict(new_house)

        st.success(f"🏷️ Estimated Price: ₹ {predicted_price[0]:,.2f}")
