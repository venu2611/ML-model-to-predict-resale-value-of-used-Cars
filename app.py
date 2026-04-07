import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ---------------- LOAD ----------------
model = joblib.load('car_price_model.pkl')
columns = joblib.load('columns.pkl')

st.set_page_config(page_title="Car Price Predictor", layout="centered")

# ---------------- HEADER ----------------
st.title("🚗 Used Car Price Prediction App")
st.markdown("### Get accurate resale value instantly")

st.markdown("---")

# ---------------- BRAND + IMAGE ----------------
brand = st.selectbox("Select Brand", ["Maruti", "Hyundai", "Honda", "Toyota", "Mahindra"])

# Show image (simple mapping)
image_dict = {
    "Maruti": "https://upload.wikimedia.org/wikipedia/commons/5/5f/Maruti_Suzuki_Swift.jpg",
    "Hyundai": "https://upload.wikimedia.org/wikipedia/commons/5/5e/Hyundai_i20.jpg",
    "Honda": "https://upload.wikimedia.org/wikipedia/commons/7/7d/Honda_City.jpg",
    "Toyota": "https://upload.wikimedia.org/wikipedia/commons/3/3e/Toyota_Corolla.jpg",
    "Mahindra": "https://upload.wikimedia.org/wikipedia/commons/1/1b/Mahindra_XUV500.jpg"
}

st.image(image_dict[brand], width=400)

st.markdown("---")

# ---------------- INPUTS ----------------
st.subheader("📋 Car Details")

col1, col2 = st.columns(2)

with col1:
    year = st.number_input("Year", 1990, 2025)
    km_driven = st.number_input("Kilometers Driven", 0)
    seats = st.number_input("Seats", 1)

with col2:
    new_price = st.number_input("New Price (Lakhs)", 0.0)
    mileage = st.number_input("Mileage", 0.0)
    engine = st.number_input("Engine (CC)", 0.0)

power = st.number_input("Power (bhp)", 0.0)

location = st.selectbox("Location", ["Bangalore", "Chennai", "Coimbatore"])

st.markdown("---")

# ---------------- PREDICT ----------------
if st.button("💰 Predict Price"):

    input_dict = dict.fromkeys(columns, 0)

    # Numeric
    input_dict['Year'] = year
    input_dict['Kilometers_Driven'] = km_driven
    input_dict['Seats'] = seats
    input_dict['New_Price'] = new_price
    input_dict['mileage_num'] = mileage
    input_dict['engine_num'] = engine
    input_dict['power_num'] = power

    # Location
    input_dict[f'Location_{location}'] = 1

    # Convert
    input_df = pd.DataFrame([input_dict])

    # Predict
    price = model.predict(input_df)[0]

    # ---------------- OUTPUT ----------------
    st.subheader("📊 Estimated Price")

    st.success(f"₹ {round(price,2)} Lakhs")

    # ---------------- PRICE RANGE GRAPH ----------------
    st.subheader("📈 Price Range Estimate")

    low = price * 0.9
    high = price * 1.1

    fig, ax = plt.subplots()
    ax.bar(["Low", "Predicted", "High"], [low, price, high])
    ax.set_ylabel("Price (Lakhs)")

    st.pyplot(fig)

    st.info("This shows expected price variation range.")

    st.markdown("---")
    st.caption(" Powered by Machine Learning | Cars4U")