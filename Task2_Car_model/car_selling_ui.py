import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("car.csv")
model = joblib.load("car_price_model.pkl")

# -----------------------------
# Title
# -----------------------------
st.title("🚗 Car Selling Price Prediction & Analysis")
st.markdown("---")

# =============================
# Tabs
# =============================
tab1, tab2 = st.tabs(["🤖 Predict Price", "📊 Data Analysis"])

# =====================================================
# TAB 1 : Prediction
# =====================================================
with tab1:

    st.header("Predict Car Selling Price")

    present_price = st.number_input(
        "Present Price (Lakhs)",
        min_value=0.0,
        value=5.0
    )

    year = st.number_input(
        "Manufacturing Year",
        min_value=1990,
        max_value=datetime.now().year,
        value=2018
    )

    kms = st.number_input(
        "Kilometers Driven",
        min_value=0,
        value=30000
    )

    fuel = st.selectbox(
        "Fuel Type",
        ["Petrol", "Diesel", "CNG"]
    )

    seller = st.selectbox(
        "Seller Type",
        ["Dealer", "Individual"]
    )

    transmission = st.selectbox(
        "Transmission",
        ["Manual", "Automatic"]
    )

    owner = st.selectbox(
        "Previous Owners",
        [0, 1, 2, 3]
    )

    if st.button("Predict Selling Price"):

        car_age = datetime.now().year - year

        input_df = pd.DataFrame({
            "Present_Price": [present_price],
            "Kms_Driven": [kms],
            "Owner": [owner],
            "Car_Age": [car_age],
            "Fuel_Type_Diesel": [1 if fuel == "Diesel" else 0],
            "Fuel_Type_Petrol": [1 if fuel == "Petrol" else 0],
            "Seller_Type_Individual": [1 if seller == "Individual" else 0],
            "Transmission_Manual": [1 if transmission == "Manual" else 0]
        })

        prediction = model.predict(input_df)

        st.success(f"Estimated Selling Price: ₹ {prediction[0]:.2f} Lakhs")

# =====================================================
# TAB 2 : Data Analysis
# =====================================================
with tab2:

    st.header("Dataset Analysis")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("📊 Selling Price Distribution")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["Selling_Price"], kde=True, color="skyblue", ax=ax)
    st.pyplot(fig)

    st.subheader("⛽ Fuel Type Distribution")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=df, x="Fuel_Type", ax=ax)
    st.pyplot(fig)

    st.subheader("🚙 Seller Type Distribution")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=df, x="Seller_Type", ax=ax)
    st.pyplot(fig)

    st.subheader("⚙️ Transmission Distribution")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=df, x="Transmission", ax=ax)
    st.pyplot(fig)

    st.subheader("🔥 Correlation Heatmap")

    temp = df.copy()
    temp.drop("Car_Name", axis=1, inplace=True)

    temp["Fuel_Type"] = temp["Fuel_Type"].astype("category").cat.codes
    temp["Seller_Type"] = temp["Seller_Type"].astype("category").cat.codes
    temp["Transmission"] = temp["Transmission"].astype("category").cat.codes

    corr = temp.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)