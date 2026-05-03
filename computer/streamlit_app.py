import streamlit as st
import pickle
import numpy as np
import time
from PIL import Image
import os
import base64

# ---------------------------
# Load trained objects
# ---------------------------

model = pickle.load(open('finalized_model.sav', 'rb'))
sc = pickle.load(open('scaler.sav', 'rb'))
encoders = pickle.load(open('label_encoders.sav', 'rb'))

# ---------------------------
# Page setup
# ---------------------------
st.set_page_config(page_title="TechNova Laptops", layout="wide")

# Function to set background with smaller size
def set_bg(image_path, size_percent=100):
    with open(image_path, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()
    
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: 
                linear-gradient(rgba(0,0,0,0.45), rgba(0,0,0,0.45)),
                url("data:image/jpg;base64,{encoded}");
            background-size: {size_percent}% auto;  /* width = size_percent%, height auto */
            background-position: center top;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Set smaller background image (adjust 50 to any percentage you want)
#set_bg(r"C:\Users\Admin\OneDrive\Desktop\machine learning\computer\image\image2.jpg", size_percent=100)

# ---------------------------
# Show/Hide Inputs button at top-right
# ---------------------------
if "show_inputs" not in st.session_state:
    st.session_state.show_inputs = False

def toggle_inputs():
    st.session_state.show_inputs = not st.session_state.show_inputs

# Button in top-right corner using columns
col1, col2 = st.columns([8, 1])
with col2:
    st.button("Show/Hide Inputs prediction", on_click=toggle_inputs)

# ---------------------------
# Input fields appear centered along with title
# ---------------------------
if st.session_state.show_inputs:
    # Use 3 columns: left, center, right
    left, center, right = st.columns([1, 2, 1])

    with center:
        # Centered title and description
        st.markdown("<h1 style='text-align: center;'>💻Welcome TechNova laptop Price Prediction👋✨</h1>", unsafe_allow_html=True)
        #st.markdown("<p style='text-align: center;'>-your trusted laptop partner,trusted laptop dealer</p>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; font-style: italic; font-size: 28px;  font-weight: 500;'>- your trusted laptop partner, trusted laptop dealer</p>", unsafe_allow_html=True)
        st.subheader("Laptop Specifications")

        # Categorical inputs
        Company = st.selectbox("Company", encoders['Company'].classes_)
        Product = st.selectbox("Product Name", encoders['Product'].classes_)
        TypeName = st.selectbox("Type", encoders['TypeName'].classes_)
        Screen = st.selectbox("Screen Resolution", encoders['Screen'].classes_)
        Touchscreen = st.selectbox("Touchscreen", encoders['Touchscreen'].classes_)
        CPU_company = st.selectbox("CPU Manufacturer", encoders['CPU_company'].classes_)
        CPU_model = st.selectbox("CPU Model", encoders['CPU_model'].classes_)
        PrimaryStorageType = st.selectbox("Primary Storage Type", encoders['PrimaryStorageType'].classes_)
        SecondaryStorageType = st.selectbox("Secondary Storage Type", encoders['SecondaryStorageType'].classes_)
        GPU_company = st.selectbox("GPU Manufacturer", encoders['GPU_company'].classes_)
        GPU_model = st.selectbox("GPU Model", encoders['GPU_model'].classes_)

        # Numerical inputs
        Ram = st.number_input("RAM (GB)", min_value=2, max_value=64, step=2)
        CPU_freq = st.number_input("CPU Frequency (GHz)", min_value=1.0, max_value=5.0, step=0.1)
        PrimaryStorage = st.number_input("Primary Storage (GB)", min_value=128, max_value=2048, step=128)
        SecondaryStorage = st.number_input("Secondary Storage (GB)", min_value=0, max_value=2048, step=128)

        # Predict button
        if st.button("Predict Price"):
            user_input = {
                "Company": Company,
                "Product": Product,
                "TypeName": TypeName,
                "Ram": Ram,
                "Screen": Screen,
                "Touchscreen": Touchscreen,
                "CPU_company": CPU_company,
                "CPU_freq": CPU_freq,
                "CPU_model": CPU_model,
                "PrimaryStorage": PrimaryStorage,
                "SecondaryStorage": SecondaryStorage,
                "PrimaryStorageType": PrimaryStorageType,
                "SecondaryStorageType": SecondaryStorageType,
                "GPU_company": GPU_company,
                "GPU_model": GPU_model
            }

            # Encode categorical columns
            input_list = []
            for col in ['Company','Product','TypeName','Ram','Screen','Touchscreen',
                        'CPU_company','CPU_freq','CPU_model','PrimaryStorage',
                        'SecondaryStorage','PrimaryStorageType','SecondaryStorageType',
                        'GPU_company','GPU_model']:
                if col in encoders:
                    val = encoders[col].transform([user_input[col]])[0]
                else:
                    val = user_input[col]
                input_list.append(val)

            input_array = np.array(input_list).reshape(1, -1)
            input_scaled = sc.transform(input_array)
            predicted_price = model.predict(input_scaled)

            st.success(f"💰 Predicted Laptop Price: {predicted_price[0]:,.0f} Tsh")


# ---------------------------
# Footer copyright centered
# ---------------------------
st.markdown(
    """
    <div style='position: fixed; bottom: 10px; right: 20px; 
                font-style: italic; font-size: 14px; color: gray;'>
        © 2025 Breezy_360
    </div>
    """,
    unsafe_allow_html=True
)

    
