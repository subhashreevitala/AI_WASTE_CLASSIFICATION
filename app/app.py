
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="AI Waste Classification",
    page_icon="♻️",
    layout="wide"
)

st.title("♻️ AI Waste Classification System")
st.write(
    "An AI-powered system that identifies waste "
    "and helps users separate it into categories."
)

# Load trained model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "models/waste_classifier.keras"
    )

    with open("models/class_names.json", "r") as f:
        classes = json.load(f)

    return model, classes

model, class_names = load_model()

# Session history
if "history" not in st.session_state:
    st.session_state.history = []

# Waste information
waste_info = {
    "plastic": {
        "bin": "Plastic Waste Bin",
        "advice": "Keep plastic waste separate for recycling."
    },
    "paper": {
        "bin": "Paper Waste Bin",
        "advice": "Keep paper and cardboard dry for recycling."
    },
    "metal": {
        "bin": "Metal Waste Bin",
        "advice": "Separate metal items for recycling."
    },
    "organic": {
        "bin": "Organic Waste Bin",
        "advice": "Organic waste can be suitable for composting."
    }
}

# Input options
st.subheader("Upload or Capture Waste Image")

option = st.radio(
    "Choose image input method:",
    ["Upload Image", "Use Camera"],
    horizontal=True
)

image_file = None

if option == "Upload Image":
    image_file = st.file_uploader(
        "Choose a waste image",
        type=["jpg", "jpeg", "png"]
    )
else:
    image_file = st.camera_input("Capture waste image")

# Prediction
if image_file is not None:

    image = Image.open(image_file).convert("RGB")

    st.image(
        image,
        caption="Selected Waste Image",
        width=350
    )

    if st.button("Classify Waste", type="primary"):

        with st.spinner("AI is analysing the image..."):

            resized_image = image.resize((160, 160))

            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            predictions = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = int(
                np.argmax(predictions[0])
            )

            category = class_names[predicted_index]

            confidence = float(
                predictions[0][predicted_index] * 100
            )

            info = waste_info.get(
                category,
                {
                    "bin": "Unknown Bin",
                    "advice": "Please check this item manually."
                }
            )

            st.session_state.history.append({
                "category": category.title(),
                "confidence": round(confidence, 2)
            })

        st.success("Waste classification completed!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Category",
                category.title()
            )

        with col2:
            st.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )

        st.subheader("♻️ Suggested Waste Bin")
        st.info(info["bin"])

        st.write(info["advice"])

        if confidence < 60:
            st.warning(
                "Low confidence prediction. "
                "Please verify the category manually."
            )

# Dashboard
st.divider()
st.header("📊 Classification Dashboard")

history = st.session_state.history

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Images Classified", len(history))

with col2:
    st.metric(
        "Categories Identified",
        len(set(item["category"] for item in history))
    )

if history:
    st.subheader("Classification History")

    st.dataframe(
        history,
        use_container_width=True
    )

    counts = {}

    for item in history:
        counts[item["category"]] = (
            counts.get(item["category"], 0) + 1
        )

    st.subheader("Waste Category Distribution")

    st.bar_chart(counts)

st.divider()

st.caption(
    "AI Waste Classification System | "
    "Powered by Python, TensorFlow and MobileNetV2"
)
