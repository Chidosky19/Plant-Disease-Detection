import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Load trained model
model = tf.keras.models.load_model(
    "models/plant_disease_model.keras"
)

# Load plant disease names
with open("models/class_names.json", "r") as file:
    class_names = json.load(file)

# Page settings
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# App title
st.title("🌿 Plant Disease Detection System")

st.write(
    "Upload a picture of a plant leaf to identify "
    "possible diseases using Artificial Intelligence."
)

# Upload image
uploaded_file = st.file_uploader(
    "Choose a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Plant Leaf",
        use_container_width=True
    )

    # Prediction button
    if st.button("Detect Plant Disease"):

        # Prepare image
        image = image.resize((128, 128))
        image_array = np.array(image)
        image_array = np.expand_dims(image_array, axis=0)

        # Make prediction
        predictions = model.predict(image_array)

        predicted_index = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_index])

        disease_name = class_names[predicted_index]

        # Display result
        st.success("Prediction Completed!")

        st.subheader("Prediction Result")

        st.write("**Plant Disease:**", disease_name)

        st.write(
            f"**Confidence:** {confidence * 100:.2f}%"
        )

        st.info(
            "This is an AI-based prediction. "
            "Please consult an agricultural expert "
            "before making treatment decisions."
        )