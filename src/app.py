import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

IMG_SIZE = (224, 224)
CLASS_NAMES = ["Pas de fracture", "Fracture"]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("../model.h5")

model = load_model()

st.set_page_config(page_title="Détecteur de Fracture", layout="centered")
st.title("🦴 Détecteur de fracture")
st.write("Upload une radio, je te sors une prédiction simple et un camembert clair.")

uploaded_file = st.file_uploader("Dépose une image :", type=["png", "jpg", "jpeg"])

if uploaded_file:

    with st.container(border=True):
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Image chargée", width=450)

    img = image.resize(IMG_SIZE)
    x = np.array(img) / 255.0
    x = np.expand_dims(x, 0)

    probs_raw = model.predict(x)[0]

    if isinstance(probs_raw, (float, np.floating)):
        probs_raw = np.array([probs_raw])

    if len(probs_raw) == 1:
        p_fracture = float(probs_raw[0])
        p_no_fracture = 1 - p_fracture
        probs = np.array([p_no_fracture, p_fracture])
    else:
        probs = probs_raw / probs_raw.sum()

    labels = [f"{CLASS_NAMES[i]}: {probs[i]*100:.1f}%" for i in range(2)]

    fig, ax = plt.subplots(figsize=(4,4))
    ax.pie(probs, labels=labels, autopct="%1.1f%%", startangle=90)
    ax.axis("equal")

    st.subheader("Résultat")
    st.pyplot(fig)

    pred = CLASS_NAMES[np.argmax(probs)]
    proba = probs[np.argmax(probs)] * 100

    st.success(f"**Conclusion : {pred} ({proba:.1f}%)**")
