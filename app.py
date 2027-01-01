import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "BreastInsight_v2.h5")
CLASS_NAMES = ["benign", "malignant", "normal"]

st.set_page_config(page_title="BreastInsight", page_icon="🩻", layout="centered")


@st.cache_resource
def load_model(path):  # path is part of the cache key: a new model file must not reuse the old one
    return tf.keras.models.load_model(path)


model = load_model(MODEL_PATH)

st.title("🩻 BreastInsight")
st.markdown(
    "Classifies breast ultrasound images as **normal**, **benign**, or **malignant**. "
    "Trained on the [BUSI dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)."
)

st.error(
    "⚠️ **Not for clinical use.** This is a research/educational demo, not a diagnostic tool. "
    "In cross-validation its training method reached 77% accuracy, missed about 1 in 7 malignant "
    "scans, and was wrong in about 1 in 3 of its malignant calls — see **Model Performance** below before reading anything into "
    "a single prediction.",
    icon="⚠️",
)

uploaded = st.file_uploader("Upload a breast ultrasound image", type=["png", "jpg", "jpeg"])

img = None
if uploaded is not None:
    try:
        raw = Image.open(uploaded, formats=["PNG", "JPEG"])
        if raw.mode[0] in "IF":  # 16/32-bit: convert("RGB") clips it to white and a label would still show
            raise ValueError("unsupported bit depth")
        img = raw.convert("RGB").resize((224, 224))
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):  # Pillow raises all four on bad files
        st.error("This file could not be read as a PNG or JPEG image. It may be corrupted, another format, or 16-bit (only 8-bit images work).")

if img is not None:
    st.image(img, caption="Uploaded image", width=300)

    # The model rescales internally -- feed raw 0-255 pixels, do not pre-normalize.
    x = np.expand_dims(np.array(img), axis=0)
    pred = model.predict(x, verbose=0)[0]
    probs = tf.nn.softmax(pred).numpy()
    top = int(np.argmax(probs))

    st.subheader(f"Prediction: **{CLASS_NAMES[top]}**")
    for name, p in sorted(zip(CLASS_NAMES, probs), key=lambda t: -t[1]):
        st.write(f"{name}: {p:.1%}")
        st.progress(float(p))

st.divider()
st.subheader("Model Performance")
st.markdown(
    """
5-fold cross-validation on 762 images, with detected copies of a scan kept on one side of every split:

| Metric | Value |
|---|---|
| Overall accuracy | 77.0% |
| Benign recall | 73.1% |
| Malignant recall | 85.3% |
| Normal recall | 77.1% |

The dataset is small and comes from one source, and results on other equipment or patients are
unknown. The figures describe the training method, not this exact model file, which
learned from most of these images: a BUSI scan uploaded here will look better than a new one. See the [repo](https://github.com/aljuhaeda/BreastInsight) for the full
method and data-integrity history behind these numbers.
"""
)
