
import sys
import json
from pathlib import Path

import streamlit as st
import torch
import numpy as np
from PIL import Image

# Project paths
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from model import TamilOCRModel

MODEL_PATH = BASE_DIR / "checkpoints" / "best_model.pth"
VOCAB_PATH = BASE_DIR / "src" / "vocabulary.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

st.set_page_config(
    page_title="Tamil Handwriting Recognition",
    page_icon="📝",
    layout="wide"
)


# Load trained model
@st.cache_resource
def load_model():

    with open(VOCAB_PATH, encoding="utf-8") as f:
        vocabulary = json.load(f)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    num_classes = checkpoint[
        "model_state"
    ]["classifier.weight"].shape[0]

    model = TamilOCRModel(
        num_classes=num_classes,
        hidden_size=128
    )

    model.load_state_dict(checkpoint["model_state"])
    model.to(DEVICE)
    model.eval()

    return model, vocabulary


# Image preprocessing
def preprocess_image(image):

    image = image.convert("L")

    width, height = image.size

    new_width = max(4, round(width * 32 / height))

    image = image.resize(
        (new_width, 32),
        Image.Resampling.LANCZOS
    )

    tensor = torch.from_numpy(
        np.array(image)
    ).float()

    tensor = tensor / 255.0
    tensor = (tensor - 0.5) / 0.5

    return tensor.unsqueeze(0).unsqueeze(0).to(DEVICE)


# Recognition and confidence estimation
def predict(image, model, vocabulary):

    tensor = preprocess_image(image)

    with torch.no_grad():

        output = model(tensor)

        probabilities = torch.softmax(
            output[0], dim=-1
        )

        scores, ids = probabilities.max(dim=-1)

    id_to_char = vocabulary["id_to_char"]
    blank_id = vocabulary["blank_id"]

    characters = []
    confidence_scores = []

    previous_id = None
    unmapped = False

    for char_id, score in zip(
        ids.tolist(), scores.tolist()
    ):

        if char_id == blank_id:
            previous_id = None
            continue

        if char_id != previous_id:

            char = id_to_char.get(str(char_id))

            if char is None:
                unmapped = True
                char = "\uFFFD"

            characters.append(char)
            confidence_scores.append(score)

        else:

            confidence_scores[-1] = max(
                confidence_scores[-1], score
            )

        previous_id = char_id

    text = "".join(characters)

    confidence = (
        sum(confidence_scores)
        / len(confidence_scores)
        if confidence_scores else 0.0
    )

    return text, confidence, unmapped


# Application interface
st.title("Tamil Handwriting Recognition")

st.subheader(
    "Reliability-Aware Tamil Handwritten Word "
    "Recognition Under Unseen Writing Conditions"
)

st.sidebar.header("Model Information")

st.sidebar.write("Architecture: CNN + BiLSTM + CTC")
st.sidebar.write("Dataset: IHTR 2023 Tamil")
st.sidebar.write(f"Device: {DEVICE}")

st.sidebar.markdown("---")

st.sidebar.metric("Baseline Character Accuracy", "68.99%")
st.sidebar.metric("Baseline Word Accuracy", "32.60%")

threshold = st.sidebar.slider(
    "Experimental confidence threshold",
    min_value=0,
    max_value=100,
    value=80
)

uploaded_file = st.file_uploader(
    "Upload a handwritten Tamil word image",
    type=["jpg", "jpeg", "png", "bmp"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Input Image")

        st.image(
            image,
            caption="Uploaded handwriting"
        )

    with col2:

        st.subheader("Recognition Result")

        if st.button(
            "Recognize Text",
            type="primary"
        ):

            with st.spinner("Recognizing handwriting..."):

                model, vocabulary = load_model()

                text, confidence, unmapped = predict(
                    image, model, vocabulary
                )

            st.markdown("### Recognized Tamil Text")

            st.write(text if text else "No text detected")

            percentage = confidence * 100

            st.metric(
                "Raw Confidence Score",
                f"{percentage:.2f}%"
            )

            st.progress(float(confidence))

            if text and not unmapped and percentage >= threshold:

                st.success("Accepted by confidence threshold")

            else:

                st.warning(
                    "Manual verification recommended"
                )

            st.download_button(
                "Download Recognized Text",
                data=text.encode("utf-8"),
                file_name="recognized_tamil.txt",
                mime="text/plain"
            )

st.info(
    "This prototype recognizes single handwritten Tamil "
    "words. Confidence scores are not yet calibrated "
    "and do not guarantee prediction correctness."
)
