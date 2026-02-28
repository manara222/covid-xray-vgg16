import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input
from io import BytesIO
import textwrap

# -----------------------
# Settings
# -----------------------
MODEL_PATH = "best_model.keras"  # لازم يكون في نفس فولدر app.py
IMG_SIZE = 224
class_names = ["Covid", "Normal", "Viral Pneumonia"]  # ✅ نفس ترتيب Kaggle

# -----------------------
# Load model
# -----------------------
model = load_model(MODEL_PATH)

# -----------------------
# Helpers
# -----------------------
def prepare_image(pil_img: Image.Image) -> np.ndarray:
    pil_img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.array(pil_img, dtype=np.float32)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    return x

def softmax_if_needed(preds: np.ndarray) -> np.ndarray:
    s = float(np.sum(preds))
    if not (0.98 <= s <= 1.02):
        preds = tf.nn.softmax(preds).numpy()
    return preds

def confidence_style(conf: float):
    # لون حسب الثقة
    if conf >= 0.75:
        return "🟩 High confidence", "success"
    elif conf >= 0.55:
        return "🟨 Medium confidence", "warning"
    else:
        return "🟥 Low confidence", "error"

def make_report(filename, predicted_class, conf, probs_dict):
    lines = []
    lines.append("COVID-19 X-ray Classification Report")
    lines.append("-" * 40)
    lines.append(f"Image file: {filename}")
    lines.append(f"Predicted class: {predicted_class}")
    lines.append(f"Confidence: {conf*100:.2f}%")
    lines.append("")
    lines.append("Class probabilities:")
    for k, v in probs_dict.items():
        lines.append(f"- {k}: {v*100:.2f}%")
    return "\n".join(lines)

# -----------------------
# UI
# -----------------------
st.set_page_config(page_title="COVID X-ray Classification", layout="centered")

st.title("🩻 COVID-19 X-ray Classification App")
st.caption("VGG16 Transfer Learning + Fine-tuning | 3 Classes (Covid / Normal / Viral Pneumonia)")

with st.expander("ℹ️ About this project"):
    st.write(
        "- Model: **VGG16** (ImageNet pre-trained) + custom classification head\n"
        "- Fine-tuning: Unfreeze last block for better medical feature extraction\n"
        "- Output: Prediction + confidence + probability chart\n"
    )

uploaded_file = st.file_uploader("📤 Upload a chest X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    x = prepare_image(img)
    preds = model.predict(x, verbose=0)[0]
    preds = softmax_if_needed(preds)

    pred_index = int(np.argmax(preds))
    predicted_class = class_names[pred_index]
    confidence = float(preds[pred_index])

    # Prob dict
    probs_dict = {class_names[i]: float(preds[i]) for i in range(len(class_names))}

    st.markdown("## 🔍 Prediction Result")

    label, box = confidence_style(confidence)
    if box == "success":
        st.success(f"Predicted Class: **{predicted_class}**  |  {label}")
    elif box == "warning":
        st.warning(f"Predicted Class: **{predicted_class}**  |  {label}")
    else:
        st.error(f"Predicted Class: **{predicted_class}**  |  {label}")

    st.markdown(f"### Confidence: **{confidence*100:.2f}%**")
    st.progress(min(max(confidence, 0.0), 1.0))

    if confidence < 0.55:
        st.info("⚠️ Confidence is low. Try another image or higher quality X-ray.")

    st.markdown("## 📊 Class Probabilities")
    st.bar_chart(probs_dict)

    st.markdown("## 🏆 Top Predictions")
    top_idx = np.argsort(preds)[::-1]

    # Cards style
    for rank, i in enumerate(top_idx[:3], start=1):
        name = class_names[i]
        prob = float(preds[i]) * 100
        st.markdown(
            f"""
            <div style="
                padding:14px;
                border-radius:14px;
                margin-bottom:10px;
                background: rgba(255,255,255,0.06);
                border: 1px solid rgba(255,255,255,0.10);
            ">
                <div style="font-size:18px;"><b>{rank}) {name}</b></div>
                <div style="opacity:0.9;">Probability: <b>{prob:.2f}%</b></div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # -------- Download Report --------
    report_text = make_report(
        filename=getattr(uploaded_file, "name", "uploaded_image"),
        predicted_class=predicted_class,
        conf=confidence,
        probs_dict=probs_dict
    )

    st.markdown("## 📥 Download")
    st.download_button(
        label="⬇️ Download Prediction Report (.txt)",
        data=report_text,
        file_name="prediction_report.txt",
        mime="text/plain"
    )