import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Fix module path
app_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(app_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models import CustomCNN, get_resnet50, get_mobilenetv2, get_efficientnetb0

CLASSES = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

@st.cache_resource
def load_model(model_name):
    num_classes = 4
    if model_name == "Custom CNN":
        model = CustomCNN(num_classes)
        path = r"C:\Users\Admin\Downloads\brain tumor classification\models\custom_cnn.pth"
    elif model_name == "ResNet50":
        model = get_resnet50(num_classes)
        path = r"C:\Users\Admin\Downloads\brain tumor classification\models\resnet50.pth"
    elif model_name == "MobileNetV2":
        model = get_mobilenetv2(num_classes)
        path = r"C:\Users\Admin\Downloads\brain tumor classification\models\mobilenetv2.pth"
    elif model_name == "EfficientNetB0":
        model = get_efficientnetb0(num_classes)
        path = r"C:\Users\Admin\Downloads\brain tumor classification\models\efficientnetb0.pth"
    else:
        raise ValueError("Invalid model name")

    state_dict = torch.load(path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# Set custom tab title and layout
st.set_page_config(page_title="🧠 Brain Tumor MRI Classification", layout="wide")

# App Title
st.markdown("## 🧠 Brain Tumor MRI Classification")

# Upload section
with st.container():
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("Upload a Brain MRI image to classify the tumor type using multiple deep learning models.")
    with col2:
        st.markdown(
            """
            <style>
            .small-upload .stButton > button {
                padding: 0.4rem 0.8rem;
                font-size: 0.8rem;
                height: auto;
            }
            </style>
            """,
            unsafe_allow_html=True
        )
        uploaded_file = st.file_uploader(
            label="Upload MRI",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key="upload"
        )

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)

    model_names = ["Custom CNN", "ResNet50", "MobileNetV2", "EfficientNetB0"]
    predictions = {}
    vote_counter = {cls: 0 for cls in CLASSES}

    for name in model_names:
        try:
            model = load_model(name)
            with torch.no_grad():
                output = model(image_tensor)
                probs = F.softmax(output, dim=1).numpy().flatten()
            pred_class = CLASSES[np.argmax(probs)]
            predictions[name] = (pred_class, probs)
            vote_counter[pred_class] += 1
        except Exception as e:
            predictions[name] = ("Error", [0.0] * len(CLASSES))
            st.error(f"❌ Failed to load {name}: {e}")

    # Final layout: image + predictions
    st.markdown("### 📊 Prediction Summary")
    col_left, col_right = st.columns([1.5, 2.5])

    with col_left:
        st.image(image, caption="🖼️ Uploaded MRI", use_container_width=True)

    with col_right:
        final_prediction = max(vote_counter, key=vote_counter.get)
        st.markdown(f"<h3 style='color:#4CAF50;'>🧠 Result: <code>{final_prediction}</code></h3>", unsafe_allow_html=True)

        vote_summary = "".join([
            f"<li><strong>{cls}</strong>: {vote_counter[cls]} vote{'s' if vote_counter[cls] != 1 else ''}</li>"
            for cls in CLASSES
        ])
        st.markdown(f"<ul style='list-style: square; padding-left: 20px'>{vote_summary}</ul>", unsafe_allow_html=True)

        # Show checkbox for detailed model-wise predictions
        show_details = st.checkbox("📊 Show Details")

        if show_details:
            st.markdown("### 🔍 Model-wise Prediction Details")
            model_cols = st.columns(4)
            for i, name in enumerate(model_names):
                pred_class, probs = predictions[name]
                with model_cols[i]:
                    st.markdown(f"**🔎 {name}**")
                    st.markdown(f"**Predicted:** `{pred_class}`")
                    st.code("\n".join([
                        f"{cls}: {probs[j]*100:.2f}%" for j, cls in enumerate(CLASSES)
                    ]))