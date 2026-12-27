import streamlit as st
import numpy as np
import torch
from torch import nn
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("cwru_cnn.pt")

class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 8 * 8, 64), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(64, n_classes),
        )
    def forward(self, x):
        return self.layers(x)

st.set_page_config(page_title="CWRU Bearing Classifier", page_icon="⚙️")
st.title("Bearing Vibration Image Classifier")
st.write("Upload one 32×32 image stored in a `.npy` file.")

if not MODEL_PATH.exists():
    st.error("Model file cwru_cnn.pt is missing. Save the trained model next to app.py first.")
    st.stop()

checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
classes = checkpoint["classes"]
model = SmallCNN(len(classes))
model.load_state_dict(checkpoint["model_statue"])
model.eval()

uploaded = st.file_uploader("Choose a .npy image", type=["npy"])
if uploaded is not None:
    image = np.load(uploaded, allow_pickle=False)
    image = np.asarray(image, dtype=np.float32).squeeze()
    if image.shape != (32, 32):
        st.error(f"Expected a 32×32 image; received {image.shape}.")
        st.stop()
    lo, hi = float(image.min()), float(image.max())
    if hi > lo:
        image = (image - lo) / (hi - lo)
    x = torch.from_numpy(image[None, None, :, :])
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    i = int(torch.argmax(probs))
    st.image(image, caption="Input image", clamp=True)
    st.success(f"Prediction: {classes[i]}  |  score: {float(probs[i]):.1%}")
    st.subheader("Scores by class")
    st.bar_chart({name: float(probs[j]) for j, name in enumerate(classes)})
    st.caption("Prototype result. Confidence scores are not calibrated and the random image split may overstate real-world performance.")
