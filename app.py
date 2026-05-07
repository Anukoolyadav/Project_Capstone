import streamlit as st
import torch
from PIL import Image
from torchvision import transforms, models
import pandas as pd
import matplotlib.pyplot as plt

# Class names
class_names = [
    "Stage 0 (Early-Green)",
    "Stage 1 (Early-Green)",
    "Stage 2 (Early-Green)",
    "Stage 3 (Middle-Yellowing)",
    "Stage 4 (Middle-Yellowing)",
    "Stage 5 (Mature-Harvest Ready)",
    "Stage 6 (Mature-Harvest Ready)"
]

# Load model
model = models.vgg16(weights=None)
model.classifier[6] = torch.nn.Sequential(
    torch.nn.Dropout(0.5),
    torch.nn.Linear(4096, 7)
)

model.load_state_dict(torch.load("vgg16_crop_maturity.pth", map_location="cpu"))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# UI
st.title("Crop Maturity Detection")

uploaded_file = st.file_uploader("Upload Crop Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)

        confidence, pred = torch.max(probs, 1)

    predicted_stage = class_names[pred.item()]
    confidence_score = confidence.item() * 100

    st.success(f"Prediction: {predicted_stage}")
    st.info(f"Confidence: {confidence_score:.2f}%")

    # Stage Information Table
    stage_data = {
        "Stage": [
            "Stage 0",
            "Stage 1",
            "Stage 2",
            "Stage 3",
            "Stage 4",
            "Stage 5",
            "Stage 6"
        ],
        "Description": [
            "Early Green",
            "Early Green",
            "Early Green",
            "Middle Yellowing",
            "Middle Yellowing",
            "Mature Harvest Ready",
            "Mature Harvest Ready"
        ]
    }

    stage_df = pd.DataFrame(stage_data)

    st.subheader("Crop Growth Stages")
    st.table(stage_df)

    # Confidence Graph
    st.subheader("Prediction Confidence")

    fig, ax = plt.subplots(figsize=(6, 3))

    ax.bar([predicted_stage], [confidence_score])

    ax.set_ylabel("Confidence %")
    ax.set_ylim(0, 100)
    ax.set_title("Model Confidence")

    st.pyplot(fig)