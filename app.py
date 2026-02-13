import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import torch.fft
from model import DeepFakeDetector
import sys
import os

sys.path.append(os.path.dirname(__file__))

# 1. CONFIG
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 2. LOAD MODEL
@st.cache_resource
def load_model():
    model = DeepFakeDetector(pretrained=True)
    try:
        model.load_state_dict(torch.load("weights.pth", map_location=DEVICE))
    except FileNotFoundError:
        st.error("⚠️ weights.pth not found!")
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# 3. PREPROCESSING
base_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def compute_fft(image_tensor):
    # Convert to grayscale
    gray = 0.299 * image_tensor[0] + 0.587 * image_tensor[1] + 0.114 * image_tensor[2]
    # FFT
    f = torch.fft.fft2(gray)
    fshift = torch.fft.fftshift(f)
    magnitude = 20 * torch.log(torch.abs(fshift) + 1e-6)
    magnitude = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-6)
    return magnitude.unsqueeze(0).unsqueeze(0) # Add batch and channel dims

# 4. PREDICTION FUNCTION
def predict(image, model):
    # 1. Prepare RGB
    rgb_tensor = base_transform(image).unsqueeze(0).to(DEVICE)
    
    # 2. Prepare FFT
    
    fft_tensor = compute_fft(rgb_tensor.squeeze(0)).to(DEVICE)
    
    with torch.no_grad():
        # PASS BOTH TO MODEL
        logits = model(rgb_tensor, fft_tensor)
        prob = torch.sigmoid(logits).item()
        
    return prob

# 5. UI
st.set_page_config(page_title="Detector", page_icon="🧬")
st.title("🧬 AI Image Detector")


uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
   
    
    prob = predict(image, model)
    
    
    col1, col2 = st.columns(2)
    
    with col1:
        if prob > 0.5:
            st.metric("Confidence", f"{prob*100:.1f}%")
        else:
            st.metric("Confidence", f"{(1-prob)*100:.1f}%")
            
    with col2:
        if prob > 0.5:
            st.success("📷 REAL IMAGE")
        else:
            st.error("🤖 AI GENERATED")