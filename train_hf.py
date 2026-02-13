import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from model import DeepFakeDetector
from tqdm import tqdm
import random
import torch.fft

# ---------------- SETTINGS ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 25
EPOCHS = 30         
LR = 0.0001         

print(f"✅ Settings: Device={DEVICE}, Epochs={EPOCHS} (FFT ENABLED)")

# ---------------- 1. LOAD DATASET ---------------- 
print("⏳ Loading full dataset...")
dataset = load_dataset("Parveshiiii/AI-vs-Real", split="train", verification_mode="no_checks")

if "binary_label" in dataset.column_names:
    dataset = dataset.rename_column("binary_label", "label")

# ---------------- 2. BALANCE DATA ----------------
print("⚖️  Balancing dataset...")
all_labels = dataset["label"]
real_indices = [i for i, x in enumerate(all_labels) if x == 1]
ai_indices = [i for i, x in enumerate(all_labels) if x == 0]

# Train on 3000 of each (6000 total) 
min_count = min(len(real_indices), len(ai_indices), 3000)
print(f"   Training on {min_count} Real and {min_count} AI images")

balanced_indices = real_indices[:min_count] + ai_indices[:min_count]
random.shuffle(balanced_indices)
dataset = dataset.select(balanced_indices)

# ---------------- 3. FFT & TRANSFORMS ----------------
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def compute_fft(image_tensor):
    # 1. Convert RGB to Grayscale (approx)
    
    gray = 0.299 * image_tensor[0] + 0.587 * image_tensor[1] + 0.114 * image_tensor[2]
    
    # 2. Compute 2D FFT
    f = torch.fft.fft2(gray)
    fshift = torch.fft.fftshift(f)
    
    # 3. Log Magnitude (Visualizes the frequency patterns)
    magnitude = 20 * torch.log(torch.abs(fshift) + 1e-6)
    
    # 4. Normalize to 0-1 range roughly
    magnitude = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-6)
    
    return magnitude.unsqueeze(0) 

def collate_fn(batch):
    rgb_images = []
    fft_images = []
    labels = []
    
    for item in batch:
        # RGB Processing
        pil_img = item["image"].convert("RGB")
        rgb = image_transform(pil_img)
        
        # FFT Processing 
        fft = compute_fft(rgb)
        
        rgb_images.append(rgb)
        fft_images.append(fft)
        labels.append(item["label"])
        
    return (
        torch.stack(rgb_images), 
        torch.stack(fft_images), 
        torch.tensor(labels).float().unsqueeze(1)
    )

# ---------------- 4. TRAIN ----------------
train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

print("🏗️  Initializing model...")
model = DeepFakeDetector(pretrained=True).to(DEVICE)

# protects the pre-trained knowledge!
for param in model.rgb_backbone.parameters():
    param.requires_grad = False

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

print("🚀 Starting FFT-Enhanced Training...")
model.train()

for epoch in range(EPOCHS):
    total_loss = 0
    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    
    for rgb, fft, labels in loop:
        rgb, fft, labels = rgb.to(DEVICE), fft.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        
        
        outputs = model(rgb, fft)
        
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    print(f"✅ Epoch {epoch+1} Avg Loss: {total_loss/len(train_loader):.4f}")


torch.save(model.state_dict(), "weights.pth")
