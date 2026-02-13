# 🧬 AI Image Detector - EfficientNet with FFT Enhancement

A deep learning project for detecting AI-generated images versus real images using EfficientNet-B0 with Fast Fourier Transform (FFT) feature augmentation.

## 📋 Project Overview

This project implements a binary classification model that distinguishes between:
- **Real Images** (authentic photographs)
- **AI-Generated Images** (synthetic images created by generative models)

The model combines:
1. **RGB Branch**: EfficientNet-B0 pre-trained backbone for visual features
2. **FFT Branch**: Fast Fourier Transform analysis for frequency-domain patterns
3. **Fusion Head**: Multi-layer classifier that combines both feature streams

## 🏗️ Architecture

```
Input Image
    ├──> RGB Processing → EfficientNet-B0 Backbone (frozen) → RGB Features
    └──> FFT Processing → Conv Layers → FFT Features
                                ↓
                        Feature Concatenation
                                ↓
                        Fusion Classifier
                                ↓
                        Binary Output (Real/AI)
```

### Key Components:
- **RGB Backbone**: EfficientNet-B0 with pre-trained ImageNet weights
- **FFT Branch**: Custom CNN (Conv2d layers with BatchNorm and ReLU) 
- **Classifier Head**: 3-layer MLP with BatchNorm and Dropout
- **Temperature Scaling**: For probability calibration

## 📊 Training Configuration

| Parameter | Value |
|-----------|-------|
| Device | GPU (CUDA) or CPU |
| Batch Size | 25 |
| Epochs | 30 |
| Learning Rate | 0.0001 |
| Optimizer | Adam |
| Loss Function | BCEWithLogitsLoss |
| Dataset | AI-vs-Real (Hugging Face) |
| Training Samples | 6000 (3000 real + 3000 AI) |

## 🚀 Usage

### Installation
```bash
pip install torch torchvision datasets tqdm streamlit
```

### Training
```bash
python train_hf.py
```
This will:
1. Download and balance the AI-vs-Real dataset
2. Train the model for 30 epochs
3. Save trained weights to `weights.pth`

### Running the App
```bash
streamlit run app.py
```
Upload an image to detect whether it's AI-generated or real.

## ⚠️ Overfitting & 100% Accuracy: Root Cause Analysis

The model achieves near-perfect (100%) training accuracy due to several factors:

### 1. **No Train/Validation/Test Split**
- Training occurs on the **entire 6000-image dataset**
- No separate validation set to monitor generalization
- Model optimizes directly on training data without any holdout set
- **Impact**: Metrics reflect memorization, not true generalization ability

### 2. **FFT Features Are Highly Discriminative**
- AI-generated images have distinct frequency-domain patterns
- GANs and diffusion models leave characteristic artifacts in the FFT
- Real images have different statistical distributions in frequency space
- **Impact**: The task becomes artificially easy; FFT alone might achieve >90% accuracy

### 3. **Small Dataset Relative to Model Capacity**
- EfficientNet-B0: ~5.3 million parameters
- FFT Branch + Classifier: ~1 million additional parameters
- Training on only 6000 images
- **Capacity-to-Data Ratio**: ~1000+ parameters per image
- **Impact**: Model has excess capacity to memorize the training set

### 4. **Frozen RGB Backbone, Trainable Classifier**
- RGB backbone is frozen (pre-trained weights protected)
- Only the classifier head and FFT branch are trainable
- ~1.1M trainable parameters on 6000 samples
- **Impact**: While freezing prevents some overfitting, the trainer head still has capacity to memorize

### 5. **Insufficient Regularization**
- Dropout only in the classifier head (0.3 rate)
- No L1/L2 weight decay visible
- No data augmentation beyond standard normalization
- **Impact**: Model can fit noise and dataset-specific artifacts

### 6. **Possible Distribution Mismatch**
- FFT patterns might be too distinct between real and AI images
- AI generation methods leave statistical "fingerprints"
- Dataset might contain easy-to-distinguish synthetic images
- **Impact**: Classification boundary becomes overly simple

### 7. **No Early Stopping**
- Trains all 30 epochs regardless of validation performance
- No mechanism to stop when overfitting begins
- **Impact**: Model continues to memorize training set

## 🔧 Fixes & Improvements

To address overfitting and achieve better generalization:

### 1. **Implement Proper Data Splitting**
```python
from sklearn.model_selection import train_test_split

# Create train/val/test splits (60/20/20)
train_idx, temp_idx = train_test_split(balanced_indices, test_size=0.4)
val_idx, test_idx = train_test_split(temp_idx, test_size=0.5)
```

### 2. **Add Validation Loop**
```python
# Evaluate on validation set after each epoch
val_accuracy = evaluate(model, val_loader)
if val_accuracy < best_val_accuracy:
    patience_counter += 1
    if patience_counter >= patience_threshold:
        break  # Early stopping
```

### 3. **Increase Regularization**
```python
# Add weight decay to optimizer
optimizer = torch.optim.Adam(
    model.parameters(), 
    lr=0.0001,
    weight_decay=1e-4  # L2 regularization
)

# Increase dropout
nn.Dropout(0.5)  # was 0.3
```

### 4. **Data Augmentation**
```python
image_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

### 5. **Unfreeze RGB Backbone Later**
```python
# Unfreeze after initial training
if epoch > 10:
    for param in model.rgb_backbone.parameters():
        param.requires_grad = True
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)
```

### 6. **Use a Larger, More Diverse Dataset**
- Increase training samples from 6000 to 50,000+
- Include diverse AI generation methods (GANs, diffusion models, etc.)
- Test on out-of-distribution images

## 📈 Expected Real-World Performance

With the current setup:
- **Training Accuracy**: ~100%
- **Validation Accuracy**: Likely 70-85% (actual generalization)
- **Test Accuracy (Out-of-Distribution)**: 50-60% (poor on unseen AI methods)

The gap between training and validation indicates severe overfitting.

## 📦 Files

- `train_hf.py` - Training script with FFT enhancement
- `model.py` - DeepFakeDetector architecture (EfficientNet + FFT)
- `app.py` - Streamlit web interface for inference
- `weights.pth` - Trained model weights (~24 MB)

## 🎯 Recommendations

1. **Validate properly** - Always use separate validation and test sets
2. **Monitor metrics** - Track both training and validation loss
3. **Be skeptical of perfection** - 100% accuracy is usually a red flag
4. **Test generalization** - Evaluate on truly unseen data/sources
5. **Consider ensemble methods** - Combine multiple models for robustness

## 📝 License

This project uses pre-trained EfficientNet-B0 from torchvision and the AI-vs-Real dataset from Hugging Face.
