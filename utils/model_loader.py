"""
utils.model_loader
PyTorch-only model loader for Hybrid CNN-Transformer Alzheimer Model
"""

import os
import torch
import torch.nn as nn
from torchvision import models
from .constants import CBAM_MODEL_PATH, NUM_CLASSES, CLASS_NAMES


# ================= MODEL ARCHITECTURE =================
class HybridAlzheimerModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # EfficientNet backbone (NO pretrained weights during loading)
        backbone = models.efficientnet_b0(weights=None)
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])

        # Projection
        self.proj = nn.Conv2d(1280, 512, kernel_size=1)

        # ✅ EXACT SAME positional embedding as training
        self.pos_emb = nn.Parameter(torch.randn(1, 49, 512))

        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=8,
            batch_first=True,
            dropout=0.3
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.cnn(x)
        x = self.proj(x)

        x = x.flatten(2).permute(0, 2, 1)

        # Add positional embedding
        x = self.transformer(x + self.pos_emb)

        x = x.mean(dim=1)

        return self.head(x)


# ================= GLOBALS =================
model = None
device = None
_model_loaded = False


# ================= LOAD MODEL =================
def initialize_model(model_path=CBAM_MODEL_PATH):
    """Load trained model weights."""
    global model, device, _model_loaded

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"📦 Loading model from: {model_path}")
    print(f"🖥️ Using device: {device}")

    model = HybridAlzheimerModel(num_classes=NUM_CLASSES).to(device)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model file not found: {model_path}")

    state = torch.load(model_path, map_location=device)

    # Support both formats
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    # ✅ STRICT LOAD (important)
    model.load_state_dict(state, strict=True)

    model.eval()

    _model_loaded = True

    print("✅ Model loaded successfully!")

    return True


def is_model_loaded():
    return _model_loaded and model is not None


# ================= PREDICTION =================
def get_prediction(img_tensor):
    """Run inference on a preprocessed image tensor."""
    if not is_model_loaded():
        raise RuntimeError("Model not loaded")

    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)

    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        outputs = model(img_tensor)

        probs = torch.softmax(outputs, dim=1)[0]

        idx = int(torch.argmax(probs))
        confidence = float(probs[idx])

    return {
        "class": CLASS_NAMES[idx],
        "class_index": idx,
        "confidence": confidence,
        "all_scores": probs.cpu().tolist()
    }
