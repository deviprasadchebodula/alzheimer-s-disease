import os
import uuid
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image

import importlib
from .model_loader import initialize_model, is_model_loaded
from .preprocess import preprocess_image


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, x, class_idx):
        self.model.zero_grad()
        output = self.model(x)

        score = output[:, class_idx]
        score.backward()

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1)
        cam = F.relu(cam)
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        return cam[0].detach().cpu().numpy()


def generate_gradcam(image_path, class_index, alpha=0.5):
    # Ensure the model is initialized and obtain the runtime model from the loader module
    ml = importlib.import_module('utils.model_loader')
    if not is_model_loaded():
        if hasattr(ml, 'initialize_model'):
            ml.initialize_model()

    if not hasattr(ml, 'model') or ml.model is None:
        raise RuntimeError('Model not available for Grad-CAM (ensure initialize_model was called)')

    model = ml.model
    model.eval()

    tensor, original_pil = preprocess_image(image_path)
    tensor = tensor.unsqueeze(0).to(next(model.parameters()).device)

    # ✅ Find a sensible last convolutional layer for Grad-CAM
    if hasattr(model, 'features'):
        try:
            target_layer = model.features[-1]
        except Exception:
            target_layer = None
    elif hasattr(model, 'cnn'):
        target_layer = None
        # find last Conv2d in cnn
        convs = [m for m in model.cnn.modules() if isinstance(m, torch.nn.Conv2d)]
        if len(convs) > 0:
            target_layer = convs[-1]
    else:
        convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
        target_layer = convs[-1] if convs else None

    if target_layer is None:
        raise RuntimeError('Could not find a convolutional layer to attach Grad-CAM hooks')

    gradcam = GradCAM(model, target_layer)
    cam = gradcam.generate(tensor, class_index)

    w, h = original_pil.size
    cam = cv2.resize(cam, (w, h))

    original = np.array(original_pil.convert("RGB"))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(original, 1 - alpha, heatmap, alpha, 0)

    filename = f"gradcam_{uuid.uuid4().hex}.png"
    save_path = os.path.join("static", "uploads", filename)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    Image.fromarray(overlay).save(save_path)

    return save_path, float(cam.mean())
