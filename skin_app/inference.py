"""
inference.py (v2) — Skin lesion classifier inference.

Supports two model pipelines:
  - Dermoscopy: 3-model ensemble (EfficientNet-B0 + ResNet50 + DenseNet121),
    averaged probabilities + temperature scaling + per-class F1 thresholds.
  - Smartphone: single EfficientNet-B0 trained on PAD-UFES-20, with the same
    inference stack.

Each pipeline produces both Grad-CAM and SHAP explanations.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import timm
import cv2

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# ──────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMG_SIZE = 224

# HAM10000 (dermoscopy) class info
HAM_CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
HAM_FULL_NAMES = {
    'akiec': "Actinic keratoses / Bowen's disease",
    'bcc':   'Basal cell carcinoma',
    'bkl':   'Benign keratosis-like lesions',
    'df':    'Dermatofibroma',
    'mel':   'Melanoma',
    'nv':    'Melanocytic nevi (mole)',
    'vasc':  'Vascular lesions',
}
HAM_MALIGNANT = {'akiec', 'bcc', 'mel'}

# PAD-UFES-20 (smartphone) class info
PAD_CLASSES = ['ACK', 'BCC', 'MEL', 'NEV', 'SCC', 'SEK']
PAD_FULL_NAMES = {
    'ACK': 'Actinic keratosis',
    'BCC': 'Basal cell carcinoma',
    'MEL': 'Melanoma',
    'NEV': 'Nevus (mole)',
    'SCC': 'Squamous cell carcinoma',
    'SEK': 'Seborrheic keratosis',
}
PAD_MALIGNANT = {'ACK', 'BCC', 'MEL', 'SCC'}


# ──────────────────────────────────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────────────────────────────────
def dullrazor(img_rgb: np.ndarray) -> np.ndarray:
    """Remove hair from a uint8 RGB image."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    inpainted = cv2.inpaint(img_bgr, mask, 1, cv2.INPAINT_TELEA)
    return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)


def center_crop_pct(img: np.ndarray, pct: float = 0.8) -> np.ndarray:
    h, w = img.shape[:2]
    nh, nw = int(h * pct), int(w * pct)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    return img[y0:y0 + nh, x0:x0 + nw]


def preprocess_image(pil_image: Image.Image, mode: str) -> tuple[np.ndarray, torch.Tensor]:
    """
    Apply DullRazor + (mode-dependent crop) → return (rgb_uint8_at_224, normalized_tensor).
    mode: 'dermoscopy' applies center-crop, 'smartphone' does not.
    """
    img = np.array(pil_image.convert('RGB'))
    img = dullrazor(img)
    if mode == 'dermoscopy':
        img = center_crop_pct(img, 0.8)
    img_pil = Image.fromarray(img).resize((IMG_SIZE, IMG_SIZE))
    rgb_uint8 = np.array(img_pil)
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tensor = tfm(img_pil).unsqueeze(0)
    return rgb_uint8, tensor


# ──────────────────────────────────────────────────────────────────────────
# Inference utilities — calibration + thresholds
# ──────────────────────────────────────────────────────────────────────────
def apply_temperature(logits: torch.Tensor, T: float) -> np.ndarray:
    return F.softmax(logits / T, dim=1).cpu().numpy()


def threshold_predict(probs: np.ndarray, thresholds: dict, classes: list) -> int:
    """Predict class with the largest (prob - threshold) gap if positive, else argmax."""
    t_arr = np.array([thresholds[c] for c in classes])
    gap = probs[0] - t_arr
    return int(gap.argmax()) if gap.max() > 0 else int(probs[0].argmax())


# ──────────────────────────────────────────────────────────────────────────
# Pipeline classes
# ──────────────────────────────────────────────────────────────────────────
class DermoscopyEnsemble:
    """3-model dermoscopy ensemble with calibration + thresholds."""

    def __init__(self, project_dir: Path, device: torch.device | None = None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.classes = HAM_CLASSES
        self.full_names = HAM_FULL_NAMES
        self.malignant = HAM_MALIGNANT
        self.mode = 'dermoscopy'

        # Load all three models
        self.models = {}
        for name, ckpt_file, arch in [
            ('eff_b0',   'best_model_v2_fixed.pth', 'efficientnet_b0'),
            ('resnet50', 'best_resnet50.pth',       'resnet50'),
            ('densenet', 'best_densenet121.pth',    'densenet121'),
        ]:
            ckpt = torch.load(project_dir / ckpt_file, map_location=self.device, weights_only=False)
            m = timm.create_model(arch, pretrained=False, num_classes=len(self.classes)).to(self.device)
            m.load_state_dict(ckpt['model_state_dict'])
            m.eval()
            self.models[name] = m

        # Load ensemble calibration
        import json
        with open(project_dir / 'sprint3c_ensemble_artifacts.json') as f:
            art = json.load(f)
        self.T = art['temperature']
        self.thresholds = art['thresholds_f1']

        # Grad-CAM hooks the EfficientNet-B0 (the most informative single model
        # for the user; the ensemble doesn't have a single "where it looked")
        self.cam = GradCAM(model=self.models['eff_b0'],
                           target_layers=[self.models['eff_b0'].conv_head])

    @torch.no_grad()
    def _ensemble_logits(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        ls = [self.models[k](x) for k in ('eff_b0', 'resnet50', 'densenet')]
        return torch.stack(ls, dim=0).mean(dim=0)

    def predict(self, pil_image: Image.Image) -> dict:
        rgb_uint8, tensor = preprocess_image(pil_image, self.mode)
        logits = self._ensemble_logits(tensor)
        probs = apply_temperature(logits, self.T)
        pred_idx = threshold_predict(probs, self.thresholds, self.classes)
        pred_class = self.classes[pred_idx]

        return {
            'mode': 'dermoscopy',
            'model_description': 'Ensemble (EfficientNet-B0 + ResNet50 + DenseNet121) + temperature scaling + F1 thresholds',
            'pred_class': pred_class,
            'pred_full_name': self.full_names[pred_class],
            'is_malignant': pred_class in self.malignant,
            'confidence': float(probs[0, pred_idx]),
            'probs': {self.classes[i]: float(probs[0, i]) for i in range(len(self.classes))},
            'top3': [
                {'class': self.classes[i],
                 'name': self.full_names[self.classes[i]],
                 'prob': float(probs[0, i])}
                for i in np.argsort(probs[0])[::-1][:3]
            ],
            'input_rgb': rgb_uint8,
            'input_tensor': tensor,
            'pred_idx': pred_idx,
        }

    def gradcam(self, result: dict) -> np.ndarray:
        rgb_float = result['input_rgb'].astype(np.float32) / 255.0
        x = result['input_tensor'].to(self.device)
        grayscale_cam = self.cam(input_tensor=x,
                                 targets=[ClassifierOutputTarget(result['pred_idx'])])[0]
        return show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)


class SmartphoneSingle:
    """Single PAD-UFES-20 EfficientNet-B0 model + calibration + thresholds."""

    def __init__(self, project_dir: Path, device: torch.device | None = None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.classes = PAD_CLASSES
        self.full_names = PAD_FULL_NAMES
        self.malignant = PAD_MALIGNANT
        self.mode = 'smartphone'

        ckpt = torch.load(project_dir / 'best_padufes_b0.pth',
                          map_location=self.device, weights_only=False)
        self.model = timm.create_model('efficientnet_b0', pretrained=False,
                                        num_classes=len(self.classes)).to(self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()

        import json
        with open(project_dir / 'padufes_artifacts.json') as f:
            art = json.load(f)
        self.T = art['temperature']
        self.thresholds = art['thresholds_f1']

        self.cam = GradCAM(model=self.model, target_layers=[self.model.conv_head])

    def predict(self, pil_image: Image.Image) -> dict:
        rgb_uint8, tensor = preprocess_image(pil_image, self.mode)
        with torch.no_grad():
            logits = self.model(tensor.to(self.device))
        probs = apply_temperature(logits, self.T)
        pred_idx = threshold_predict(probs, self.thresholds, self.classes)
        pred_class = self.classes[pred_idx]

        return {
            'mode': 'smartphone',
            'model_description': 'EfficientNet-B0 trained on PAD-UFES-20 + temperature scaling + F1 thresholds',
            'pred_class': pred_class,
            'pred_full_name': self.full_names[pred_class],
            'is_malignant': pred_class in self.malignant,
            'confidence': float(probs[0, pred_idx]),
            'probs': {self.classes[i]: float(probs[0, i]) for i in range(len(self.classes))},
            'top3': [
                {'class': self.classes[i],
                 'name': self.full_names[self.classes[i]],
                 'prob': float(probs[0, i])}
                for i in np.argsort(probs[0])[::-1][:3]
            ],
            'input_rgb': rgb_uint8,
            'input_tensor': tensor,
            'pred_idx': pred_idx,
        }

    def gradcam(self, result: dict) -> np.ndarray:
        rgb_float = result['input_rgb'].astype(np.float32) / 255.0
        x = result['input_tensor'].to(self.device)
        grayscale_cam = self.cam(input_tensor=x,
                                 targets=[ClassifierOutputTarget(result['pred_idx'])])[0]
        return show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)


# ──────────────────────────────────────────────────────────────────────────
# SHAP explainer (works for both pipelines via callable wrapper)
# ──────────────────────────────────────────────────────────────────────────
def shap_explanation(pipeline, result: dict, n_samples: int = 25) -> np.ndarray:
    """
    Compute SHAP attribution heatmap using GradientExplainer.
    Returns an RGB uint8 image showing positive (red) and negative (blue) attribution
    overlaid on the input.

    n_samples: number of background samples for gradient estimation.
    Lower = faster but noisier. 25 is a reasonable speed/quality tradeoff.
    """
    try:
        import shap
    except ImportError:
        raise RuntimeError('SHAP not installed. Run: pip install shap')

    device = pipeline.device
    x = result['input_tensor'].to(device)
    pred_idx = result['pred_idx']

    # Build a single forward function (for ensemble, average of 3 models)
    if isinstance(pipeline, DermoscopyEnsemble):
        target_model = pipeline.models['eff_b0']  # SHAP on the same model as Grad-CAM
    else:
        target_model = pipeline.model

    # Background = the input itself + small noise (zero-baseline equivalent
    # for this architecture often produces uninformative attributions)
    background = x + 0.1 * torch.randn(n_samples, *x.shape[1:], device=device)
    explainer = shap.GradientExplainer(target_model, background)
    shap_values = explainer.shap_values(x)

    # shap_values: list of arrays per class (or single array for newer SHAP)
    if isinstance(shap_values, list):
        sv = shap_values[pred_idx][0]  # (C, H, W)
    else:
        sv = shap_values[0, ..., pred_idx]  # newer SHAP: (B, C, H, W, num_classes)

    # Aggregate channel attribution → (H, W) heatmap
    sv_2d = sv.sum(axis=0) if sv.ndim == 3 else sv
    sv_norm = sv_2d / (np.abs(sv_2d).max() + 1e-9)  # range [-1, 1]

    # Build red(+)/blue(-) overlay
    rgb = result['input_rgb'].astype(np.float32) / 255.0
    overlay = rgb.copy()
    pos = np.clip(sv_norm, 0, 1)
    neg = np.clip(-sv_norm, 0, 1)
    overlay[..., 0] = np.clip(rgb[..., 0] + 0.6 * pos, 0, 1)  # boost red where positive
    overlay[..., 2] = np.clip(rgb[..., 2] + 0.6 * neg, 0, 1)  # boost blue where negative
    return (overlay * 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────────
# Convenience loader
# ──────────────────────────────────────────────────────────────────────────
def load_pipeline(mode: str, project_dir: Path):
    if mode == 'dermoscopy':
        return DermoscopyEnsemble(project_dir)
    elif mode == 'smartphone':
        return SmartphoneSingle(project_dir)
    else:
        raise ValueError(f'Unknown mode: {mode}')
