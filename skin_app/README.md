# Dermatological Lesion Classifier — Web Application

## Project structure

```
skin_app/
├── app.py                  # Streamlit web app
├── inference.py            # Model + Grad-CAM inference module
├── best_model.pth          # Trained model weights (download from Drive)
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml         # UI theme
└── README.md               # This file
```

## Setup

### 1. Install Python 3.10 or 3.11

If you don't have it: https://www.python.org/downloads/

Verify:

```bash
python --version
```

### 2. Download `best_model.pth` from your Google Drive

The trained model weights are at:
`MyDrive/skin_classifier_thesis/best_model.pth`

Download it and place it directly in the `skin_app/` folder
(next to `app.py`). The file is roughly 20 MB.

### 3. Create a virtual environment and install dependencies

**Windows (PowerShell):**

```powershell
cd skin_app
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
cd skin_app
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

This takes ~5 minutes on the first run (PyTorch is large).

### 4. Run the app

```bash
streamlit run app.py
```

A browser tab will open automatically at **http://localhost:8501**.

To stop the app: press `Ctrl+C` in the terminal.

## Using the app

1. Upload a dermoscopic image (JPG/JPEG/PNG)
2. The app shows:
   - The predicted diagnosis (highlighted red if malignant, green if benign)
   - Confidence percentage and inference time
   - Grad-CAM heatmap visualizing what the model focused on
   - Top-3 predictions with probability bars
   - Full per-class probability breakdown (in the expander)

## For testing

You can use any image from your HAM10000 test set. Or download
sample dermoscopic images from public sources like:

- ISIC Archive: https://www.isic-archive.com/

## Methodology summary

- **Architecture:** EfficientNet-B0 (Tan & Le, 2019)
- **Transfer learning:** ImageNet pretraining → 2-phase fine-tuning
  - Phase 1: 5 epochs, frozen backbone, head only (lr=1e-3)
  - Phase 2: 15 epochs, full network, cosine annealing (lr=1e-4 → 0)
- **Optimizer:** Adam
- **Loss:** Weighted cross-entropy (inverse class frequency)
- **Class imbalance:** Weighted Random Sampler + weighted loss
- **Augmentation:** Random crops, flips, rotations, color jitter
- **Explainability:** Grad-CAM on the final 1×1 conv layer (`model.conv_head`)

## Test set performance

- Accuracy: 61.8%
- Balanced accuracy: 72.2%
- Macro AUC: 0.93
- Per-class AUC: vasc 1.00, df 0.99, bcc 0.98, akiec 0.97, nv 0.91, bkl 0.85, mel 0.81

## Disclaimer

This application is a **research and educational prototype**. It is not a
medical device, has not been clinically validated, and must not be used for
self-diagnosis or any clinical decision-making. For any concerns about a
skin lesion, consult a qualified dermatologist.
