"""
app.py (v2) — Streamlit web app for skin lesion classification.

New in v2:
  - Toggle between dermoscopy (3-model ensemble) and smartphone (single model)
  - SHAP explanations alongside Grad-CAM
  - In-memory session history with side-by-side comparison

Run:
    streamlit run app.py

Requires the model files in the same folder as app.py (or adjust MODEL_DIR).
"""
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt

from inference import (
    DermoscopyEnsemble, SmartphoneSingle,
    HAM_FULL_NAMES, HAM_MALIGNANT,
    PAD_FULL_NAMES, PAD_MALIGNANT,
    shap_explanation,
)

# ──────────────────────────────────────────────────────────────────────────
# Page setup
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Dermatological Lesion Classifier (v2)',
    page_icon='🔬',
    layout='wide',
    initial_sidebar_state='expanded',
)

MODEL_DIR = Path(__file__).parent

# ──────────────────────────────────────────────────────────────────────────
# Pipeline loaders (cached so we don't reload checkpoints on every interaction)
# ──────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner='Loading dermoscopy ensemble (3 models)...')
def get_dermo_pipeline():
    required = ['best_model_v2_fixed.pth', 'best_resnet50.pth', 'best_densenet121.pth',
                'sprint3c_ensemble_artifacts.json']
    missing = [f for f in required if not (MODEL_DIR / f).exists()]
    if missing:
        st.error(f'Missing dermoscopy model files: {missing}')
        st.stop()
    return DermoscopyEnsemble(MODEL_DIR)


@st.cache_resource(show_spinner='Loading smartphone model...')
def get_smart_pipeline():
    required = ['best_padufes_b0.pth', 'padufes_artifacts.json']
    missing = [f for f in required if not (MODEL_DIR / f).exists()]
    if missing:
        st.error(f'Missing smartphone model files: {missing}')
        st.stop()
    return SmartphoneSingle(MODEL_DIR)


# ──────────────────────────────────────────────────────────────────────────
# Session state for history
# ──────────────────────────────────────────────────────────────────────────
if 'history' not in st.session_state:
    st.session_state.history = []  # list of dicts


# ──────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.title('🔬 Skin Lesion Classifier v2')
        st.caption("Bachelor's Thesis Project")

        st.divider()
        st.subheader('1. Image type')
        mode = st.radio(
            'What kind of image are you uploading?',
            ['dermoscopy', 'smartphone'],
            format_func=lambda x: '🔍 Dermoscopy (close-up, dermatoscope)' if x == 'dermoscopy'
                                  else '📱 Smartphone photo',
            help='Select the source. Dermoscopy = clinical close-up taken through a '
                 'dermatoscope. Smartphone = regular photo of skin from a phone camera. '
                 'The model used is different for each.',
        )

        st.divider()
        st.subheader('Pipeline')
        if mode == 'dermoscopy':
            st.markdown(
                '- **Model:** 3-model ensemble  \n'
                '  EfficientNet-B0 + ResNet50 + DenseNet121\n'
                '- **Trained on:** HAM10000 (10,015 dermoscopic images)\n'
                '- **Classes:** 7 (akiec, bcc, bkl, df, mel, nv, vasc)\n'
                '- **Preprocessing:** DullRazor + center-crop'
            )
        else:
            st.markdown(
                '- **Model:** EfficientNet-B0 (single)\n'
                '- **Trained on:** PAD-UFES-20 (~2,300 smartphone images)\n'
                '- **Classes:** 6 (ACK, BCC, MEL, NEV, SCC, SEK)\n'
                '- **Preprocessing:** DullRazor only'
            )

        st.divider()
        st.subheader('Why two models?')
        st.markdown(
            'Cross-domain experiments showed a **dermoscopy model collapses '
            'to predicting nevus on smartphone photos** (0% melanoma recall). '
            'Smartphone photos require a smartphone-trained model. '
            'See thesis Section 4.5 for details.'
        )

        st.divider()
        st.caption('⚠️ Educational/research tool only. Not a medical device.')

        return mode


# ──────────────────────────────────────────────────────────────────────────
# Disclaimer
# ──────────────────────────────────────────────────────────────────────────
def render_disclaimer():
    st.warning(
        '**⚠️ Medical Disclaimer.** This is a research prototype, not a medical '
        'device. Predictions can be wrong. Consult a dermatologist for any '
        'concerning skin lesion.',
        icon='⚠️',
    )


# ──────────────────────────────────────────────────────────────────────────
# Result rendering
# ──────────────────────────────────────────────────────────────────────────
def render_prediction(result: dict, gradcam_overlay: np.ndarray,
                      shap_overlay: np.ndarray | None,
                      inference_ms: float):
    pred_class = result['pred_class']
    pred_name = result['pred_full_name']
    confidence = result['confidence']
    is_malig = result['is_malignant']

    # Headline
    col_a, col_b = st.columns([2, 1])
    with col_a:
        if is_malig:
            st.error(f'### Predicted: **{pred_name}** ({pred_class})')
            st.markdown('🚨 *Potentially malignant. Consult a dermatologist for evaluation.*')
        else:
            st.success(f'### Predicted: **{pred_name}** ({pred_class})')
            st.markdown('ℹ️ *Generally benign. Any changing lesion should still be reviewed.*')
    with col_b:
        st.metric('Confidence', f'{confidence:.1%}')
        st.metric('Inference time', f'{inference_ms:.0f} ms')

    st.caption(f'Pipeline: *{result["model_description"]}*')

    st.divider()

    # Visualizations: input | Grad-CAM | SHAP (if available)
    n_cols = 3 if shap_overlay is not None else 2
    cols = st.columns(n_cols)
    with cols[0]:
        st.image(result['input_rgb'], caption='Preprocessed input (224×224)',
                 use_container_width=True)
    with cols[1]:
        st.image(gradcam_overlay, caption='Grad-CAM (red = where the model looked)',
                 use_container_width=True)
    if shap_overlay is not None:
        with cols[2]:
            st.image(shap_overlay,
                     caption='SHAP (red = supports prediction, blue = against)',
                     use_container_width=True)

    st.caption(
        '**Reading these.** Grad-CAM shows *spatial attention*: where the model '
        'focused. SHAP shows *feature attribution*: which pixels pushed the '
        'prediction toward the chosen class (red) or against it (blue). They '
        'should generally agree on lesion-centered attention; disagreement may '
        'indicate the model is using non-lesion features.'
    )

    st.divider()

    # Top-3 ranking
    st.subheader('Top-3 predictions')
    full_names = HAM_FULL_NAMES if result['mode'] == 'dermoscopy' else PAD_FULL_NAMES
    malig = HAM_MALIGNANT if result['mode'] == 'dermoscopy' else PAD_MALIGNANT
    top3_df = pd.DataFrame([
        {'Rank': i + 1,
         'Code': p['class'],
         'Diagnosis': p['name'],
         'Probability': p['prob'],
         'Type': '⚠️ malignant' if p['class'] in malig else '✓ benign'}
        for i, p in enumerate(result['top3'])
    ])
    st.dataframe(
        top3_df,
        column_config={
            'Probability': st.column_config.ProgressColumn(
                'Probability', format='%.1f%%', min_value=0, max_value=1)
        },
        hide_index=True,
        use_container_width=True,
    )

    with st.expander('All class probabilities'):
        all_df = pd.DataFrame([
            {'Code': c, 'Diagnosis': full_names[c], 'Probability': p,
             'Type': '⚠️ malignant' if c in malig else '✓ benign'}
            for c, p in sorted(result['probs'].items(), key=lambda x: -x[1])
        ])
        st.dataframe(
            all_df,
            column_config={
                'Probability': st.column_config.ProgressColumn(
                    'Probability', format='%.2f%%', min_value=0, max_value=1)
            },
            hide_index=True,
            use_container_width=True,
        )


# ──────────────────────────────────────────────────────────────────────────
# Session history view
# ──────────────────────────────────────────────────────────────────────────
def render_history():
    if not st.session_state.history:
        st.info('No predictions yet. Upload an image to get started.')
        return

    st.subheader(f'Session history ({len(st.session_state.history)} predictions)')
    cols_per_row = 3
    rows = (len(st.session_state.history) + cols_per_row - 1) // cols_per_row
    for row_i in range(rows):
        cols = st.columns(cols_per_row)
        for col_i in range(cols_per_row):
            idx = row_i * cols_per_row + col_i
            if idx >= len(st.session_state.history):
                break
            entry = st.session_state.history[idx]
            with cols[col_i]:
                with st.container(border=True):
                    st.image(entry['thumbnail'], use_container_width=True)
                    color = '🔴' if entry['is_malignant'] else '🟢'
                    st.markdown(
                        f"**#{idx + 1}** {color} `{entry['pred_class']}` "
                        f"({entry['confidence']:.0%})  \n"
                        f"<span style='font-size: 0.85em'>"
                        f"{entry['mode']} · {entry['filename']}</span>",
                        unsafe_allow_html=True,
                    )

    if st.button('Clear history', use_container_width=False):
        st.session_state.history = []
        st.rerun()


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────
def main():
    mode = render_sidebar()

    st.title('Automated Classification of Dermatological Lesions')
    st.caption("Web application — Bachelor's thesis project (v2)")
    render_disclaimer()

    # Load pipeline for the selected mode
    pipeline = get_dermo_pipeline() if mode == 'dermoscopy' else get_smart_pipeline()

    # Tabs: Predict, History
    tab_predict, tab_history = st.tabs(['🔍 Predict', f'🗂️ History ({len(st.session_state.history)})'])

    with tab_predict:
        st.subheader(f"Upload an image — {mode} mode")
        uploaded = st.file_uploader(
            f"Best results with {'dermoscopic close-up' if mode == 'dermoscopy' else 'smartphone photo'} "
            f"of a single lesion. Supported: JPG, PNG.",
            type=['jpg', 'jpeg', 'png'],
            key=f'uploader_{mode}',
        )

        col_opts1, col_opts2 = st.columns(2)
        with col_opts1:
            run_shap = st.checkbox('Compute SHAP explanation', value=True,
                                   help='Adds 5-15 seconds per image. Disable for faster results.')
        with col_opts2:
            shap_samples = st.slider('SHAP samples', 10, 50, 25,
                                     disabled=not run_shap,
                                     help='More samples = smoother attribution, slower.')

        if uploaded is None:
            st.info('👆 Upload an image to receive a prediction.')
            return

        try:
            image = Image.open(uploaded)
        except Exception as e:
            st.error(f'Could not read uploaded file: {e}')
            return

        st.subheader('Prediction')
        with st.spinner('Running inference...'):
            t0 = time.time()
            result = pipeline.predict(image)
            gradcam = pipeline.gradcam(result)
            inference_ms = (time.time() - t0) * 1000

        shap_overlay = None
        if run_shap:
            with st.spinner(f'Computing SHAP attribution ({shap_samples} samples)...'):
                try:
                    shap_overlay = shap_explanation(pipeline, result, n_samples=shap_samples)
                except Exception as e:
                    st.warning(f'SHAP failed: {e}. Showing Grad-CAM only.')

        render_prediction(result, gradcam, shap_overlay, inference_ms)

        # Add to history
        thumbnail = Image.fromarray(result['input_rgb']).resize((128, 128))
        thumb_buf = io.BytesIO()
        thumbnail.save(thumb_buf, format='PNG')
        st.session_state.history.append({
            'filename': uploaded.name,
            'mode': mode,
            'pred_class': result['pred_class'],
            'pred_name': result['pred_full_name'],
            'confidence': result['confidence'],
            'is_malignant': result['is_malignant'],
            'thumbnail': thumb_buf.getvalue(),
        })

    with tab_history:
        render_history()


if __name__ == '__main__':
    main()
