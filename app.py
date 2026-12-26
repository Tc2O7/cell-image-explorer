"""
Main Application File: app.py
This file defines the UI and server logic for the Shiny for Python web app.
It serves as the entry point for preprocessing demo and interactive model training.
Do not rename this file unless updated accordingly.
"""

import os
from functools import lru_cache
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import pandas as pd
from shiny import render
from shiny import render as _render_mod
from shiny import App, ui, render, reactive
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np
import tempfile
import time
import shinyswatch
import re
from shutil import copyfile
import keras
import io
import zipfile
BASE_DIR = Path(__file__).resolve().parent
default_mode = "original" if (BASE_DIR / "coursework_assets.zip").exists() or (BASE_DIR / "models").is_dir() else "demo"
DEMO_MODE = os.environ.get("CELL_EXPLORER_MODE", default_mode).lower() != "original"
ASSET_DIR = BASE_DIR
if DEMO_MODE:
    assets_tmp = tempfile.TemporaryDirectory(prefix="cell-demo-")
    with zipfile.ZipFile(BASE_DIR / "demo_assets.zip") as z:
        z.extractall(assets_tmp.name)
    ASSET_DIR = Path(assets_tmp.name)
    LABEL_MAP = {0: "Sparse pattern", 1: "Clustered pattern", 2: "Ring pattern"}
else:
    if not (BASE_DIR / "models").is_dir():
        assets_tmp = tempfile.TemporaryDirectory(prefix="cell-coursework-")
        with zipfile.ZipFile(BASE_DIR / "coursework_assets.zip") as z:
            z.extractall(assets_tmp.name)
        ASSET_DIR = Path(assets_tmp.name)
    LABEL_MAP = {0: "Immune Cell", 1: "Invasive Tumour", 2: "DCIS"}

sample_paths = [str(ASSET_DIR / "static" / name) for name in
                ["sample_cell.png", "sample_clustered.png", "sample_ring.png"]
                if (ASSET_DIR / "static" / name).exists()]

@lru_cache(maxsize=10)
def load_project_model(path):
    return keras.models.load_model(path, compile=False, safe_mode=True)

def hog_model_input(img_rgb):
    from skimage.feature import hog
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, hog_vis = hog(img_gray, orientations=12, pixels_per_cell=(12, 12),
                     cells_per_block=(2, 2), block_norm="L2-Hys",
                     visualize=True, feature_vector=False)
    hog_vis = (hog_vis - hog_vis.min()) / (np.ptp(hog_vis) + 1e-8)
    hog_vis = (hog_vis ** 0.7 * 255).astype(np.uint8)
    hog_vis = cv2.dilate(hog_vis, np.ones((3, 3), np.uint8), iterations=1)
    gray_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    hog_rgb = cv2.cvtColor(hog_vis, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(gray_rgb, 0.5, hog_rgb, 1.0, 0).astype(np.float32) / 255.0


# ==== Model Loading ====
try:
    from keras.models import load_model
except ImportError:
    load_model = None

# ==== Global Debug Mode ====
DEBUG_MODE = False

def _debug_(msg: str):
    if DEBUG_MODE:
        print(f"DEBUG: {msg}")

# ==== Image Processing: Pseudo-Segmentation Core ====
def generate_edge_mask_pil(img_pil):
    """
    Applies Otsu's global thresholding and overlays the mask on the original image.
    Input: PIL RGB image
    Output: PIL image with binary segmentation mask overlay
    """
    img_np = np.array(img_pil.convert("RGB"))

    # Rescale to [0-255] if needed
    if img_np.dtype != np.uint8:
        if img_np.max() <= 1.0:
            img_np = (img_np * 255.0).astype(np.uint8)

    img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Prepare mask as float32 [0,1] for multiplication
    mask_norm = (mask / 255.0).astype(np.float32)
    mask_rgb = np.stack([mask_norm]*3, axis=-1)

    overlay = (img_np.astype(np.float32) * mask_rgb).astype(np.uint8)
    return Image.fromarray(overlay)

def _preprocess_normalize_01(img: Image.Image) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    img_normalized = arr / 255.0
    img_display = (img_normalized * 255).astype(np.uint8)
    return Image.fromarray(img_display)

# ==== UI Layout ====
app_ui = ui.page_navbar(
    ui.nav_panel(
        "Introduction",
        ui.tags.div(
            ui.tags.div(
                ui.h2("Welcome to"),
                ui.h2("Cell Image Preprocessing & Classification Explorer"),
                ui.tags.div("Synthetic demo with small CNNs." if DEMO_MODE else "DATA3888 coursework models with a public histology example.", class_="alert alert-info"),
                None if DEMO_MODE else ui.tags.p("Example image: ", ui.tags.a("Mikael Häggström, Wikimedia Commons (CC0)", href="https://commons.wikimedia.org/wiki/File:Histopathology_of_invasive_ductal_carcinoma,_high_magnification.jpg", target="_blank", rel="noopener"), style="font-size: 0.9rem;"),
                ui.tags.div(
                    ui.markdown(
                        "This interactive app demonstrates how various preprocessing techniques affect the performance of deep learning models in cell image classification tasks."
                    ),
                    style="font-size: 1.05rem;"
                ),
                ui.layout_columns(
                    ui.card(
                        ui.card_header("🔬 What is this app?", style="font-size: 1.3rem;"),
                        ui.tags.div(
                            ui.markdown(
                                "It allows users to explore **7 preprocessing methods**, upload or select cell images, and see how different models perform."
                            ),
                            style="font-size: 1.05rem;"
                        ),
                        ui.tags.div(
                            ui.markdown(
                                "Use **saliency maps** and **Grad-CAM** to explore regions that influence the prediction."
                            ),
                            style="font-size: 1.05rem;"
                        )
                    ),
                    ui.card(
                        ui.card_header("⚙️ How does it work?", style="font-size: 1.3rem;"),
                        ui.tags.div(
                            ui.markdown(
                                "Preprocessing comparison is available with side-by-side **visualization**. Models trained on different techniques are provided for inference."
                            ),
                            style="font-size: 1.05rem;"
                        ),
                        ui.tags.div(
                            ui.markdown(
                                "Batch predictions are supported and include **confidence** metrics."
                            ),
                            style="font-size: 1.05rem;"
                        )
                    ),
                    ui.card(
                        ui.card_header("🚀 Explore the App", style="font-size: 1.3rem;"),
                        ui.tags.div(
                            ui.markdown(
                                "Use the navigation bar to:"
                            ),
                            style="font-size: 1.05rem;"
                        ),
                        ui.tags.div(
                            ui.tags.div("Try preprocessing demos,"),
                            ui.tags.div("Upload images and predict,"),
                            ui.tags.div("Visualize explainability results"),
                            style="margin-top: 0.5rem; margin-bottom: 0.5rem;"
                        ),
                        ui.tags.div(
                            ui.markdown(
                                "**Get started by clicking the 'Preprocessing' tab.**"
                            ),
                            style="font-size: 1.05rem;"
                        )
                    ),
                    col_widths=[4, 4, 4]
                ),
                style="max-width: 880px; width: 100%; margin: 0 auto;"
            ),
            style="padding-top: 2rem; padding-bottom: 2rem; padding-left: 2rem; padding-right: 2rem; font-size: 1.15rem;"
        )
    ),
    ui.nav_panel(
        "Preprocessing",
        ui.accordion(
            ui.accordion_panel(
                "About Preprocessing",
                ui.tags.div(
                    ui.tags.ul(
                        ui.tags.li(ui.tags.b("0-1 Normalization: "),
                                   "Rescales image pixel values to range [0, 1]. Useful for models expecting normalized inputs. Image visualization should remain unchanged."),
                        ui.tags.li(ui.tags.b("Z-Score Normalization: "),
                                   "Transforms image values to mean 0 and std 1. Useful for statistical consistency."),
                        ui.tags.li(ui.tags.b("Augmentation: "),
                                   "Generates variations of the image (e.g. rotate, shift, flip) to improve generalization."),
                        ui.tags.li(
                            ui.tags.b("Segmentation: "),
                            ui.tags.span("Highlights edges and structural boundaries. Useful to emphasize important regions. "),
                            ui.tags.b("The result is overlaid back onto the original image.")
                        ),
                        ui.tags.li(
                            ui.tags.b("HOG: "),
                            ui.tags.span("Extracts gradient features to capture texture and shape patterns. "),
                            ui.tags.b("The result is overlaid back onto the original image.")
                        ),
                        ui.tags.li(ui.tags.b("Gaussian: "),
                                   "Applies smoothing blur to remove noise and enhance consistency."),
                        ui.tags.li(ui.tags.b("Enhancement: "),
                                   "Improves contrast using adaptive histogram equalization.")
                    ),
                    ui.markdown("**Upload** a cell image or use the **default** one, then select **up to two** preprocessing techniques above to compare results. You can also **download** the resulting image."),
                ),
                style = "padding: 1rem; border-left: 6px solid #ffc107; border-radius: 6px; background-color: white;"
            ),
            open=True,
            style="margin-bottom: 1rem;"
        ),
        ui.layout_sidebar(
            ui.sidebar(
            ui.tags.div(
                ui.tags.h5("Preprocessing Method", style="font-size: 1.25rem; margin-bottom: 0.4rem;"),
                ui.tags.div(
                    ui.input_checkbox_group(
                        "preprocessing_method",
                        None,
                        choices=[
                            "0-1 Normalization",
                            "Z-Score Normalization",
                            "Augmentation",
                            "Segmentation",
                            "HOG",
                            "Gaussian",
                            "Enhancement"
                        ],
                        selected=["0-1 Normalization"],
                        inline=False
                    ),
                    style="margin-top: 0.7rem;"
                ),
                ui.tags.small("Note: You can apply up to two methods in sequence.", style="color: #666; margin-top: 0.5rem; display: block;"),
                style="font-size: 1.05rem; margin-bottom: 1.2rem;"
            ),
                ui.output_ui("augmentation_selector"),
                style="padding: 1em; font-size: 0.95rem;"
            ),
            ui.div(
                ui.layout_columns(
                    ui.card(
                        ui.card_body(
                            ui.layout_columns(
                                ui.tags.div(
                                    ui.input_file(
                                        "upload_segmentation",
                                        label="Select image file (JPG/PNG)",
                                        accept=["image/png", "image/jpeg"],
                                    ),
                                    class_="d-flex align-items-center"
                                ),
                                ui.tags.div(
                                    ui.tags.div("Don't want to upload?", style="margin-bottom: 0.25em; color: #555;"),
                                    ui.output_ui("use_default_button"),
                                    class_="d-flex flex-column align-items-start"
                                ),
                                ui.tags.div(
                                    ui.tags.small("Want to save the result?",
                                                  style="margin-bottom: 0.25rem; color: #555;"),
                                    ui.download_button(
                                        "download_processed_image",
                                        "Download Image",
                                        class_="btn btn-secondary",
                                    ),
                                    class_="d-flex flex-column align-items-start",
                                    style="border-left: 1px solid #ddd; padding-left: 1rem;"
                                ),
                                col_widths=[4, 4, 4],
                                class_="g-4"
                            )
                        )
                    ),
                    col_widths=[12]
                ),
                ui.layout_columns(
                    ui.card(
                        ui.card_header("Original"),
                        ui.output_image("uploaded_preview")
                    ),
                    ui.output_ui("processed_image_card"),
                    col_widths=[6, 6]
                ),
            )
        )
    ),
    ui.nav_panel(
        "Prediction",
        # --- Accordion "How to use Prediction" ---
        ui.accordion(
            ui.accordion_panel(
                "About Predicting",
                ui.tags.div(
                    ui.layout_columns(
                        ui.card(
                            ui.card_header("Step 1"),
                            ui.markdown("Upload up to **10 images** or use the **default image**."),
                        ),
                        ui.card(
                            ui.card_header("Step 2"),
                            ui.markdown("Select a **model** and click **Predict**."),
                        ),
                        ui.card(
                            ui.card_header("Step 3"),
                            ui.markdown("View the **prediction results** and **confidence scores** on the right.")
                        ),
                        ui.card(
                            ui.card_header("Step 4"),
                            ui.markdown("Select how to display images: Original, Processed, Saliency Map or Grad-CAM.")
                        ),
                        col_widths=[3, 3, 3, 3]
                    ),
                    style="padding: 1rem; border-left: 6px solid #ffc107; border-radius: 6px; background-color: white;"
                )
            ),
            open=True
        ),
        # --- End Accordion ---
        ui.layout_columns(
            ui.card(
                ui.card_header("Upload & Predict"),
                ui.tags.div(
                    ui.tags.div(
                        ui.input_file("infer_images", "Select image file (JPG/PNG)", multiple=True, accept=["image/png", "image/jpeg"]),
                        class_="d-flex align-items-center",
                        style="margin-bottom: 0.7em;"
                    ),
                    ui.tags.small("Note: You can upload up to 10 images", style="color: #888;"),
                    ui.tags.hr(),
                    ui.tags.div(
                        ui.output_ui("use_default_predict_ui"),
                        class_="d-flex flex-column align-items-start"
                    ),
                ),
                ui.tags.h5("Select a model", style="font-size: 1.25rem; margin-bottom: 0.4rem;"),
                ui.input_radio_buttons(
                    "model_choice",
                    "",
                    [
                        "No Preprocessing",
                        "0-1 Normalization",
                        "Z-Score",
                        "Augmented",
                        "Segmented",
                        "HOG",
                        "Gaussian",
                        "Enhanced"
                    ]
                ),
                ui.input_action_button("predict", "Predict", class_="btn btn-primary"),
                ui.tags.small("Each model was trained on images preprocessed with the corresponding method."),
                ui.tags.div("Demo models recognise artificial patterns, not medical conditions." if DEMO_MODE else "Coursework models for research demonstration, not diagnosis.", class_="alert alert-warning mt-2"),
                ui.tags.hr(),
                ui.tags.h5("Display option", style="font-size: 1.25rem; margin-bottom: 0.4rem;"),
                ui.input_radio_buttons("prediction_display_choice", "",
                                       ["Original Image", "Processed", "Saliency Map", "Grad-CAM"]),
                ui.tags.small("Saliency shows input sensitivity. Grad-CAM highlights contributing image regions."),
                ui.tags.hr(),
                ui.download_button("download_predictions", "Download Results", class_="btn btn-secondary"),
                ui.download_button("download_saliency_maps", "Download Maps", class_="btn btn-secondary")

            ),
            ui.tags.div(
                ui.accordion(
                    ui.accordion_panel(
                        "Selected Image(s)",
                        ui.output_ui("prediction_preview_gallery"),
                        style="height: 150px;"
                    ),
                    open=True
                ),
                ui.card(
                    ui.card_header("Prediction Results"),
                    ui.output_ui("prediction_results"),
                    style="flex-grow: 1; overflow-y: auto;"
                ),
                style="display: flex; flex-direction: column; gap: 1rem; height: 100%;"
            ),
            col_widths=[3, 9]
        )
    ),
    title="Shiny - Cell Preprocessing",
    theme=shinyswatch.theme.flatly
)

# ==== Server Logic ====
def server(input, output, session):
    base_dir = ASSET_DIR
    session_tmp = tempfile.TemporaryDirectory(prefix="cell-explorer-")
    session.on_ended(session_tmp.cleanup)
    static_dir = base_dir / "static"

    processed_augmented_images = {}

    predict_selected_paths = reactive.Value(sample_paths.copy())

    model_01norm = None
    # ==== Load 0-1 Normalization Model ====
    try:
        model_01norm_path = base_dir / "models" / "01_Normalisation_CNN.keras"
        _debug_(f"Attempting to load 0-1 Normalization model from: {model_01norm_path}")
        if not model_01norm_path.exists():
            raise FileNotFoundError(f"Model file not found at: {model_01norm_path}")
        if model_01norm_path.stat().st_size == 0:
            raise ValueError(f"Model file is empty: {model_01norm_path}")
        model_01norm = load_project_model(model_01norm_path)
        if model_01norm.input_shape[1:] != (224, 224, 3):
            raise ValueError(f"Unexpected input shape for 0-1 Normalization model: {model_01norm.input_shape}")
        _debug_("model_01norm LOADED successfully after app startup.")
    except FileNotFoundError as e:
        _debug_(f"ERROR LOADING model_01norm - File not found: {e}")
        model_01norm = None
    except Exception as e:
        _debug_(f"ERROR LOADING model_01norm - Other error: {e}")
        model_01norm = None

    def predict_01norm(image_paths):
        _debug_("predict_01norm function CALLED.")
        if model_01norm is None:
            _debug_("predict_01norm: model_01norm IS None at the start of function.")
            return []

        results = []
        for path in image_paths:
            try:
                img_cv = cv2.imread(path)
                if img_cv is None:
                    continue
                img_resized = cv2.resize(img_cv, (224, 224))
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_float = img_rgb.astype(np.float32) / 255.0
                input_tensor = np.expand_dims(img_float, axis=0)
                preds = model_01norm(input_tensor, training=False).numpy()
                label_idx = int(np.argmax(preds, axis=1)[0])
                confidence = float(preds[0][label_idx])
                label_map = LABEL_MAP
                results.append({
                    "path": path,
                    "label": label_map.get(label_idx, f"Class {label_idx}"),
                    "confidence": f"{confidence * 100:.1f}%"
                })
            except Exception as e:
                _debug_(f"Error processing image {path} in predict_01norm: {str(e)}")
                continue

        return results
    model_standardized = None
    model_gaussian_cnn = None
    model_augmented = None
    model_hog = None
    model_zscore = None
    model_baseline = None
    model_enhanced = None
    # ==== Load Segmented Model ====
    try:
        seg_model_path = base_dir / "models" / "CNN_Global_Thresholding_Segmentation.keras"
        _debug_(f"Attempting to load Segmented model from: {seg_model_path}")
        if not seg_model_path.exists():
            raise FileNotFoundError(f"Model file not found at: {seg_model_path}")
        if seg_model_path.stat().st_size == 0:
            raise ValueError(f"Model file is empty: {seg_model_path}")
        model_segmented = load_project_model(seg_model_path)
        if model_segmented.input_shape[1:] != (224, 224, 3):
            raise ValueError(f"Unexpected input shape for Segmented model: {model_segmented.input_shape}")
        _debug_("model_segmented LOADED successfully after app startup.")
    except FileNotFoundError as e:
        _debug_(f"ERROR LOADING model_segmented - File not found: {e}")
        model_segmented = None
    except Exception as e:
        _debug_(f"ERROR LOADING model_segmented - Other error: {e}")
        model_segmented = None
    def predict_segmented(image_paths):
        _debug_("predict_segmented function CALLED.")
        if model_segmented is None:
            _debug_("predict_segmented: model_segmented IS None at the start of function.")
            return []

        results = []
        for path in image_paths:
            try:
                img_cv = cv2.imread(path)
                if img_cv is None:
                    continue
                img_resized = cv2.resize(img_cv, (224, 224))
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                # Use segmentation overlay pipeline:
                img_pil = Image.fromarray(img_rgb)
                img_overlay = generate_edge_mask_pil(img_pil)
                img_np = np.array(img_overlay).astype(np.float32)
                input_tensor = np.expand_dims(img_np, axis=0)  # Shape: (1, 224, 224, 3)

                preds = model_segmented(input_tensor, training=False).numpy()
                label_idx = int(np.argmax(preds, axis=1)[0])
                confidence = float(preds[0][label_idx])

                label_map = LABEL_MAP
                results.append({
                    "path": path,
                    "label": label_map.get(label_idx, f"Class {label_idx}"),
                    "confidence": f"{confidence * 100:.1f}%"
                })
            except Exception as e:
                _debug_(f"Error processing image {path} in predict_segmented: {str(e)}")
                continue

        return results
    # ==== Load Enhancement Model ====
    try:
        enhance_model_path = base_dir / "models" / "cnn_lab_enhancement.keras"
        _debug_(f"Attempting to load Enhancement model from: {enhance_model_path}")
        if not enhance_model_path.exists():
            raise FileNotFoundError(f"Model file not found at: {enhance_model_path}")
        if enhance_model_path.stat().st_size == 0:
            raise ValueError(f"Model file is empty: {enhance_model_path}")
        model_enhanced = load_project_model(enhance_model_path)
        if model_enhanced.input_shape[1:] != (224, 224, 3):
            raise ValueError(f"Unexpected input shape for Enhancement model: {model_enhanced.input_shape}")
        _debug_("model_enhanced LOADED successfully after app startup.")
    except FileNotFoundError as e:
        _debug_(f"ERROR LOADING model_enhanced - File not found: {e}")
        model_enhanced = None
    except Exception as e:
        _debug_(f"ERROR LOADING model_enhanced - Other error: {e}")
        model_enhanced = None

    def predict_enhanced(image_paths):
        _debug_("predict_enhanced function CALLED.")
        if model_enhanced is None:
            _debug_("predict_enhanced: model_enhanced IS None at the start of function.")
            return []

        results = []
        for path in image_paths:
            try:
                img_cv = cv2.imread(path)
                if img_cv is None:
                    continue
                img_resized = cv2.resize(img_cv, (224, 224))
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)
                img_enhanced = _preprocess_enhancement(img_pil)
                img_np = np.array(img_enhanced).astype(np.float32)
                input_tensor = np.expand_dims(img_np, axis=0)

                preds = model_enhanced(input_tensor, training=False).numpy()
                label_idx = int(np.argmax(preds, axis=1)[0])
                confidence = float(preds[0][label_idx])

                label_map = LABEL_MAP
                results.append({
                    "path": path,
                    "label": label_map.get(label_idx, f"Class {label_idx}"),
                    "confidence": f"{confidence * 100:.1f}%"
                })
            except Exception as e:
                _debug_(f"Error processing image {path} in predict_enhanced: {str(e)}")
                continue

        return results
    # Load Baseline Model (No Preprocessing)
    try:
        baseline_model_path = base_dir / "models" / "CNN_Baseline_Filtered_Images.keras"
        _debug_(f"Attempting to load baseline model from: {baseline_model_path}")
        if not baseline_model_path.exists():
            raise FileNotFoundError(f"Model file not found at: {baseline_model_path}")
        if baseline_model_path.stat().st_size == 0:
            raise ValueError(f"Model file is empty: {baseline_model_path}")
        model_baseline = load_project_model(baseline_model_path)
        if model_baseline.input_shape[1:] != (224, 224, 3):
            raise ValueError(f"Unexpected input shape for baseline model: {model_baseline.input_shape}")
        _debug_("model_baseline LOADED successfully after app startup.")
    except FileNotFoundError as e:
        _debug_(f"ERROR LOADING model_baseline - File not found: {e}")
        model_baseline = None
    except Exception as e:
        _debug_(f"ERROR LOADING model_baseline - Other error: {e}")
        model_baseline = None
    def predict_baseline(image_paths):
        _debug_("predict_baseline function CALLED.")
        if model_baseline is None:
            _debug_("predict_baseline: model_baseline IS None at the start of function.")
            return []

        results = []
        for path in image_paths:
            try:
                img_cv = cv2.imread(path)
                if img_cv is None:
                    continue
                img_resized = cv2.resize(img_cv, (224, 224))
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_float = img_rgb.astype(np.float32)
                input_tensor = np.expand_dims(img_float, axis=0)
                preds = model_baseline(input_tensor, training=False).numpy()
                label_idx = int(np.argmax(preds, axis=1)[0])
                confidence = float(preds[0][label_idx])
                label_map = LABEL_MAP
                results.append({
                    "path": path,
                    "label": label_map.get(label_idx, f"Class {label_idx}"),
                    "confidence": f"{confidence * 100:.1f}%"
                })
            except Exception as e:
                _debug_(f"Error processing image {path} in predict_baseline: {str(e)}")
                continue
        return results
    # Load Z-Score Standardization Model
    try:
        z_model_path = base_dir / "models" / "Z_Score_Standardisation_CNN.keras"
        _debug_(f"Attempting to load Z-Score model from: {z_model_path}")
        if not z_model_path.exists():
            raise FileNotFoundError(f"Model file not found at: {z_model_path}")
        if z_model_path.stat().st_size == 0:
            raise ValueError(f"Model file is empty: {z_model_path}")
        model_zscore = load_project_model(z_model_path)
        if model_zscore.input_shape[1:] != (224, 224, 3):
            raise ValueError(f"Unexpected input shape for Z-Score model: {model_zscore.input_shape}")
        _debug_("model_zscore LOADED successfully after app startup.")
    except FileNotFoundError as e:
        _debug_(f"ERROR LOADING model_zscore - File not found: {e}")
        model_zscore = None
    except Exception as e:
        _debug_(f"ERROR LOADING model_zscore - Other error: {e}")
        model_zscore = None
    def predict_zscore(image_paths):
        _debug_("predict_zscore function CALLED.")
        if model_zscore is None:
            _debug_("predict_zscore: model_zscore IS None at the start of function.")
            return []

        results = []
        for path in image_paths:
            try:
                img_cv = cv2.imread(path)
                if img_cv is None:
                    continue
                img_resized = cv2.resize(img_cv, (224, 224))
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

                mean = np.array([71.3317, 71.3317, 71.3317], dtype=np.float32)
                std = np.array([95.55343, 80.38915, 95.55343], dtype=np.float32)

                img_float = img_rgb.astype(np.float32)
                img_standardized = (img_float - mean) / std

                input_tensor = np.expand_dims(img_standardized, axis=0)
                preds = model_zscore(input_tensor, training=False).numpy()
                label_idx = int(np.argmax(preds, axis=1)[0])
                confidence = float(preds[0][label_idx])

                label_map = LABEL_MAP
                results.append({
                    "path": path,
                    "label": label_map.get(label_idx, f"Class {label_idx}"),
                    "confidence": f"{confidence * 100:.1f}%"
                })
            except Exception as e:
                _debug_(f"Error processing image {path} in predict_zscore: {str(e)}")
                continue

        return results
    # Load HOG Model
    if load_model is not None:
        try:
            hog_model_path = base_dir / "models" / "CNN_HOG.keras"
            _debug_(f"Attempting to load HOG model from: {hog_model_path}")
            if not hog_model_path.exists():
                raise FileNotFoundError(f"Model file not found at: {hog_model_path}")
            if hog_model_path.stat().st_size == 0:
                raise ValueError(f"Model file is empty: {hog_model_path}")
            model_hog = load_project_model(hog_model_path)
            if model_hog.input_shape[1:] not in [(224, 224, 3), (224, 224, 1)]:
                raise ValueError(f"Unexpected input shape for HOG model: {model_hog.input_shape}")
            _debug_("model_hog LOADED successfully after app startup.")
        except FileNotFoundError as e:
            _debug_(f"ERROR LOADING model_hog - File not found: {e}")
            model_hog = None
        except Exception as e:
            _debug_(f"ERROR LOADING model_hog - Other error: {e}")
            model_hog = None
    def predict_hog(image_paths):
        _debug_("predict_hog function CALLED.")
        if model_hog is None:
            _debug_("predict_hog: model_hog IS None at the start of function.")
            return []

        results = []
        for path in image_paths:
            try:
                img_cv = cv2.imread(path)
                if img_cv is None:
                    continue
                img_resized = cv2.resize(img_cv, (224, 224))
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                overlay = hog_model_input(img_rgb)
                if model_hog.input_shape[-1] == 1:
                    overlay = overlay[:, :, :1]
                input_tensor = np.expand_dims(overlay, axis=0)
                preds = model_hog(input_tensor, training=False).numpy()
                label_idx = int(np.argmax(preds, axis=1)[0])
                confidence = float(preds[0][label_idx])

                label_map = LABEL_MAP
                results.append({
                    "path": path,
                    "label": label_map.get(label_idx, f"Class {label_idx}"),
                    "confidence": f"{confidence * 100:.1f}%"
                })
            except Exception as e:
                _debug_(f"Error processing image {path} in predict_hog: {str(e)}")
                continue

        return results

    if load_model is not None:
        # Load Standardized Model
        try:
            model_path = base_dir / "models" / "Image_Standardisation_224_CNN.keras"
            _debug_(f"Attempting to load Standardized model from: {model_path}")
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found at: {model_path}")
            if model_path.stat().st_size == 0:
                raise ValueError(f"Model file is empty: {model_path}")
            model_standardized = load_project_model(model_path)
            # Verify model input shape
            if model_standardized.input_shape[1:] != (224, 224, 3):
                raise ValueError(f"Unexpected input shape for Standardized model: {model_standardized.input_shape}")
            _debug_("model_standardized LOADED successfully after app startup.")
        except FileNotFoundError as e:
            # _debug_(f"ERROR LOADING model_standardized - File not found: {e}")
            model_standardized = None
        except Exception as e:
            # _debug_(f"ERROR LOADING model_standardized - Other error: {e}")
            model_standardized = None

        # Load Gaussian Model
        try:
            gaussian_model_path = base_dir / "models" / "new_gaus.keras"
            _debug_(f"Attempting to load Gaussian model from: {gaussian_model_path}")
            if not gaussian_model_path.exists():
                raise FileNotFoundError(f"Model file not found at: {gaussian_model_path}")
            if gaussian_model_path.stat().st_size == 0:
                raise ValueError(f"Model file is empty: {gaussian_model_path}")
            model_gaussian_cnn = load_project_model(gaussian_model_path)
            # Verify model input shape
            print(model_gaussian_cnn.input_shape)
            _debug_("model_gaussian_cnn LOADED successfully after app startup")
        except FileNotFoundError as e:
            _debug_(f"ERROR LOADING model_gaussian_cnn - File not found: {e}")
            model_gaussian_cnn = None
        except Exception as e:
            _debug_(f"ERROR LOADING model_gaussian_cnn - Other error: {e}")
            model_gaussian_cnn = None

        # Load Augmented Model
        try:
            model_aug_path = base_dir / "models" / "Image_Augmentation_CNN.keras"
            _debug_(f"Attempting to load Augmented model from: {model_aug_path}")
            if not model_aug_path.exists():
                raise FileNotFoundError(f"Model file not found at: {model_aug_path}")
            if model_aug_path.stat().st_size == 0:
                raise ValueError(f"Model file is empty: {model_aug_path}")
            model_augmented = load_project_model(model_aug_path)
            if model_augmented.input_shape[1:] != (224, 224, 3):
                raise ValueError(f"Unexpected input shape for Augmented model: {model_augmented.input_shape}")
            _debug_("model_augmented LOADED successfully after app startup.")
        except FileNotFoundError as e:
            _debug_(f"ERROR LOADING model_augmented - File not found: {e}")
            model_augmented = None
        except Exception as e:
            _debug_(f"ERROR LOADING model_augmented - Other error: {e}")
            model_augmented = None

    if model_standardized is None:
        _debug_("model_standardized IS None after app startup (either failed to load or load_model was None).")
    if model_gaussian_cnn is None:
        _debug_("model_gaussian_cnn IS None after app startup (either failed to load or load_model was None).")

    def predict_augmented(image_paths):
        _debug_("predict_augmented function CALLED.")
        if model_augmented is None:
            _debug_("predict_augmented: model_augmented IS None at the start of function.")
            return []

        results = []
        for path in image_paths:
            try:
                img_cv = cv2.imread(path)
                if img_cv is None:
                    continue
                img_resized = cv2.resize(img_cv, (224, 224))
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_float = img_rgb.astype(np.float32)
                input_tensor = np.expand_dims(img_float, axis=0)

                preds = model_augmented(input_tensor, training=False).numpy()
                label_idx = int(np.argmax(preds, axis=1)[0])
                confidence = float(preds[0][label_idx])

                label_map = LABEL_MAP
                results.append({
                    "path": path,
                    "label": label_map.get(label_idx, f"Class {label_idx}"),
                    "confidence": f"{confidence * 100:.1f}%"
                })
            except Exception as e:
                _debug_(f"Error processing image {path}: {str(e)}")
                continue

        return results

    def predict_standardized(image_paths):
        _debug_("predict_standardized function CALLED.")
        if model_standardized is None:
            _debug_("predict_standardized: model_standardized IS None at the start of function.")
            return []

        # Load training statistics
        try:
            train_stats_path = base_dir / "models" / "train_stats.npy"
            _debug_(f"Attempting to load training statistics from: {train_stats_path}")
            if not train_stats_path.exists():
                raise FileNotFoundError(f"Training statistics file not found at: {train_stats_path}")
            train_stats = np.load(train_stats_path, allow_pickle=True).item()
            train_mean = train_stats['mean']  # Shape: (3,) for RGB channels
            train_std = train_stats['std']	# Shape: (3,) for RGB channels
            _debug_(f"Successfully loaded train_stats.npy. Mean: {train_mean}, Std: {train_std}")
        except FileNotFoundError as e:
            _debug_("train_stats.npy not found: {e}")
            _debug_("Using fallback values. Path checked: {base_dir / 'models' / 'train_stats.npy'}")
            train_mean = np.array([123.68, 116.779, 103.939], dtype=np.float32)  # Example values
            train_std = np.array([58.393, 57.12, 57.375], dtype=np.float32)  	# Example values
        except Exception as e:
            _debug_(f"Error loading train_stats.npy: {e}")
            train_mean = np.array([123.68, 116.779, 103.939], dtype=np.float32)
            train_std = np.array([58.393, 57.12, 57.375], dtype=np.float32)

        results = []
        for path in image_paths:
            # Read and preprocess image
            img_cv = cv2.imread(path)
            if img_cv is None:
                continue

            # Resize to model's expected input size
            img_resized = cv2.resize(img_cv, (224, 224))

            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

            # Convert to float32 and standardize using training statistics
            # Note: train_mean and train_std should be calculated on 0-255 range images
            img_float = img_rgb.astype(np.float32)
            img_standardized = (img_float - train_mean) / train_std

            # Add batch dimension and predict
            input_tensor = np.expand_dims(img_standardized, axis=0)

            try:
                # Make prediction
                preds = model_standardized(input_tensor, training=False).numpy()
                label_idx = int(np.argmax(preds, axis=1)[0])
                confidence = float(preds[0][label_idx])

                label_map = LABEL_MAP
                results.append({
                    "path": path,
                    "label": label_map.get(label_idx, f"Class {label_idx}"),
                    "confidence": f"{confidence * 100:.1f}%"
                })
            except Exception as e:
                print(f"Prediction error for {path}: {str(e)}")
                continue

        return results

    def generate_saliency_map(path, method=None):
        """
        Generate a real saliency map using gradient-based method for a Sequential CNN model.
        """
        try:
            # Only import tensorflow once at module level, not here
            from PIL import Image
            import numpy as np
            import cv2
            from pathlib import Path
            import tempfile
            import tensorflow as tf

            img_bgr = cv2.imread(path)
            if img_bgr is None:
                return None

            img_resized = cv2.resize(img_bgr, (224, 224))

            # Determine model based on selected input
            model_choice = input.model_choice()
            if model_choice == "Augmented":
                model = model_augmented
                if model is None:
                    return None
                # For augmented model: RGB image without normalization
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_float = img_rgb.astype(np.float32)
                input_tensor = tf.convert_to_tensor(np.expand_dims(img_float, axis=0))
            elif model_choice == "Z-Score":
                model = model_zscore
                if model is None:
                    return None
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                mean = np.array([71.3317, 71.3317, 71.3317], dtype=np.float32)
                std = np.array([95.55343, 80.38915, 95.55343], dtype=np.float32)
                img_float = img_rgb.astype(np.float32)
                img_standardized = (img_float - mean) / std
                input_tensor = tf.convert_to_tensor(np.expand_dims(img_standardized, axis=0))
            elif model_choice == "No Preprocessing":
                model = model_baseline
                if model is None:
                    return None
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_float = img_rgb.astype(np.float32)
                input_tensor = tf.convert_to_tensor(np.expand_dims(img_float, axis=0))
            elif model_choice == "Enhanced":
                model = model_enhanced
                if model is None:
                    return None
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)
                img_enhanced = _preprocess_enhancement(img_pil)
                img_np = np.array(img_enhanced).astype(np.float32)
                input_tensor = tf.convert_to_tensor(np.expand_dims(img_np, axis=0))
            elif model_choice == "Segmented":
                model = model_segmented
                if model is None:
                    return None
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)
                img_overlay = generate_edge_mask_pil(img_pil)
                img_np = np.array(img_overlay).astype(np.float32)
                input_tensor = tf.convert_to_tensor(np.expand_dims(img_np, axis=0))
            elif model_choice == "HOG":
                model = model_hog
                if model is None:
                    return None
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                overlay = hog_model_input(img_rgb)
                if model_hog.input_shape[-1] == 1:
                    overlay = overlay[:, :, :1]
                input_tensor = tf.convert_to_tensor(np.expand_dims(overlay, axis=0))
            elif model_choice == "0-1 Normalization":
                model = model_01norm
                if model is None:
                    return None
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_float = img_rgb.astype(np.float32) / 255.0
                input_tensor = tf.convert_to_tensor(np.expand_dims(img_float, axis=0))
            else:
                model = model_gaussian_cnn
                if model is None:
                    return None
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_blurred = cv2.GaussianBlur(img_rgb, (5, 5), sigmaX=1.0, sigmaY=1.0)
                img_float = img_blurred.astype(np.float32) / 255.0
                input_tensor = tf.convert_to_tensor(np.expand_dims(img_float, axis=0))

            if method is None:
                method = input.prediction_display_choice()
            preds = model(input_tensor, training=False)
            class_idx = int(tf.argmax(preds[0]))

            if method == "Grad-CAM":
                # Use the last convolutional layer and the pre-softmax score.
                conv = [layer for layer in model.layers
                        if isinstance(layer, keras.layers.Conv2D)][-1]
                final_layer = model.layers[-1]
                grad_model = keras.Model(model.inputs,
                                         [conv.output, model.layers[-2].output])
                with tf.GradientTape() as tape:
                    feature, embedding = grad_model(input_tensor, training=False)
                    scores = tf.matmul(embedding, final_layer.kernel) + final_layer.bias
                    score = scores[0, class_idx]
                grads = tape.gradient(score, feature)
                if grads is None:
                    return None
                weights = tf.reduce_mean(grads, axis=(0, 1, 2))
                cam = tf.nn.relu(tf.reduce_sum(feature[0] * weights, axis=-1)).numpy()
                # Keep unaffected areas visible rather than colouring the entire image.
                if cam.max() > 0:
                    cam = np.clip(cam / max(np.percentile(cam, 99), 1e-12), 0, 1)
                cam = cv2.resize(cam, (224, 224))
                heat = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_INFERNO)
                heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
                alpha = (0.65 * cam)[:, :, None]
                overlay = (img_rgb * (1 - alpha) + heat * alpha).astype(np.uint8)
                temp_path = Path(session_tmp.name) / f"gradcam_{Path(path).stem}.png"
                Image.fromarray(overlay).save(temp_path)
                return str(temp_path)

            with tf.GradientTape() as tape:
                tape.watch(input_tensor)
                preds = model(input_tensor, training=False)
                loss = preds[:, class_idx]

            grads = tape.gradient(loss, input_tensor)
            if grads is None:
                return None
            grads = tf.reduce_mean(grads, axis=-1)[0].numpy()

            # Normalize and convert to heatmap
            grads = np.maximum(grads, 0)
            grads /= (grads.max() + 1e-8)
            heatmap = np.uint8(255 * grads)
            heatmap = cv2.resize(heatmap, (224, 224))
            # Enhance heatmap visibility
            # Step 1: Resize if needed (already done), then convert to grayscale
            heatmap_gray = heatmap.copy()
            # Step 2: Expand attention areas using dilation
            kernel = np.ones((3, 3), np.uint8)
            heatmap_dilated = cv2.dilate(heatmap_gray, kernel, iterations=1)
            # Step 3: Apply JET color map again for better visibility
            heatmap = cv2.applyColorMap(heatmap_dilated, cv2.COLORMAP_JET)
            # Step 4: Intensify color (increase contrast)
            heatmap = cv2.convertScaleAbs(heatmap, alpha=1.5, beta=0)

            # Use correct background for overlay
            img_vis = img_rgb
            overlay = cv2.addWeighted(img_vis, 0.6, cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB), 0.5, 0)

            result_img = Image.fromarray(overlay)
            temp_path = Path(session_tmp.name) / f"saliency_map_{Path(path).stem}.png"
            result_img.save(temp_path)
            return str(temp_path)

        except Exception as e:
            _debug_(f"generate_saliency_map failed: {e}")
            return None

    @output
    @render.data_frame
    def softmax_display():
        if input.predict() == 0:
            return pd.DataFrame()
        paths = predict_selected_paths.get()
        if model_standardized is None or not paths:
            return pd.DataFrame({"Info": ["Model not loaded or no images."]})

        table_rows = []
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                continue
            img_resized = cv2.resize(img, (224, 224)).astype(np.float32)
            input_tensor = np.expand_dims(img_resized, axis=0)
            preds = model_standardized.predict(input_tensor)[0]
            if len(preds) != 3 or np.isnan(preds).any():
                continue
            row = {
                "Filename": str(Path(path).name),
                "Immune Cell (0)": float(preds[0]) * 100,
                "Invasive Tumour (1)": float(preds[1]) * 100,
                "DCIS (2)": float(preds[2]) * 100
            }
            table_rows.append(row)
        return pd.DataFrame(table_rows)

    use_default_seg = reactive.Value(bool(sample_paths))

    @reactive.Effect
    def _observe_load_default_seg():
        if input.load_default_seg() is not None and input.load_default_seg() > 0:
            use_default_seg.set(True)

    @reactive.Effect
    def _observe_file_upload_resets_default():
        fileinfo = input.upload_segmentation()
        if fileinfo is not None and len(fileinfo) > 0:
            use_default_seg.set(False)


    def process_uploaded_image(path: str) -> str:
        with Image.open(path) as img:
            img = img.convert("RGB").resize((224, 224))
            img_np = np.array(img)
            h, w = img_np.shape[:2]
            def add_watermark(cv_img, text):
                pil_img = Image.fromarray(cv_img)
                draw = ImageDraw.Draw(pil_img)
                font_size = int(min(w, h) * 0.08)
                try:
                    font = ImageFont.truetype("arial.ttf", font_size)
                except:
                    font = ImageFont.load_default()
                bbox = draw.textbbox((0, 0), text, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
                position = ((w - text_w) // 2, (h - text_h) // 2)
                draw.text(position, text, fill=(255, 0, 0), font=font)
                return np.array(pil_img)
            # ---- Augmentation: Rotation ----
            center = (w // 2, h // 2)
            M_rot = cv2.getRotationMatrix2D(center, 20, 1.0)
            rotated = cv2.warpAffine(img_np, M_rot, (w, h), borderMode=cv2.BORDER_REPLICATE)
            rotated = add_watermark(rotated, "Rotation (20°)")
            rotated_pil = Image.fromarray(rotated)
            processed_path = Path(session_tmp.name) / "processed_aug_Rotation_20deg.png"
            rotated_pil.save(processed_path)
            processed_augmented_images["Rotation (20°)"] = str(processed_path)
            # ---- Augmentation: Width Shift ----
            tx = 0.1 * w
            M_wshift = np.float32([[1, 0, tx], [0, 1, 0]])
            wshifted = cv2.warpAffine(img_np, M_wshift, (w, h), borderMode=cv2.BORDER_REPLICATE)
            wshifted = add_watermark(wshifted, "Width Shift (10%)")
            wshifted_pil = Image.fromarray(wshifted)
            processed_path = Path(session_tmp.name) / "processed_aug_Width_Shift_10pct.png"
            wshifted_pil.save(processed_path)
            processed_augmented_images["Width Shift (10%)"] = str(processed_path)
            # ---- Augmentation: Height Shift ----
            ty = 0.1 * h
            M_hshift = np.float32([[1, 0, 0], [0, 1, ty]])
            hshifted = cv2.warpAffine(img_np, M_hshift, (w, h), borderMode=cv2.BORDER_REPLICATE)
            hshifted = add_watermark(hshifted, "Height Shift (10%)")
            hshifted_pil = Image.fromarray(hshifted)
            processed_path = Path(session_tmp.name) / "processed_aug_Height_Shift_10pct.png"
            hshifted_pil.save(processed_path)
            processed_augmented_images["Height Shift (10%)"] = str(processed_path)
            # ---- Augmentation: Shear ----
            shear_factor = 0.1
            M_shear = np.float32([[1, shear_factor, 0], [0, 1, 0]])
            sheared = cv2.warpAffine(img_np, M_shear, (w, h), borderMode=cv2.BORDER_REPLICATE)
            sheared = add_watermark(sheared, "Shear")
            sheared_pil = Image.fromarray(sheared)
            processed_path = Path(session_tmp.name) / "processed_aug_Shear.png"
            sheared_pil.save(processed_path)
            processed_augmented_images["Shear"] = str(processed_path)
            # ---- Augmentation: Zoom ----
            zoom_factor = 1.1
            zoomed = cv2.resize(img_np, None, fx=zoom_factor, fy=zoom_factor, interpolation=cv2.INTER_LINEAR)
            zh, zw = zoomed.shape[:2]
            start_x = (zw - w) // 2
            start_y = (zh - h) // 2
            zoomed_cropped = zoomed[start_y:start_y+h, start_x:start_x+w]
            zoomed_cropped = add_watermark(zoomed_cropped, "Zoom")
            zoomed_pil = Image.fromarray(zoomed_cropped)
            processed_path = Path(session_tmp.name) / "processed_aug_Zoom.png"
            zoomed_pil.save(processed_path)
            processed_augmented_images["Zoom"] = str(processed_path)
            # ---- Augmentation: Horizontal Flip ----
            flipped = cv2.flip(img_np, 1)
            flipped = add_watermark(flipped, "Horizontal Flip")
            flipped_pil = Image.fromarray(flipped)
            processed_path = Path(session_tmp.name) / "processed_aug_Horizontal_Flip.png"
            flipped_pil.save(processed_path)
            processed_augmented_images["Horizontal Flip"] = str(processed_path)
        return path

    @reactive.Calc
    def uploaded_image_segmentation():
        fileinfo = input.upload_segmentation()
        if use_default_seg() and (fileinfo is None or fileinfo == []):
            default_path = base_dir / "static" / "sample_cell.png"
            return process_uploaded_image(str(default_path)) if default_path.exists() else None
        elif fileinfo is not None and len(fileinfo) > 0:
            path = fileinfo[0]["datapath"]
            try:
                return process_uploaded_image(path)
            except (OSError, ValueError):
                return None
        else:
            return None

    def get_infer_image_paths():
        files = input.infer_images()
        if use_default_predict.get() or not files or len(files) == 0:
            default_path = base_dir / "static" / "sample_cell.png"
            return [str(default_path)]
        return [f["datapath"] for f in files[:10]]
    use_default_predict = reactive.Value(False)

    @reactive.Effect
    def _observe_use_default_predict_button():
        if input.use_default_predict_button() is not None and input.use_default_predict_button() > 0:
            use_default_predict.set(True)
            predict_selected_paths.set(sample_paths.copy())

    @reactive.Effect
    def _observe_infer_file_upload_resets_default():
        fileinfo = input.infer_images()
        if fileinfo is not None and len(fileinfo) > 0:
            use_default_predict.set(False)
            limited_files = fileinfo[:10]
            predict_selected_paths.set([f["datapath"] for f in limited_files])

    @output
    @render.image
    def uploaded_preview():
        path = uploaded_image_segmentation()
        if path is None:
            return None
        return {
            "src": path,
            "width": "400px",
            "style": "display: block; margin-left: auto; margin-right: auto; border-radius:8px; box-shadow:0 2px 8px #ddd;"
        }

    @output
    @render.ui
    def augmentation_selector():
        methods = input.preprocessing_method()
        if isinstance(methods, str):
            methods = [methods]
        if "Augmentation" in methods:
            return ui.tags.div(
                ui.tags.h5("Augmentation Type", style="font-size: 1.25rem; margin-bottom: 0.4rem;"),
                ui.tags.div(
                    ui.input_radio_buttons(
                        "aug_method",
                        None,
                        choices=[
                            "Rotation (20°)",
                            "Width Shift (10%)",
                            "Height Shift (10%)",
                            "Shear",
                            "Zoom",
                            "Horizontal Flip"
                        ],
                        selected="Rotation (20°)",
                        inline=False
                    ),
                    style="margin-top: 0.7rem;"
                ),
                style="font-size: 1.05rem; margin-bottom: 1.2rem;"
            )
        return None

    # === Preprocessing Pipeline Helper ===
    from typing import List
    def apply_preprocessing_pipeline(img: Image.Image, methods: List[str]) -> Image.Image:
        """
        Sequentially apply preprocessing methods (by name) to a PIL image.
        Supported: 0-1 Normalization, Z-Score Normalization, Augmentation, Segmentation, HOG, Gaussian, Enhancement
        """
        img = img.convert("RGB").resize((224, 224))
        for m in methods:
            if m == "0-1 Normalization":
                img = _preprocess_normalize_01(img)
            elif m == "Z-Score Normalization":
                img = _preprocess_standardization(img)
            elif m == "Augmentation":
                # Use selected augmentation type
                aug_key = input.aug_method()
                img = _preprocess_augmentation(img, aug_key)
            elif m == "Segmentation":
                img = generate_edge_mask_pil(img)
            elif m == "HOG":
                img = _preprocess_hog(img)
            elif m == "Gaussian":
                img = _preprocess_gaussian(img)
            elif m == "Enhancement":
                img = _preprocess_enhancement(img)
        return img

    # --- Modular base preprocessors for single ops (for pipeline use) ---
    def _preprocess_standardization(img: Image.Image) -> Image.Image:
        arr = np.array(img).astype(np.float32)
        # Fixed training mean and std
        mean = np.array([71.3317, 71.3317, 71.3317], dtype=np.float32)
        std = np.array([95.55343, 80.38915, 95.55343], dtype=np.float32)
        img_standardized = (arr - mean) / std

        # Rescale to [0, 1]
        img_min, img_max = img_standardized.min(), img_standardized.max()
        img_rescaled = (img_standardized - img_min) / (img_max - img_min + 1e-8)

        # Convert to uint8 for display
        img_display = (img_rescaled * 255).astype(np.uint8)
        return Image.fromarray(img_display)

    def _preprocess_augmentation(img: Image.Image, aug_key: str) -> Image.Image:
        arr = np.array(img)
        h, w = arr.shape[:2]
        if aug_key == "Rotation (20°)":
            center = (w // 2, h // 2)
            M_rot = cv2.getRotationMatrix2D(center, 20, 1.0)
            rotated = cv2.warpAffine(arr, M_rot, (w, h), borderMode=cv2.BORDER_REPLICATE)
            return Image.fromarray(rotated)
        elif aug_key == "Width Shift (10%)":
            tx = 0.1 * w
            M_wshift = np.float32([[1, 0, tx], [0, 1, 0]])
            wshifted = cv2.warpAffine(arr, M_wshift, (w, h), borderMode=cv2.BORDER_REPLICATE)
            return Image.fromarray(wshifted)
        elif aug_key == "Height Shift (10%)":
            ty = 0.1 * h
            M_hshift = np.float32([[1, 0, 0], [0, 1, ty]])
            hshifted = cv2.warpAffine(arr, M_hshift, (w, h), borderMode=cv2.BORDER_REPLICATE)
            return Image.fromarray(hshifted)
        elif aug_key == "Shear":
            shear_factor = 0.1
            M_shear = np.float32([[1, shear_factor, 0], [0, 1, 0]])
            sheared = cv2.warpAffine(arr, M_shear, (w, h), borderMode=cv2.BORDER_REPLICATE)
            return Image.fromarray(sheared)
        elif aug_key == "Zoom":
            zoom_factor = 1.1
            zoomed = cv2.resize(arr, None, fx=zoom_factor, fy=zoom_factor, interpolation=cv2.INTER_LINEAR)
            zh, zw = zoomed.shape[:2]
            start_x = (zw - w) // 2
            start_y = (zh - h) // 2
            zoomed_cropped = zoomed[start_y:start_y+h, start_x:start_x+w]
            return Image.fromarray(zoomed_cropped)
        elif aug_key == "Horizontal Flip":
            flipped = cv2.flip(arr, 1)
            return Image.fromarray(flipped)
        else:
            return img

    def _preprocess_hog(img: Image.Image) -> Image.Image:
        img_np = np.array(img).astype(np.uint8)
        # Ensure input has 3 channels before converting to grayscale
        if img_np.ndim == 2:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
        elif img_np.shape[2] == 1:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
        from skimage.feature import hog
        from skimage import color
        gray = color.rgb2gray(img_np)
        # Reference HOG parameters:
        # orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), block_norm='L2-Hys', visualize=True, feature_vector=False
        _, hog_image = hog(
            gray,
            orientations=12,
            pixels_per_cell=(12, 12),
            cells_per_block=(2, 2),
            block_norm='L2-Hys',
            visualize=True,
            feature_vector=False
        )
        hog_rescaled = (255 * (hog_image - hog_image.min()) / (hog_image.max() - hog_image.min() + 1e-8) * 2.5).clip(0, 255).astype(np.uint8)
        hog_colored = np.zeros_like(img_np)
        hog_colored[..., 0] = hog_rescaled
        hog_colored[..., 1] = 0
        hog_colored[..., 2] = 0
        img_np = (img_np.astype(np.float32) * 0.6).astype(np.uint8)
        alpha = 1.0
        overlay = cv2.addWeighted(img_np.astype(np.uint8), 0.6, hog_colored, alpha, 0)
        gray_overlay = cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        return Image.fromarray(gray_overlay)

    def _preprocess_gaussian(img: Image.Image) -> Image.Image:
        img_np = np.array(img).astype(np.uint8)

        # Ensure input is RGB
        if len(img_np.shape) == 2 or img_np.shape[2] == 1:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)

        blurred = cv2.GaussianBlur(img_np, (5, 5), sigmaX=1.0, sigmaY=1.0)
        return Image.fromarray(blurred.astype(np.uint8))

    def _preprocess_enhancement(img: Image.Image) -> Image.Image:
        img_np = np.array(img.convert("RGB")).astype(np.uint8)
        if not DEMO_MODE:
            # The report uses CLAHE on LAB luminance for the trained CNN.
            img_lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])
            return Image.fromarray(cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB))


        # Handle grayscale input: convert to RGB so YUV enhancement can be applied
        if len(img_np.shape) == 2 or (len(img_np.shape) == 3 and img_np.shape[2] == 1):
            # Convert grayscale to RGB to apply YUV-based enhancement
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)

        img_yuv = cv2.cvtColor(img_np, cv2.COLOR_RGB2YUV)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_yuv[:, :, 0] = clahe.apply(img_yuv[:, :, 0])
        img_output = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        return Image.fromarray(img_output.astype(np.uint8))

    @output
    @render.ui
    def processed_image_card():
        methods = input.preprocessing_method()
        if isinstance(methods, str):
            methods = [methods]
        if not methods:
            return None
        methods = methods[:2]
        if len(methods) == 1:
            header = f"Post-{methods[0]}"
        else:
            header = f"Post-{methods[0]} + {methods[1]}"
        return ui.card(
            ui.card_header(header),
            ui.output_image("processed_combined"),
        )

    @output
    @render.image
    def processed_combined():
        methods = input.preprocessing_method()
        if isinstance(methods, str):
            methods = [methods]
        if not methods:
            return None
        methods = methods[:2]
        path = uploaded_image_segmentation()
        if path is None:
            return None
        try:
            with Image.open(path) as img:
                img = apply_preprocessing_pipeline(img, methods)
                temp_path = Path(session_tmp.name) / "processed_combined.png"
                img.save(temp_path)
                return {
                    "src": str(temp_path),
                    "width": "400px",
                    "style": "display: block; margin-left: auto; margin-right: auto; border-radius:8px; box-shadow:0 2px 8px #ddd;"
                }
        except Exception as e:
            _debug_(f"Error in processed_combined: {e}")
            return None
    # --- Validation: Limit to max 2 preprocessing methods ---
    @reactive.Effect
    def _limit_preprocessing_methods():
        # Only run in Preprocessing tab
        methods = input.preprocessing_method()
        if isinstance(methods, str):
            methods = [methods]
        if methods and len(methods) > 2:
            # Keep only the first two selected
            ui.update_checkbox_group("preprocessing_method", selected=methods[:2], session=session)



    @reactive.Calc
    def current_predictions():
        if not input.predict():
            return []
        paths = predict_selected_paths.get()
        predictors = {
            "Gaussian": predict_gaussian_cnn,
            "Augmented": predict_augmented,
            "HOG": predict_hog,
            "Z-Score": predict_zscore,
            "No Preprocessing": predict_baseline,
            "Enhanced": predict_enhanced,
            "Segmented": predict_segmented,
            "0-1 Normalization": predict_01norm
        }
        if not paths:
            return []
        return predictors[input.model_choice()](paths)

    @output
    @render.ui
    def prediction_results():
        if not input.predict():
            return ui.tags.p("Choose a model and click Predict.")
        if not predict_selected_paths.get():
            return ui.tags.div("No images selected.", style="color: orange;")
        preds = current_predictions()
        _debug_(f"Predictions received: {preds}")

        if not preds:
            _debug_("'preds' list is empty after prediction.")
            return ui.tags.div("No predictions available.", style="color: orange;")

        label_color_class = {
            "Immune Cell": "bg-primary",
            "Invasive Tumour": "bg-danger",
            "DCIS": "bg-warning",
            "Sparse pattern": "bg-primary",
            "Clustered pattern": "bg-danger",
            "Ring pattern": "bg-warning"
        }

        cards = []
        for i, pred in enumerate(preds, start=1):
            label = pred["label"]
            confidence = pred["confidence"]
            color_class = label_color_class.get(label, "bg-secondary")
            cards.append(
                ui.card(
                    ui.output_image(f"predict_img_{i}", width="100%", height="auto"),
                    ui.tags.p(
                        ui.tags.span(label, class_=f"badge {color_class}")
                    ),
                    ui.tags.div(
                        ui.tags.div(
                            ui.tags.div(
                                style=f"width: {confidence}; background-color: #3a4c61; height: 100%; border-radius: 4px;"
                            ),
                            style="width: 100%; background-color: #eee; border-radius: 4px; height: 12px; margin-top: 4px;"
                        ),
                        ui.tags.small(f"Confidence: {confidence}", style="margin-top: 0.25em; display: block; color: #555;")
                    ),
                    style="display: flex; flex-direction: column; gap: 0.5rem;"
                )
            )

        # New UI: prediction cards only (switches removed)
        return ui.tags.div(
            ui.tags.div(
                *[
                    ui.tags.div(
                        card,
                        style="flex: 0 0 min(100%, 320px);" if len(preds) == 1 else "flex: 0 0 calc(20% - 1rem); max-width: calc(20% - 1rem);"
                    ) for card in cards
                ],
                style="display: flex; flex-wrap: wrap; gap: 1rem; justify-content: flex-start;"
            )
        )

    @output
    @render.download(filename="prediction_results.txt")
    def download_predictions():
        predictions = current_predictions()
        lines = ["Demo models: synthetic patterns"] if DEMO_MODE else []
        lines.append("Model: " + input.model_choice())
        if not predictions:
            lines.append("No predictions available.")
        filenames = {f["datapath"]: f["name"] for f in (input.infer_images() or [])}
        for i, pred in enumerate(predictions, start=1):
            filename = filenames.get(pred["path"], Path(pred["path"]).name)
            label = pred["label"]
            confidence = pred["confidence"]
            lines.append(f"{i}. File: {filename} | Label: {label} | Confidence: {confidence}")
        yield "\n".join(lines)

    @output
    @render.download(filename="saliency_maps.zip")
    def download_saliency_maps():
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zipf:
            for i, pred in enumerate(current_predictions(), start=1):
                path = pred["path"]
                sal_path = generate_saliency_map(path)
                if sal_path and os.path.exists(sal_path):
                    kind = "gradcam" if input.prediction_display_choice() == "Grad-CAM" else "saliency"
                    arcname = f"{kind}_{i}_{Path(path).stem}.png"
                    zipf.write(sal_path, arcname=arcname)
        yield buffer.getvalue()

    @output
    @render.image
    def saliency_map_output():
        if input.predict() == 0:
            return None
        paths = predict_selected_paths.get()
        if not paths:
            return None
        sal_path = generate_saliency_map(paths[0])
        return {"src": sal_path, "width": "400px", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd;"}

    # ---- Output: Prediction Results Images (predict_img_1 ... predict_img_10) ----
    @output
    @render.image
    def predict_img_1():
        if input.predict() == 0:
            return None
        paths = [p["path"] for p in current_predictions()]
        if len(paths) > 0:
            p = paths[0]
            if input.prediction_display_choice() in ("Saliency Map", "Grad-CAM"):
                saliency_path = generate_saliency_map(p)
                if saliency_path:
                    return {"src": saliency_path, "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
            if input.prediction_display_choice() == "Processed":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        method = input.model_choice()
                        if method == "Gaussian":
                            processed = apply_preprocessing_pipeline(img, ["Gaussian"])
                        elif method == "Z-Score":
                            processed = apply_preprocessing_pipeline(img, ["Z-Score Normalization"])
                        elif method == "Segmented":
                            processed = apply_preprocessing_pipeline(img, ["Segmentation"])
                        elif method == "HOG":
                            processed = Image.fromarray((hog_model_input(np.array(img)) * 255).astype(np.uint8))
                        elif method == "Enhanced":
                            processed = apply_preprocessing_pipeline(img, ["Enhancement"])
                        elif method in ["Augmented", "No Preprocessing"]:
                            processed = img
                        else:
                            processed = img
                        temp_path = Path(session_tmp.name) / f"processed_predict_img_1.png"
                        processed.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            if input.prediction_display_choice() == "Original Image":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        temp_path = Path(session_tmp.name) / f"predict_img_1_orig.png"
                        img.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            return None
        return None

    @output
    @render.image
    def predict_img_2():
        if input.predict() == 0:
            return None
        paths = [p["path"] for p in current_predictions()]
        if len(paths) > 1:
            p = paths[1]
            if input.prediction_display_choice() in ("Saliency Map", "Grad-CAM"):
                saliency_path = generate_saliency_map(p)
                if saliency_path:
                    return {"src": saliency_path, "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
            if input.prediction_display_choice() == "Processed":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        method = input.model_choice()
                        if method == "Gaussian":
                            processed = apply_preprocessing_pipeline(img, ["Gaussian"])
                        elif method == "Z-Score":
                            processed = apply_preprocessing_pipeline(img, ["Z-Score Normalization"])
                        elif method == "Segmented":
                            processed = apply_preprocessing_pipeline(img, ["Segmentation"])
                        elif method == "HOG":
                            processed = Image.fromarray((hog_model_input(np.array(img)) * 255).astype(np.uint8))
                        elif method == "Enhanced":
                            processed = apply_preprocessing_pipeline(img, ["Enhancement"])
                        elif method in ["Augmented", "No Preprocessing"]:
                            processed = img
                        else:
                            processed = img
                        temp_path = Path(session_tmp.name) / f"processed_predict_img_2.png"
                        processed.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            if input.prediction_display_choice() == "Original Image":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        temp_path = Path(session_tmp.name) / f"predict_img_2_orig.png"
                        img.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            return None
        return None

    @output
    @render.image
    def predict_img_3():
        if input.predict() == 0:
            return None
        paths = [p["path"] for p in current_predictions()]
        if len(paths) > 2:
            p = paths[2]
            if input.prediction_display_choice() in ("Saliency Map", "Grad-CAM"):
                saliency_path = generate_saliency_map(p)
                if saliency_path:
                    return {"src": saliency_path, "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
            if input.prediction_display_choice() == "Processed":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        method = input.model_choice()
                        if method == "Gaussian":
                            processed = apply_preprocessing_pipeline(img, ["Gaussian"])
                        elif method == "Z-Score":
                            processed = apply_preprocessing_pipeline(img, ["Z-Score Normalization"])
                        elif method == "Segmented":
                            processed = apply_preprocessing_pipeline(img, ["Segmentation"])
                        elif method == "HOG":
                            processed = Image.fromarray((hog_model_input(np.array(img)) * 255).astype(np.uint8))
                        elif method == "Enhanced":
                            processed = apply_preprocessing_pipeline(img, ["Enhancement"])
                        elif method in ["Augmented", "No Preprocessing"]:
                            processed = img
                        else:
                            processed = img
                        temp_path = Path(session_tmp.name) / f"processed_predict_img_3.png"
                        processed.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            if input.prediction_display_choice() == "Original Image":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        temp_path = Path(session_tmp.name) / f"predict_img_3_orig.png"
                        img.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            return None
        return None

    @output
    @render.image
    def predict_img_4():
        if input.predict() == 0:
            return None
        paths = [p["path"] for p in current_predictions()]
        if len(paths) > 3:
            p = paths[3]
            if input.prediction_display_choice() in ("Saliency Map", "Grad-CAM"):
                saliency_path = generate_saliency_map(p)
                if saliency_path:
                    return {"src": saliency_path, "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
            if input.prediction_display_choice() == "Processed":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        method = input.model_choice()
                        if method == "Gaussian":
                            processed = apply_preprocessing_pipeline(img, ["Gaussian"])
                        elif method == "Z-Score":
                            processed = apply_preprocessing_pipeline(img, ["Z-Score Normalization"])
                        elif method == "Segmented":
                            processed = apply_preprocessing_pipeline(img, ["Segmentation"])
                        elif method == "HOG":
                            processed = Image.fromarray((hog_model_input(np.array(img)) * 255).astype(np.uint8))
                        elif method == "Enhanced":
                            processed = apply_preprocessing_pipeline(img, ["Enhancement"])
                        elif method in ["Augmented", "No Preprocessing"]:
                            processed = img
                        else:
                            processed = img
                        temp_path = Path(session_tmp.name) / f"processed_predict_img_4.png"
                        processed.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            if input.prediction_display_choice() == "Original Image":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        temp_path = Path(session_tmp.name) / f"predict_img_4_orig.png"
                        img.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            return None
        return None

    @output
    @render.image
    def predict_img_5():
        if input.predict() == 0:
            return None
        paths = [p["path"] for p in current_predictions()]
        if len(paths) > 4:
            p = paths[4]
            if input.prediction_display_choice() in ("Saliency Map", "Grad-CAM"):
                saliency_path = generate_saliency_map(p)
                if saliency_path:
                    return {"src": saliency_path, "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
            if input.prediction_display_choice() == "Processed":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        method = input.model_choice()
                        if method == "Gaussian":
                            processed = apply_preprocessing_pipeline(img, ["Gaussian"])
                        elif method == "Z-Score":
                            processed = apply_preprocessing_pipeline(img, ["Z-Score Normalization"])
                        elif method == "Segmented":
                            processed = apply_preprocessing_pipeline(img, ["Segmentation"])
                        elif method == "HOG":
                            processed = Image.fromarray((hog_model_input(np.array(img)) * 255).astype(np.uint8))
                        elif method == "Enhanced":
                            processed = apply_preprocessing_pipeline(img, ["Enhancement"])
                        elif method in ["Augmented", "No Preprocessing"]:
                            processed = img
                        else:
                            processed = img
                        temp_path = Path(session_tmp.name) / f"processed_predict_img_5.png"
                        processed.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            if input.prediction_display_choice() == "Original Image":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        temp_path = Path(session_tmp.name) / f"predict_img_5_orig.png"
                        img.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            return None
        return None

    @output
    @render.image
    def predict_img_6():
        if input.predict() == 0:
            return None
        paths = [p["path"] for p in current_predictions()]
        if len(paths) > 5:
            p = paths[5]
            if input.prediction_display_choice() in ("Saliency Map", "Grad-CAM"):
                saliency_path = generate_saliency_map(p)
                if saliency_path:
                    return {"src": saliency_path, "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
            if input.prediction_display_choice() == "Processed":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        method = input.model_choice()
                        if method == "Gaussian":
                            processed = apply_preprocessing_pipeline(img, ["Gaussian"])
                        elif method == "Z-Score":
                            processed = apply_preprocessing_pipeline(img, ["Z-Score Normalization"])
                        elif method == "Segmented":
                            processed = apply_preprocessing_pipeline(img, ["Segmentation"])
                        elif method == "HOG":
                            processed = Image.fromarray((hog_model_input(np.array(img)) * 255).astype(np.uint8))
                        elif method == "Enhanced":
                            processed = apply_preprocessing_pipeline(img, ["Enhancement"])
                        elif method in ["Augmented", "No Preprocessing"]:
                            processed = img
                        else:
                            processed = img
                        temp_path = Path(session_tmp.name) / f"processed_predict_img_6.png"
                        processed.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            if input.prediction_display_choice() == "Original Image":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        temp_path = Path(session_tmp.name) / f"predict_img_6_orig.png"
                        img.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            return None
        return None

    @output
    @render.image
    def predict_img_7():
        if input.predict() == 0:
            return None
        paths = [p["path"] for p in current_predictions()]
        if len(paths) > 6:
            p = paths[6]
            if input.prediction_display_choice() in ("Saliency Map", "Grad-CAM"):
                saliency_path = generate_saliency_map(p)
                if saliency_path:
                    return {"src": saliency_path, "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
            if input.prediction_display_choice() == "Processed":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        method = input.model_choice()
                        if method == "Gaussian":
                            processed = apply_preprocessing_pipeline(img, ["Gaussian"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_7.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Z-Score":
                            processed = apply_preprocessing_pipeline(img, ["Z-Score Normalization"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_7.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Segmented":
                            processed = apply_preprocessing_pipeline(img, ["Segmentation"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_7.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Enhanced":
                            processed = apply_preprocessing_pipeline(img, ["Enhancement"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_7.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "HOG":
                            processed = Image.fromarray((hog_model_input(np.array(img)) * 255).astype(np.uint8))
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_7.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method in ["Augmented", "No Preprocessing", "0-1 Normalization"]:
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_7.png"
                            img.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            if input.prediction_display_choice() == "Original Image":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        temp_path = Path(session_tmp.name) / f"predict_img_7_orig.png"
                        img.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            return None
        return None

    @output
    @render.image
    def predict_img_8():
        if input.predict() == 0:
            return None
        paths = [p["path"] for p in current_predictions()]
        if len(paths) > 7:
            p = paths[7]
            if input.prediction_display_choice() in ("Saliency Map", "Grad-CAM"):
                saliency_path = generate_saliency_map(p)
                if saliency_path:
                    return {"src": saliency_path, "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
            if input.prediction_display_choice() == "Processed":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        method = input.model_choice()
                        if method == "Gaussian":
                            processed = apply_preprocessing_pipeline(img, ["Gaussian"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_8.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Z-Score":
                            processed = apply_preprocessing_pipeline(img, ["Z-Score Normalization"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_8.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Segmented":
                            processed = apply_preprocessing_pipeline(img, ["Segmentation"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_8.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Enhanced":
                            processed = apply_preprocessing_pipeline(img, ["Enhancement"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_8.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "HOG":
                            processed = Image.fromarray((hog_model_input(np.array(img)) * 255).astype(np.uint8))
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_8.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method in ["Augmented", "No Preprocessing", "0-1 Normalization"]:
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_8.png"
                            img.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            if input.prediction_display_choice() == "Original Image":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        temp_path = Path(session_tmp.name) / f"predict_img_8_orig.png"
                        img.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            return None
        return None

    @output
    @render.image
    def predict_img_9():
        if input.predict() == 0:
            return None
        paths = [p["path"] for p in current_predictions()]
        if len(paths) > 8:
            p = paths[8]
            if input.prediction_display_choice() in ("Saliency Map", "Grad-CAM"):
                saliency_path = generate_saliency_map(p)
                if saliency_path:
                    return {"src": saliency_path, "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
            if input.prediction_display_choice() == "Processed":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        method = input.model_choice()
                        if method == "Gaussian":
                            processed = apply_preprocessing_pipeline(img, ["Gaussian"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_9.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Z-Score":
                            processed = apply_preprocessing_pipeline(img, ["Z-Score Normalization"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_9.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Segmented":
                            processed = apply_preprocessing_pipeline(img, ["Segmentation"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_9.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Enhanced":
                            processed = apply_preprocessing_pipeline(img, ["Enhancement"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_9.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "HOG":
                            processed = Image.fromarray((hog_model_input(np.array(img)) * 255).astype(np.uint8))
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_9.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method in ["Augmented", "No Preprocessing", "0-1 Normalization"]:
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_9.png"
                            img.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            if input.prediction_display_choice() == "Original Image":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        temp_path = Path(session_tmp.name) / f"predict_img_9_orig.png"
                        img.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            return None
        return None



    @output
    @render.image
    def predict_img_10():
        if input.predict() == 0:
            return None
        paths = [p["path"] for p in current_predictions()]
        if len(paths) > 9:
            p = paths[9]
            if input.prediction_display_choice() in ("Saliency Map", "Grad-CAM"):
                saliency_path = generate_saliency_map(p)
                if saliency_path:
                    return {"src": saliency_path, "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
            if input.prediction_display_choice() == "Processed":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        method = input.model_choice()
                        if method == "Gaussian":
                            processed = apply_preprocessing_pipeline(img, ["Gaussian"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_10.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Z-Score":
                            processed = apply_preprocessing_pipeline(img, ["Z-Score Normalization"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_10.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Segmented":
                            processed = apply_preprocessing_pipeline(img, ["Segmentation"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_10.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "Enhanced":
                            processed = apply_preprocessing_pipeline(img, ["Enhancement"])
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_10.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method == "HOG":
                            processed = Image.fromarray((hog_model_input(np.array(img)) * 255).astype(np.uint8))
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_10.png"
                            processed.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                        elif method in ["Augmented", "No Preprocessing", "0-1 Normalization"]:
                            temp_path = Path(session_tmp.name) / f"processed_predict_img_10.png"
                            img.save(temp_path)
                            return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            if input.prediction_display_choice() == "Original Image":
                try:
                    with Image.open(p) as img:
                        img = img.convert("RGB").resize((224, 224))
                        temp_path = Path(session_tmp.name) / f"predict_img_10_orig.png"
                        img.save(temp_path)
                        return {"src": str(temp_path), "width": "100%", "style": "border-radius:8px; box-shadow:0 2px 8px #ddd; display:block;"}
                except Exception:
                    pass
            return None
        return None

    @output
    @render.ui
    def use_default_button():
        fileinfo = input.upload_segmentation()
        disabled = not sample_paths or (fileinfo is not None and len(fileinfo) > 0)
        return ui.tags.div(
            ui.input_action_button(
                "load_default_seg",
                "Use default image",
                class_="btn btn-primary",
                disabled=disabled
            ),
            ui.tags.small(
                "Note: Uploading a file will disable this option.",
                style="color: #888; font-size: 0.8rem;"
            ),
            class_="d-flex flex-column align-items-start gap-1"
        )

    @output
    @render.ui
    def use_default_predict_ui():
        fileinfo = input.infer_images()
        disabled = not sample_paths or (fileinfo is not None and len(fileinfo) > 0)
        return ui.tags.div(
            ui.input_action_button(
                "use_default_predict_button",
                "Use demo images" if DEMO_MODE else "Use default image",
                class_="btn btn-primary",
                disabled=disabled
            ),
            class_="d-flex flex-column align-items-start gap-1"
        )

    # ---- Output: Prediction Preview Gallery Images (preview_img_1 ... preview_img_10) ----
    @output
    @render.image
    def preview_img_1():
        paths = predict_selected_paths.get()
        if len(paths) > 0:
            p = paths[0]
            if Path(p).name == "sample_cell.png" and (str(p).endswith("sample_cell.png") or str(p) == str(base_dir / "static" / "sample_cell.png")):
                img_src = str(base_dir / "static" / "sample_cell.png")
            else:
                img_src = p
            return {"src": img_src, "width": "120px", "style": "border-radius:8px; margin: 0 12px 0 0; box-shadow:0 2px 8px #ddd;"}
        return None

    @output
    @render.image
    def preview_img_2():
        paths = predict_selected_paths.get()
        if len(paths) > 1:
            p = paths[1]
            if Path(p).name == "sample_cell.png" and (str(p).endswith("sample_cell.png") or str(p) == str(base_dir / "static" / "sample_cell.png")):
                img_src = str(base_dir / "static" / "sample_cell.png")
            else:
                img_src = p
            return {"src": img_src, "width": "120px", "style": "border-radius:8px; margin: 0 12px 0 0; box-shadow:0 2px 8px #ddd;"}
        return None

    @output
    @render.image
    def preview_img_3():
        paths = predict_selected_paths.get()
        if len(paths) > 2:
            p = paths[2]
            if Path(p).name == "sample_cell.png" and (str(p).endswith("sample_cell.png") or str(p) == str(base_dir / "static" / "sample_cell.png")):
                img_src = str(base_dir / "static" / "sample_cell.png")
            else:
                img_src = p
            return {"src": img_src, "width": "120px", "style": "border-radius:8px; margin: 0 12px 0 0; box-shadow:0 2px 8px #ddd;"}
        return None

    @output
    @render.image
    def preview_img_4():
        paths = predict_selected_paths.get()
        if len(paths) > 3:
            p = paths[3]
            if Path(p).name == "sample_cell.png" and (str(p).endswith("sample_cell.png") or str(p) == str(base_dir / "static" / "sample_cell.png")):
                img_src = str(base_dir / "static" / "sample_cell.png")
            else:
                img_src = p
            return {"src": img_src, "width": "120px", "style": "border-radius:8px; margin: 0 12px 0 0; box-shadow:0 2px 8px #ddd;"}
        return None

    @output
    @render.image
    def preview_img_5():
        paths = predict_selected_paths.get()
        if len(paths) > 4:
            p = paths[4]
            if Path(p).name == "sample_cell.png" and (str(p).endswith("sample_cell.png") or str(p) == str(base_dir / "static" / "sample_cell.png")):
                img_src = str(base_dir / "static" / "sample_cell.png")
            else:
                img_src = p
            return {"src": img_src, "width": "120px", "style": "border-radius:8px; margin: 0 12px 0 0; box-shadow:0 2px 8px #ddd;"}
        return None

    @output
    @render.image
    def preview_img_6():
        paths = predict_selected_paths.get()
        if len(paths) > 5:
            p = paths[5]
            if Path(p).name == "sample_cell.png" and (str(p).endswith("sample_cell.png") or str(p) == str(base_dir / "static" / "sample_cell.png")):
                img_src = str(base_dir / "static" / "sample_cell.png")
            else:
                img_src = p
            return {"src": img_src, "width": "120px", "style": "border-radius:8px; margin: 0 12px 0 0; box-shadow:0 2px 8px #ddd;"}
        return None

    @output
    @render.image
    def preview_img_7():
        paths = predict_selected_paths.get()
        if len(paths) > 6:
            p = paths[6]
            if Path(p).name == "sample_cell.png" and (str(p).endswith("sample_cell.png") or str(p) == str(base_dir / "static" / "sample_cell.png")):
                img_src = str(base_dir / "static" / "sample_cell.png")
            else:
                img_src = p
            return {"src": img_src, "width": "120px", "style": "border-radius:8px; margin: 0 12px 0 0; box-shadow:0 2px 8px #ddd;"}
        return None

    @output
    @render.image
    def preview_img_8():
        paths = predict_selected_paths.get()
        if len(paths) > 7:
            p = paths[7]
            if Path(p).name == "sample_cell.png" and (str(p).endswith("sample_cell.png") or str(p) == str(base_dir / "static" / "sample_cell.png")):
                img_src = str(base_dir / "static" / "sample_cell.png")
            else:
                img_src = p
            return {"src": img_src, "width": "120px", "style": "border-radius:8px; margin: 0 12px 0 0; box-shadow:0 2px 8px #ddd;"}
        return None

    @output
    @render.image
    def preview_img_9():
        paths = predict_selected_paths.get()
        if len(paths) > 8:
            p = paths[8]
            if Path(p).name == "sample_cell.png" and (str(p).endswith("sample_cell.png") or str(p) == str(base_dir / "static" / "sample_cell.png")):
                img_src = str(base_dir / "static" / "sample_cell.png")
            else:
                img_src = p
            return {"src": img_src, "width": "120px", "style": "border-radius:8px; margin: 0 12px 0 0; box-shadow:0 2px 8px #ddd;"}
        return None

    @output
    @render.image
    def preview_img_10():
        paths = predict_selected_paths.get()
        if len(paths) > 9:
            p = paths[9]
            if Path(p).name == "sample_cell.png" and (str(p).endswith("sample_cell.png") or str(p) == str(base_dir / "static" / "sample_cell.png")):
                img_src = str(base_dir / "static" / "sample_cell.png")
            else:
                img_src = p
            return {"src": img_src, "width": "120px", "style": "border-radius:8px; margin: 0 12px 0 0; box-shadow:0 2px 8px #ddd;"}
        return None

    @output
    @render.ui
    def prediction_preview_gallery():
        n = len(predict_selected_paths.get())
        if not n:
            return ui.tags.p("No images selected.")
        return ui.tags.div(
            *[ui.output_image(f"preview_img_{i}", width="100%", height="auto") for i in range(1, n+1)],
            style="display: grid; grid-template-columns: repeat(10, minmax(0,1fr)); gap: 8px;"
        )

    @output
    @render.image
    def static_sample_image():
        return {"src": str(base_dir / "static" / "sample_cell.png"), "width": "100%", "style": "border-radius:6px;"}

    @output
    @render.image
    def static_saliency_image():
        return {"src": str(base_dir / "static" / "saliency_map.png"), "width": "100%", "style": "border-radius:6px;"}

    @output
    @render.download(filename="processed_image.png")
    def download_processed_image():
        methods = input.preprocessing_method()
        if isinstance(methods, str):
            methods = [methods]
        if not methods:
            return None
        methods = methods[:2]
        path = uploaded_image_segmentation()
        if path is None:
            return None
        try:
            with Image.open(path) as img:
                img = apply_preprocessing_pipeline(img, methods)
                temp_path = Path(session_tmp.name) / "download_processed.png"
                img.save(temp_path)
                return str(temp_path)
        except Exception as e:
            _debug_(f"Download error in processed_combined: {e}")
            return None

    def predict_gaussian_cnn(image_paths):
        _debug_("predict_gaussian_cnn function CALLED.")
        if model_gaussian_cnn is None:
            _debug_("predict_gaussian_cnn: model_gaussian_cnn IS None at the start of function.")
            return []

        results = []
        for path in image_paths:
            try:
                # Read and preprocess image
                img_cv = cv2.imread(path)
                if img_cv is None:
                    _debug_(f"Failed to read image at path: {path}")
                    continue

                # Resize to model's expected input size
                img_resized = cv2.resize(img_cv, (224, 224))

                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                img_blurred = cv2.GaussianBlur(img_rgb, (5, 5), sigmaX=1.0, sigmaY=1.0)
                img_float = img_blurred.astype(np.float32) / 255.0
                input_tensor = np.expand_dims(img_float, axis=0)  # shape (1, 224, 224, 3)

                # Make prediction
                preds = model_gaussian_cnn(input_tensor, training=False).numpy()
                label_idx = int(np.argmax(preds, axis=1)[0])
                confidence = float(preds[0][label_idx])

                label_map = LABEL_MAP
                results.append({
                    "path": path,
                    "label": label_map.get(label_idx, f"Class {label_idx}"),
                    "confidence": f"{confidence * 100:.1f}%"
                })
                _debug_(f"Successfully predicted image {path} with label {label_map.get(label_idx)} and confidence {confidence:.2f}")

            except Exception as e:
                _debug_(f"Error processing image {path}: {str(e)}")
                continue

        return results


# ---- Debug Mode Listener Thread ----
import threading

def listen_for_debug_toggle():
    import sys
    global DEBUG_MODE
    while True:
        line = sys.stdin.readline()
        if not line:
            return
        cmd = line.strip()
        if cmd.lower() == "debug":
            DEBUG_MODE = not DEBUG_MODE
            print(f"[Debug mode {'ENABLED' if DEBUG_MODE else 'DISABLED'}]")

import sys
if sys.stdin.isatty():
    threading.Thread(target=listen_for_debug_toggle, daemon=True).start()

# ==== App Startup ====
app = App(app_ui, server)
