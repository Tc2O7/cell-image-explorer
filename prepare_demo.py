"""
Generate the small synthetic demo models and example images.
The original capstone weights and histology images are not needed.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

from pathlib import Path
import tempfile
import zipfile
import cv2
import keras
import numpy as np
from PIL import Image
from skimage.feature import hog

DEMO_LABELS = {0: "Sparse pattern", 1: "Clustered pattern", 2: "Ring pattern"}

# Filenames kept the same as the original app, but the generated weights
# are stored separately.
MODEL_NAMES = {
    "No Preprocessing": "CNN_Baseline_Filtered_Images.keras",
    "0-1 Normalization": "01_Normalisation_CNN.keras",
    "Z-Score": "Z_Score_Standardisation_CNN.keras",
    "Augmented": "Image_Augmentation_CNN.keras",
    "Segmented": "CNN_Global_Thresholding_Segmentation.keras",
    "HOG": "CNN_HOG.keras",
    "Gaussian": "new_gaus.keras",
    "Enhanced": "cnn_lab_enhancement.keras",
}


def make_image(label, rng):
    h = w = 224
    # Artificial patterns with varying density and arrangement of dark ovals.
    img = np.full((h, w, 3), [227, 184, 205], dtype=np.uint8)
    for i in range(18):
        x, y = rng.integers(0, 224, 2)
        cv2.circle(img, (int(x), int(y)), int(rng.integers(12, 45)),
                   tuple(int(v) for v in [236, 195, 212]), -1, cv2.LINE_AA)
    if label == 0:
        points = rng.uniform(10, 214, (int(rng.integers(8, 23)), 2))
    elif label == 1:
        centres = rng.uniform(42, 182, (3, 2))
        points = np.concatenate([c + rng.normal(0, 19, (24, 2)) for c in centres])
    else:
        centre = rng.uniform(92, 132, 2)
        angle = np.linspace(0, 2 * np.pi, int(rng.integers(28, 45)), endpoint=False)
        radius = rng.uniform(55, 76)
        points = centre + radius * np.column_stack([np.cos(angle), np.sin(angle)])
        points += rng.normal(0, 4, points.shape)

    for x, y in points:
        x, y = int(np.clip(x, 4, 219)), int(np.clip(y, 4, 219))
        a, b = int(rng.integers(5, 11)), int(rng.integers(3, 8))
        rotation = int(rng.integers(0, 180))
        cv2.ellipse(img, (x, y), (a + 3, b + 3), rotation, 0, 360,
                    (196, 131, 188), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y), (a, b), rotation, 0, 360,
                    (87, 47, 119), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y), (max(2, a // 2), max(2, b // 2)),
                    rotation, 0, 360, (109, 65, 142), -1, cv2.LINE_AA)

    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def hog_input(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, hog_vis = hog(gray, orientations=12, pixels_per_cell=(12, 12),
                     cells_per_block=(2, 2), block_norm="L2-Hys",
                     visualize=True, feature_vector=False)
    hog_vis = (hog_vis - hog_vis.min()) / (np.ptp(hog_vis) + 1e-8)
    hog_vis = (hog_vis ** .7 * 255).astype(np.uint8)
    hog_vis = cv2.dilate(hog_vis, np.ones((3, 3), np.uint8), iterations=1)
    gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    hog_rgb = cv2.cvtColor(hog_vis, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(gray_rgb, 0.5, hog_rgb, 1.0, 0).astype(np.float32) / 255.0


def preprocess(img, method):
    if method == "0-1 Normalization":
        return img.astype(np.float32) / 255.0
    elif method == "Z-Score":
        mean = np.array([71.3317, 71.3317, 71.3317], dtype=np.float32)
        std = np.array([95.55343, 80.38915, 95.55343], dtype=np.float32)
        return (img.astype(np.float32) - mean) / std
    elif method == "Segmented":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return (img.astype(np.float32) * (mask[..., None] / 255.0)).astype(np.float32)
    elif method == "HOG":
        return hog_input(img)
    elif method == "Gaussian":
        return cv2.GaussianBlur(img, (5, 5), sigmaX=1.0, sigmaY=1.0).astype(np.float32) / 255.0
    elif method == "Enhanced":
        yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB).astype(np.float32)
    return img.astype(np.float32)


def create_model(method):
    # Keep the 224 x 224 input of the original app. Small demo models
    # downsample internally so that they run comfortably on CPU.
    layers = [keras.layers.Input(shape=(224, 224, 3))]
    if method == "Z-Score":
        layers.append(keras.layers.Rescaling(.5, offset=-.55))
    elif method not in ("0-1 Normalization", "HOG", "Gaussian"):
        layers.append(keras.layers.Rescaling(1.0 / 255, offset=-.6))
    else:
        layers.append(keras.layers.Rescaling(1.0, offset=-.6))
    layers += [
        keras.layers.Resizing(48, 48),
        keras.layers.Conv2D(8, 5, padding="same", activation="leaky_relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(12, 3, padding="same", activation="leaky_relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Flatten(),
        keras.layers.Dense(24, activation="leaky_relu"),
        keras.layers.Dense(3, activation="softmax")
    ]
    return keras.Sequential(layers)


def build_bundle(destination):
    rng = np.random.default_rng(3888)
    train_y = np.repeat(np.arange(3), 48)
    test_y = np.repeat(np.arange(3), 12)
    train_images = [make_image(int(y), rng) for y in train_y]
    test_images = [make_image(int(y), rng) for y in test_y]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "models").mkdir()
        (tmp / "static").mkdir()

        for label, filename in enumerate(["sample_cell.png", "sample_clustered.png", "sample_ring.png"]):
            Image.fromarray(make_image(label, rng)).save(tmp / "static" / filename)

        for i, (method, filename) in enumerate(MODEL_NAMES.items()):
            keras.utils.set_random_seed(3888 + i)
            augmented = train_images
            if method == "Augmented":
                augmented = [cv2.warpAffine(img, cv2.getRotationMatrix2D((112, 112), float(rng.uniform(-20, 20)), 1),
                                             (224, 224), borderMode=cv2.BORDER_REPLICATE) for img in train_images]
            x = np.stack([preprocess(img, method) for img in augmented])
            test_x = np.stack([preprocess(img, method) for img in test_images])
            model = create_model(method)
            model.compile(optimizer=keras.optimizers.Adam(.0015),
                          loss="sparse_categorical_crossentropy")
            for epoch in range(14):
                order = rng.permutation(len(train_y))
                for j in range(0, len(order), 12):
                    batch = order[j:j + 12]
                    model.train_on_batch(x[batch], train_y[batch])
            pred = np.concatenate([model(test_x[j:j + 12], training=False).numpy()
                                   for j in range(0, len(test_x), 12)])
            print(method, "synthetic test accuracy:", round(np.mean(pred.argmax(axis=1) == test_y), 3),
                  flush=True)

            # Saving a fresh, uncompiled copy avoids including training state.
            exported = create_model(method)
            exported.set_weights(model.get_weights())
            exported.save(tmp / "models" / filename)
            del x, test_x, model, exported
            keras.backend.clear_session()

        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(tmp.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(tmp))
    print("Saved", destination)


if __name__ == "__main__":
    build_bundle(Path(__file__).with_name("demo_assets.zip"))
