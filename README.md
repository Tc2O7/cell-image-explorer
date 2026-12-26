# Cell Image Preprocessing & Classification Explorer

I built this Shiny for Python application for our DATA3888 capstone at the University of Sydney in 2025. We were looking at how image preprocessing affects CNN classification of histopathology images. I wrote the interactive app, integrated the models and built the visualisation and download features.

You can compare two preprocessing methods side by side, choose from eight CNN configurations and run predictions on up to ten images. There are also saliency maps for inspecting which parts of an image influence a prediction.

The original dataset and model weights are not included. This version comes with three synthetic example images and eight small CNNs trained on artificial patterns. It uses the same interface and preprocessing pipelines, so the app can be tried without access to the university repository.

![Examples from the running app](demo_preview.png)

Examples from the demo: original images, two sequential transformations, HOG input and saliency.

## Run locally

Use Python 3.11 or 3.12.

```bash
git clone https://github.com/Tc2O7/cell-image-explorer.git
cd cell-image-explorer
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
shiny run --launch-browser app.py
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

Open **Preprocessing** to try the seven image transformations. In **Prediction**, the three demo images are already selected. Choose a model, click Predict and switch between the original image, processed image and saliency map. You can also upload your own PNG or JPG files.

The demo distinguishes sparse, clustered and ring-shaped patterns. Its predictions are not medical classifications.

## Project files

- `app.py`: the original Shiny application with a few changes to run as a standalone demo.
- `demo_assets.zip`: the example images and eight small models. The app loads these on startup.
- `prepare_demo.py`: the script used to generate the synthetic images and train the demo models. Run it if you want to rebuild the bundle.
- `requirements.txt`: Python dependencies.

## Original project setup

The original model loading code is still in the app. If you have the original coursework weights, place them in `models/` and the example image in `static/sample_cell.png`. Start the app with `CELL_EXPLORER_MODE=original shiny run --launch-browser app.py`. The original weights are separate from the demo bundle.

[Back to my technical portfolio](https://github.com/Tc2O7/technical-portfolio)
