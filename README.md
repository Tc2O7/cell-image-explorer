# Cell Image Preprocessing & Classification Explorer

I built this Shiny for Python app for our DATA3888 capstone at the University of Sydney in 2025. Our group studied how different preprocessing techniques affect CNN classification of histopathology images. My main contribution was developing the interactive application, including the preprocessing controls, model integration, visualisations and downloads.

The app now runs with the eight CNNs from our coursework. You can apply up to two preprocessing methods, compare the results, run predictions on up to ten images and inspect the confidence scores. Both the original saliency map and a Grad-CAM view are available.

![Predictions and heatmaps using the coursework models](coursework_preview.jpg)

The models can disagree on the same image, particularly on examples outside the original dataset.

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

Start with **Preprocessing** to try the seven transformations. In **Prediction**, select a model and click Predict. Switch between the original image, processed image, saliency map and Grad-CAM. You can also upload your own JPG or PNG images and download the predictions and heatmaps.

The models classify images into Immune Cell, Invasive Tumour and DCIS. They were developed for a university research project, not for clinical diagnosis.

## Files

- `app.py`: Shiny application.
- `coursework_assets.zip`: eight coursework CNNs and a public example image. The app extracts these automatically. The models were saved for inference without the optimizer state; their trained parameters are unchanged.
- `demo_assets.zip`: optional synthetic examples and smaller models from the earlier standalone demo.
- `prepare_demo.py`: generates the synthetic examples and trains the optional demo models.
- `requirements.txt`: Python dependencies.

To use the smaller synthetic demo instead, run:

```bash
CELL_EXPLORER_MODE=demo shiny run --launch-browser app.py
```

## Original project and credits

The models were developed by the DATA3888 Image 12 group at the University of Sydney (Semester 1, 2025). Model development and evaluation were shared among the group members. I developed the Shiny application.

The original project is in the [university GitHub repository](https://github.sydney.edu.au/ctai9808/DATA3888_Project). The coursework models here are from that project. The original training dataset is not included.

The default image is a crop of [Histopathology of invasive ductal carcinoma, high magnification](https://commons.wikimedia.org/wiki/File:Histopathology_of_invasive_ductal_carcinoma,_high_magnification.jpg) by Mikael Häggström, made available under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). I cropped a 448 × 448 region from the 1000 × 748 copy (top left: 70, 280) and resized it to 224 × 224. It is an external example, not a labelled patch from the training dataset.

[Back to my technical portfolio](https://github.com/Tc2O7/technical-portfolio)
