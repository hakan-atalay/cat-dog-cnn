# Cat & Dog CNN Classifier

A custom CNN built with TensorFlow/Keras that classifies images as cat or dog, with a small Tkinter app for predictions.

## Setup

```bash
pip install -r requirements.txt
```

## Dataset

Place the raw images here:

```
dataset/raw/Cat/
dataset/raw/Dog/
```

`prepare_dataset.py` creates `dataset/processed/` with `train`, `validation` and `test` splits.

## Usage

Run from the project root:

```bash
python -m src.prepare_dataset   # create dataset/processed/
python -m src.train             # train and save models/cat_dog_cnn.keras
python -m src.evaluate          # test accuracy
python -m src.app               # GUI for predicting a photo
```
