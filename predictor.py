"""Input validation and prediction, kept separate from the interface."""
import math
from pathlib import Path

import joblib
import numpy as np

MODEL_FILE = Path(__file__).parent / "artifacts" / "banknote_mlp.joblib"
FEATURES = ["variance", "skewness", "curtosis", "entropy"]
# The dataset stores the class as 0 or 1.
CLASS_NAMES = {0: "Authentic", 1: "Inauthentic"}


def load_artifacts(path=MODEL_FILE):
    """Load the saved MLP, the fitted scaler and the model details."""
    bundle = joblib.load(path)
    return bundle["model"], bundle["scaler"], bundle


def validate(values, ranges):
    """Return a list of error messages. An empty list means valid input."""
    errors = []
    for name in FEATURES:
        value, label = values.get(name), name.capitalize()
        low, high = ranges[name]
        if value is None:
            errors.append(f"{label} is missing. Enter a number.")
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a number.")
            continue
        if not math.isfinite(value):
            errors.append(f"{label} must be a finite number.")
        elif not low <= value <= high:
            errors.append(f"{label} is {value:g}, which is outside the "
                          f"accepted range of {low:g} to {high:g}.")
    return errors


def predict(values, model, scaler):
    """Scale one set of inputs and return the class and probabilities."""
    row = np.array([[float(values[name]) for name in FEATURES]])
    probabilities = model.predict_proba(scaler.transform(row))[0]
    label = int(model.classes_[probabilities.argmax()])
    return {
        "class": label,
        "name": CLASS_NAMES[label],
        "probabilities": {CLASS_NAMES[int(c)]: float(p)
                          for c, p in zip(model.classes_, probabilities)},
    }
