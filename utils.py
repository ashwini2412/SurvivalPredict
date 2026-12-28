"""Utility module: artifact loading, input validation and prediction helpers.

The ``preprocessor.joblib`` artifact was serialized from a notebook session in
which ``HierarchicalAgeImputer`` lived in the ``__main__`` module. A custom
unpickler maps that reference back onto the class defined in
``titanic.preprocessing`` so the artifact loads in any runtime.
"""

from io import BytesIO
from typing import Any

import joblib
import pandas as pd

from config import (
    AGE_RANGE,
    EMBARKED_VALUES,
    FARE_RANGE,
    LABEL_NAMES,
    PARCH_RANGE,
    PCLASS_VALUES,
    SIBSP_RANGE,
    TITLE_VALUES,
    FEATURE_COLUMNS,
)
from preprocessing import HierarchicalAgeImputer, extract_title


class _RemainderColsListCompat(list):
    """Compatibility target for older fitted ColumnTransformer remainder metadata."""


class ArtifactUnpickler(joblib.numpy_pickle.NumpyUnpickler):
    """Unpickler that resolves notebook-time __main__ classes and sklearn internals."""

    def find_class(self, module: str, name: str):
        if module == "__main__" and name == "HierarchicalAgeImputer":
            return HierarchicalAgeImputer
        if module == "sklearn.compose._column_transformer" and name == "_RemainderColsList":
            return _RemainderColsListCompat
        return super().find_class(module, name)


def load_pickle_artifact(path) -> Any:
    """Load a joblib artifact through the compatibility unpickler."""
    with open(path, "rb") as handle:
        try:
            unpickler = ArtifactUnpickler(path, handle, ensure_native_byte_order=True)
        except TypeError:
            # Older joblib versions do not take the byte-order argument
            handle.seek(0)
            unpickler = ArtifactUnpickler(path, handle)
        return unpickler.load()


def load_preprocessor(path):
    """Load the fitted preprocessing ColumnTransformer."""
    return load_pickle_artifact(path)


def load_model(path):
    """Load the trained classifier produced by 02_model_training.ipynb."""
    return joblib.load(path)


def load_metadata(path) -> dict:
    """Load the model metadata dictionary produced by 02_model_training.ipynb."""
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def validate_passenger(passenger: dict) -> list:
    """Validate a raw passenger record and return a list of error messages.

    An empty list means the record passed every check.
    """
    errors = []

    if passenger.get("Pclass") not in PCLASS_VALUES:
        errors.append("Passenger class must be 1, 2 or 3.")

    if passenger.get("Sex") not in ("male", "female"):
        errors.append("Sex must be male or female.")

    age = passenger.get("Age")
    if age is not None and not pd.isna(age):
        if not AGE_RANGE[0] <= float(age) <= AGE_RANGE[1]:
            errors.append(f"Age must be between {AGE_RANGE[0]:.0f} and {AGE_RANGE[1]:.0f}.")

    fare = passenger.get("Fare")
    if fare is None or pd.isna(fare) or not FARE_RANGE[0] <= float(fare) <= FARE_RANGE[1]:
        errors.append(f"Fare must be between {FARE_RANGE[0]:.0f} and {FARE_RANGE[1]:.0f}.")

    for field, allowed in (("SibSp", SIBSP_RANGE), ("Parch", PARCH_RANGE)):
        value = passenger.get(field)
        if value is None or not allowed[0] <= int(value) <= allowed[1]:
            errors.append(f"{field} must be an integer between {allowed[0]} and {allowed[1]}.")

    if passenger.get("Embarked") not in EMBARKED_VALUES:
        errors.append("Embarkation port must be S, C or Q.")

    if passenger.get("Title") not in TITLE_VALUES:
        errors.append(f"Title must be one of: {', '.join(TITLE_VALUES)}.")

    return errors


def build_feature_frame(passenger: dict) -> pd.DataFrame:
    """Convert a validated raw passenger record into the raw feature frame.

    The returned frame has exactly the eight columns the fitted preprocessor
    was trained on, with dtypes aligned to the training data.
    """
    name = str(passenger.get("Name") or "")
    title = extract_title(name) or passenger.get("Title") or "Rare"
    if title not in TITLE_VALUES:
        title = "Rare"

    family_size = int(passenger.get("SibSp", 0)) + int(passenger.get("Parch", 0)) + 1
    family_group = "Alone" if family_size == 1 else ("Small" if family_size <= 4 else "Large")

    age = passenger.get("Age")
    frame = pd.DataFrame([{
        "Age": float(age) if age is not None and not pd.isna(age) else float("nan"),
        "Fare": float(passenger.get("Fare", 0.0)),
        "Pclass": int(passenger["Pclass"]),
        "HasCabin": int(passenger.get("HasCabin", 0)),
        "Sex": str(passenger["Sex"]),
        "Embarked": str(passenger["Embarked"]),
        "Title": title,
        "FamilyGroup": family_group,
    }])

    # Column order and dtypes expected by the fitted ColumnTransformer
    frame = frame[FEATURE_COLUMNS]
    frame["Pclass"] = frame["Pclass"].astype(int)
    frame["HasCabin"] = frame["HasCabin"].astype(int)
    return frame


def predict_passenger(preprocessor, model, passenger: dict) -> dict:
    """Run the full inference path for one passenger.

    Returns the predicted class, the survival probability and the engineered
    raw features used for the prediction.
    """
    passenger = dict(passenger)
    if not passenger.get("Title"):
        # Title not supplied: derive it from the name, matching notebook 01
        passenger["Title"] = extract_title(passenger.get("Name") or "") or "Rare"

    errors = validate_passenger(passenger)
    if errors:
        raise ValueError("; ".join(errors))

    features = build_feature_frame(passenger)
    encoded = preprocessor.transform(features)
    prediction = int(model.predict(encoded)[0])
    probability = float(model.predict_proba(encoded)[0][1])

    return {
        "prediction": prediction,
        "prediction_label": LABEL_NAMES[prediction],
        "survival_probability": probability,
        "features": features,
    }
