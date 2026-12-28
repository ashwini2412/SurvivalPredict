"""Preprocessing module.

Contains the exact preprocessing logic of 01_data_processing.ipynb:

- ``HierarchicalAgeImputer``: the custom three-level group-median age imputer,
  copied verbatim from the notebook so that the serialized
  ``preprocessor.joblib`` artifact can be reconstructed faithfully.
- ``build_preprocessor``: the ColumnTransformer factory used to create the
  artifact (numeric branches for age, fare and class, pass-through cabin flag,
  one-hot encoding with the first level dropped for categoricals).
- Feature engineering helpers that turn raw passenger records into the
  eight-column raw feature pool expected by the fitted preprocessor.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from config import CATEGORICAL_COLUMNS

# Title extraction regex, identical to the notebook implementation
TITLE_PATTERN = r",\s*([^.]*)\."
KNOWN_TITLES = ("Mr", "Mrs", "Miss", "Master")


class HierarchicalAgeImputer(BaseEstimator, TransformerMixin):
    """Impute missing ages using a three-level hierarchy of group medians.

    Level 1: median age within (group_columns), e.g. (Sex, Pclass, Title)
    Level 2: median age within (coarse_columns), e.g. (Sex, Pclass)
    Level 3: the global median of the training data

    All medians are learned in fit() from the data passed to it, so when the
    transformer lives inside a Pipeline that is fitted on the training
    partition, no test information can enter the imputation.
    """

    def __init__(self, age_column="Age", group_columns=("Sex", "Pclass", "Title"),
                 coarse_columns=("Sex", "Pclass")):
        self.age_column = age_column
        self.group_columns = group_columns
        self.coarse_columns = coarse_columns

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.columns_ = list(frame.columns)
        self.global_median_ = float(frame[self.age_column].median())
        self.fine_map_ = (frame.groupby(list(self.group_columns))[self.age_column]
                          .median().to_dict())
        self.coarse_map_ = (frame.groupby(list(self.coarse_columns))[self.age_column]
                            .median().to_dict())
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        ages = frame[self.age_column].to_numpy(dtype=float).copy()
        missing = np.isnan(ages)

        if missing.any():
            fine_keys = list(zip(*[frame[c] for c in self.group_columns]))
            coarse_keys = list(zip(*[frame[c] for c in self.coarse_columns]))
            fine_values = np.array([self.fine_map_.get(key, np.nan) for key in fine_keys],
                                   dtype=float)
            coarse_values = np.array([self.coarse_map_.get(key, np.nan) for key in coarse_keys],
                                     dtype=float)

            # Level 1, then level 2, then a final global fallback
            ages = np.where(missing, fine_values, ages)
            still_missing = np.isnan(ages)
            ages = np.where(still_missing, coarse_values, ages)
            still_missing = np.isnan(ages)
            ages = np.where(still_missing, self.global_median_, ages)

        return ages.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["Age_Imputed"], dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Assemble every preprocessing decision of notebook 01 into one object.

    Numeric branch : hierarchical age imputation + standardisation; log1p +
                     standardisation for fare; standardisation for class; the
                     cabin flag passes through.
    Categorical    : one-hot encoding with the first level of each feature
                     dropped.
    """
    age_branch = Pipeline([
        ("impute", HierarchicalAgeImputer()),
        ("scale", StandardScaler()),
    ])
    fare_branch = Pipeline([
        ("log1p", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
    ])
    pclass_branch = Pipeline([("scale", StandardScaler())])
    categorical_branch = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("age", age_branch, ["Age", "Sex", "Pclass", "Title"]),
            ("fare", fare_branch, ["Fare"]),
            ("pclass", pclass_branch, ["Pclass"]),
            ("cabin", "passthrough", ["HasCabin"]),
            ("categorical", categorical_branch, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def encoded_feature_names(preprocessor: ColumnTransformer) -> list:
    """Readable names for the columns the preprocessor outputs, in output order."""
    onehot = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
    categorical_names = list(onehot.get_feature_names_out(CATEGORICAL_COLUMNS))
    return ["Age_Imputed", "Fare_Log", "Pclass", "HasCabin"] + categorical_names


def extract_title(name: str) -> str:
    """Extract the social title from a full passenger name.

    Returns one of Mr, Mrs, Miss, Master, or Rare for any other honorific,
    matching the five-level grouping used in notebook 01.
    """
    if not name or not str(name).strip():
        return ""
    raw = str(name).split(",")[-1].split(".")[0].strip()
    return raw if raw in KNOWN_TITLES else "Rare"


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive the engineered raw features from raw passenger columns.

    Adds Title (from Name), HasCabin (from Cabin) and FamilyGroup (from
    SibSp and Parch). Works on a copy; the input frame is not modified.
    """
    data = frame.copy()

    if "Title" not in data.columns:
        data["Title"] = data.get("Name", pd.Series([""] * len(data))).apply(extract_title)

    if "HasCabin" not in data.columns:
        if "Cabin" in data.columns:
            data["HasCabin"] = data["Cabin"].notna().astype(int)
        else:
            data["HasCabin"] = 0

    if "FamilyGroup" not in data.columns:
        family_size = data["SibSp"] + data["Parch"] + 1
        data["FamilyGroup"] = pd.cut(
            family_size, bins=[0, 1, 4, 20], labels=["Alone", "Small", "Large"]
        ).astype(str)

    return data
