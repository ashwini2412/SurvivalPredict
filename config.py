"""Central configuration for the Titanic Survival Prediction project.

Every module reads paths, constants and domain ranges from this file so that
there is exactly one place to change when the project moves or the pipeline
parameters change.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Repository layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# ---------------------------------------------------------------------------
# Artifact file names
# ---------------------------------------------------------------------------
PREPROCESSOR_FILE = "preprocessor.joblib"
MODEL_FILE = "best_model.joblib"
METADATA_FILE = "model_metadata.joblib"
X_TRAIN_FILE = "X_train.csv"
Y_TRAIN_FILE = "y_train.csv"
X_TEST_FILE = "X_test.csv"
Y_TEST_FILE = "y_test.csv"
MANIFEST_FILE = "manifest.json"

# ---------------------------------------------------------------------------
# Pipeline constants, unchanged from the notebooks
# ---------------------------------------------------------------------------
RANDOM_STATE = 42          # single source of truth for stochastic operations
TEST_SIZE = 0.20           # hold-out partition share (notebook 01)
TARGET = "Survived"        # label column name
CV_FOLDS = 5               # stratified folds used in training and evaluation

# ---------------------------------------------------------------------------
# Raw feature pool as defined in 01_data_processing.ipynb (section 10.1).
# The fitted preprocessor selects columns by name from this pool.
# ---------------------------------------------------------------------------
FEATURE_COLUMNS = [
    "Age", "Fare", "Pclass", "HasCabin", "Sex", "Embarked", "Title", "FamilyGroup",
]
NUMERIC_COLUMNS = ["Age", "Fare", "Pclass", "HasCabin"]
CATEGORICAL_COLUMNS = ["Sex", "Embarked", "Title", "FamilyGroup"]

# Encoded columns produced by the fitted preprocessor, in output order.
ENCODED_FEATURE_NAMES = [
    "Age_Imputed", "Fare_Log", "Pclass", "HasCabin",
    "Sex_male", "Embarked_Q", "Embarked_S",
    "Title_Miss", "Title_Mr", "Title_Mrs", "Title_Rare",
    "FamilyGroup_Large", "FamilyGroup_Small",
]

# ---------------------------------------------------------------------------
# Domain ranges used for input validation in the Streamlit application
# ---------------------------------------------------------------------------
PCLASS_VALUES = [1, 2, 3]
SEX_VALUES = ["male", "female"]
EMBARKED_VALUES = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
TITLE_VALUES = ["Mr", "Mrs", "Miss", "Master", "Rare"]
FAMILY_GROUP_VALUES = ["Alone", "Small", "Large"]

AGE_RANGE = (0.0, 100.0)
FARE_RANGE = (0.0, 600.0)
SIBSP_RANGE = (0, 10)
PARCH_RANGE = (0, 10)

# ---------------------------------------------------------------------------
# Class labels
# ---------------------------------------------------------------------------
LABEL_DID_NOT_SURVIVE = 0
LABEL_SURVIVED = 1
LABEL_NAMES = {0: "Did not survive", 1: "Survived"}

# Metrics reported consistently across training and evaluation
SCORING_METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
