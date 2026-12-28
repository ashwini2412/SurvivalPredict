"""Titanic Survival Prediction - Streamlit application.

Professional inference interface for the pipeline produced by the three
project notebooks:

- 01_data_processing: preprocessing pipeline (preprocessor.joblib)
- 02_model_training:  tuned classifier (best_model.joblib, model_metadata.joblib)
- 03_model_evaluation: independent test-set evaluation

The application loads the saved artifacts and never retrains or retunes.
"""

import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import config
from evaluation import evaluate_on_test
from preprocessing import extract_title
from utils import (
    build_feature_frame,
    load_model,
    load_metadata,
    load_preprocessor,
    predict_passenger,
    validate_passenger,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY = "#4F81BD"
ACCENT = "#C0504D"

st.markdown(
    """
    <style>
        .main-header {font-size: 1.9rem; font-weight: 700; color: #1f3b57;
                      border-bottom: 3px solid #4F81BD; padding-bottom: 0.4rem;}
        .section-header {font-size: 1.15rem; font-weight: 600; color: #1f3b57;
                         margin-top: 1rem;}
        .prediction-box {padding: 1.4rem 1.8rem; border-radius: 0.6rem; margin: 0.6rem 0;}
        .prediction-survived {background-color: #e8f2e8; border-left: 6px solid #4a7c4a;}
        .prediction-not-survived {background-color: #f7e8e8; border-left: 6px solid #c0504d;}
        .metric-note {color: #5a6b7b; font-size: 0.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Artifact loading (cached)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading model artifacts")
def load_artifacts():
    """Load the preprocessor, the trained model and the metadata bundle."""
    preprocessor = load_preprocessor(config.ARTIFACTS_DIR / config.PREPROCESSOR_FILE)
    model = load_model(config.ARTIFACTS_DIR / config.MODEL_FILE)
    metadata = load_metadata(config.ARTIFACTS_DIR / config.METADATA_FILE)
    return preprocessor, model, metadata


@st.cache_data(show_spinner="Loading training data reference")
def load_training_reference():
    """Load the encoded training data for distribution comparisons."""
    X_train = pd.read_csv(config.ARTIFACTS_DIR / config.X_TRAIN_FILE)
    y_train = pd.read_csv(config.ARTIFACTS_DIR / config.Y_TRAIN_FILE).squeeze("columns")
    return X_train, y_train


@st.cache_data(show_spinner="Running test-set evaluation")
def load_test_evaluation():
    """Evaluate the saved model once on the untouched test set."""
    X_test = pd.read_csv(config.ARTIFACTS_DIR / config.X_TEST_FILE)
    y_test = pd.read_csv(config.ARTIFACTS_DIR / config.Y_TEST_FILE).squeeze("columns")
    return evaluate_on_test(model, X_test, y_test), len(y_test)


try:
    preprocessor, model, metadata = load_artifacts()
except Exception as error:  # fail loudly and helpfully if artifacts are missing
    st.error("The model artifacts could not be loaded. Verify that the artifacts "
             "directory contains preprocessor.joblib, best_model.joblib and "
             f"model_metadata.joblib. Details: {error}")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("Titanic Survival Prediction")
st.sidebar.caption("End-to-end machine learning pipeline: preprocessing, "
                   "training and evaluation, packaged for inference.")

page = st.sidebar.radio(
    "Navigation",
    ["Survival Prediction", "Model Information", "Test-Set Evaluation", "Feature Reference"],
    label_visibility="collapsed",
)

st.sidebar.divider()
st.sidebar.caption(f"Model: {metadata['model_name']}")
st.sidebar.caption(f"Cross-validated accuracy: "
                   f"{metadata['cv_metrics_mean']['accuracy']:.1%}")

# ---------------------------------------------------------------------------
# Page 1: Survival Prediction
# ---------------------------------------------------------------------------
if page == "Survival Prediction":
    st.markdown('<div class="main-header">Passenger Survival Prediction</div>',
                unsafe_allow_html=True)
    st.write("Enter passenger details. The record is validated, transformed with "
             "the exact preprocessing pipeline from notebook 01 and scored with "
             "the tuned model from notebook 02.")

    col_left, col_right = st.columns([2, 3])

    with col_left:
        st.markdown('<div class="section-header">Passenger details</div>',
                    unsafe_allow_html=True)

        name = st.text_input("Full name (optional, used to derive the title)",
                             placeholder="e.g. Doe, Mr. John")
        pclass = st.selectbox("Passenger class", config.PCLASS_VALUES,
                              format_func=lambda v: f"Class {v}")
        sex = st.radio("Sex", config.SEX_VALUES, horizontal=True)
        age = st.number_input("Age (years, leave 0 if unknown)",
                              min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("Ticket fare (pounds)",
                               min_value=0.0, max_value=600.0, value=30.0, step=0.5)
        sibsp = st.number_input("Siblings or spouses aboard",
                                min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("Parents or children aboard",
                                min_value=0, max_value=10, value=0, step=1)
        embarked = st.selectbox("Port of embarkation",
                                list(config.EMBARKED_VALUES.keys()),
                                format_func=lambda v: f"{v} - {config.EMBARKED_VALUES[v]}")
        has_cabin = st.checkbox("Cabin recorded on the ticket")

        derived_title = extract_title(name)
        title = derived_title if derived_title in config.TITLE_VALUES else (
            "Mr" if sex == "male" else "Mrs")
        if not derived_title:
            title = st.selectbox("Title (used when the name is not provided)",
                                 config.TITLE_VALUES,
                                 index=config.TITLE_VALUES.index(
                                     "Mr" if sex == "male" else "Mrs"))

    passenger = {
        "Name": name,
        "Pclass": pclass,
        "Sex": sex,
        "Age": age if age > 0 else np.nan,
        "Fare": fare,
        "SibSp": int(sibsp),
        "Parch": int(parch),
        "Embarked": embarked,
        "HasCabin": int(has_cabin),
        "Title": title,
    }

    with col_right:
        st.markdown('<div class="section-header">Prediction</div>',
                    unsafe_allow_html=True)

        if st.button("Predict survival probability", type="primary",
                     use_container_width=True):
            errors = validate_passenger(passenger)
            if errors:
                st.error("Input validation failed: " + " ".join(errors))
            else:
                try:
                    result = predict_passenger(preprocessor, model, passenger)
                except Exception as error:
                    st.error(f"The prediction failed. Details: {error}")
                else:
                    probability = result["survival_probability"]
                    survived = result["prediction"] == config.LABEL_SURVIVED

                    css = ("prediction-survived" if survived
                           else "prediction-not-survived")
                    heading = ("PASSENGER LIKELY SURVIVED" if survived
                               else "PASSENGER LIKELY DID NOT SURVIVE")
                    st.markdown(
                        f'<div class="prediction-box {css}">'
                        f'<div style="font-size:1.05rem;font-weight:700;">{heading}</div>'
                        f'<div style="font-size:2.4rem;font-weight:800;">'
                        f'{probability:.1%} survival probability</div>'
                        f'</div>', unsafe_allow_html=True)
                    st.progress(probability, text=f"Model confidence: {probability:.1%}")

                    # Engineered features actually fed to the model
                    st.markdown('<div class="section-header">Engineered features '
                                'sent to the model</div>', unsafe_allow_html=True)
                    st.dataframe(result["features"].T.rename(columns={0: "Value"}),
                                 use_container_width=True)

                    # Probability gauge against the training age distribution
                    X_train_ref, _ = load_training_reference()
                    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))

                    axes[0].barh(["Did not survive", "Survived"],
                                 [1 - probability, probability],
                                 color=[ACCENT, PRIMARY])
                    axes[0].set_xlim(0, 1)
                    axes[0].set_title("Predicted probability by class")
                    for i, value in enumerate([1 - probability, probability]):
                        axes[0].text(value + 0.01, i, f"{value:.1%}", va="center",
                                     fontsize=9)

                    age_value = passenger["Age"]
                    if not np.isnan(age_value):
                        axes[1].hist(X_train_ref["Age_Imputed"], bins=25,
                                     color=PRIMARY, alpha=0.65)
                        axes[1].axvline(age_value, color=ACCENT, linewidth=2)
                        axes[1].set_title("Passenger age vs training distribution")
                        axes[1].set_xlabel("Standardised age")
                    else:
                        axes[1].text(0.5, 0.5, "Age not provided",
                                     ha="center", va="center")
                        axes[1].axis("off")
                    st.pyplot(fig)
                    plt.close(fig)
        else:
            st.info("Set the passenger details and press the prediction button.")

    st.divider()
    st.caption("Decision threshold: 0.50. The model is the tuned SVM selected in "
               "notebook 02; no retraining occurs in this application.")

# ---------------------------------------------------------------------------
# Page 2: Model Information
# ---------------------------------------------------------------------------
elif page == "Model Information":
    st.markdown('<div class="main-header">Model Information</div>', unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Selected model", metadata["model_name"])
    col_b.metric("Cross-validated accuracy",
                 f"{metadata['cv_metrics_mean']['accuracy']:.1%}")
    col_c.metric("Cross-validated ROC-AUC",
                 f"{metadata['cv_metrics_mean']['roc_auc']:.3f}")

    st.markdown('<div class="section-header">Best hyperparameters</div>',
                unsafe_allow_html=True)
    st.code(json.dumps(metadata["best_params"], indent=2), language="json")

    st.markdown('<div class="section-header">Cross-validated metrics</div>',
                unsafe_allow_html=True)
    cv_table = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
        "Mean (5-fold CV)": [metadata["cv_metrics_mean"][m] for m in
                             ["accuracy", "precision", "recall", "f1", "roc_auc"]],
    }).set_index("Metric")
    st.dataframe(cv_table.style.format("{:.4f}"), use_container_width=True)

    st.markdown('<div class="section-header">Model comparison during training</div>',
                unsafe_allow_html=True)
    all_results = metadata["all_model_cv_results"]
    comparison = pd.DataFrame({
        "Accuracy": all_results["accuracy"],
        "F1-score": all_results["f1"],
        "ROC-AUC": all_results["roc_auc"],
    }).sort_values("Accuracy", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    positions = np.arange(len(comparison))
    width = 0.25
    ax.bar(positions - width, comparison["Accuracy"], width, label="Accuracy",
           color=PRIMARY)
    ax.bar(positions, comparison["F1-score"], width, label="F1-score", color="#DD8452")
    ax.bar(positions + width, comparison["ROC-AUC"], width, label="ROC-AUC",
           color="#55A868")
    ax.set_xticks(positions)
    ax.set_xticklabels(comparison.index, rotation=15, ha="right")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Cross-validated performance of all candidate models")
    ax.legend(loc="lower right")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown('<div class="section-header">Pipeline provenance</div>',
                unsafe_allow_html=True)
    st.write(f"- Trained on: {metadata['trained_on']}")
    st.write(f"- Cross-validation strategy: {metadata['cv_strategy']}")
    st.write(f"- Library versions: {json.dumps(metadata['library_versions'])}")

# ---------------------------------------------------------------------------
# Page 3: Test-Set Evaluation
# ---------------------------------------------------------------------------
elif page == "Test-Set Evaluation":
    st.markdown('<div class="main-header">Independent Test-Set Evaluation</div>',
                unsafe_allow_html=True)
    st.write("Reproduces the evaluation of 03_model_evaluation.ipynb on the "
             "held-out test set, which was never used during training or tuning.")

    evaluation, n_test = load_test_evaluation()

    metric_cols = st.columns(5)
    for column, (metric_name, value) in zip(metric_cols, evaluation["metrics"].items()):
        column.metric(metric_name, f"{value:.4f}")
    st.caption(f"Evaluated on {n_test} unseen passengers.")

    st.markdown('<div class="section-header">Confusion matrix</div>',
                unsafe_allow_html=True)
    cm = evaluation["confusion"]
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    image = ax.imshow(cm["matrix"], cmap="Blues")
    ax.set_xticks([0, 1], labels=["Predicted 0", "Predicted 1"])
    ax.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm["matrix"][i, j]), ha="center", va="center",
                    fontsize=14, fontweight="bold",
                    color="white" if cm["matrix"][i, j] > cm["matrix"].max() / 2 else "black")
    fig.colorbar(image, ax=ax, fraction=0.046)
    ax.set_title("Confusion matrix (test set)")
    st.pyplot(fig)
    plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="section-header">Classification report</div>',
                    unsafe_allow_html=True)
        st.code(evaluation["report"], language="text")
    with right:
        st.markdown('<div class="section-header">ROC curve</div>',
                    unsafe_allow_html=True)
        roc = evaluation["roc"]
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        ax.plot(roc["fpr"], roc["tpr"], color=ACCENT, linewidth=2,
                label=f"AUC = {roc['auc']:.4f}")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC curve (test set)")
        ax.legend(loc="lower right")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown('<div class="section-header">Threshold sensitivity</div>',
                unsafe_allow_html=True)
    st.dataframe(evaluation["thresholds"].style.format("{:.4f}"),
                 use_container_width=True)
    st.caption("The saved model operates at a 0.50 threshold. The table is shown "
               "for analysis only; the artifact is never modified here.")

# ---------------------------------------------------------------------------
# Page 4: Feature Reference
# ---------------------------------------------------------------------------
else:
    st.markdown('<div class="main-header">Feature Reference</div>', unsafe_allow_html=True)
    st.write("The model consumes thirteen encoded features produced by the "
             "preprocessing pipeline. The table below documents each feature and "
             "its role in the model.")

    feature_dictionary = pd.DataFrame({
        "Model feature": config.ENCODED_FEATURE_NAMES,
        "Source": (["Age (hierarchical imputation)"] + ["Fare (log1p)"] +
                   ["Pclass (ordinal)"] + ["HasCabin (flag)"] +
                   ["Sex (one-hot)"] * 1 + ["Embarked (one-hot)"] * 2 +
                   ["Title (one-hot)"] * 4 + ["FamilyGroup (one-hot)"] * 2),
        "Treatment": (["Group-median imputation, standardised"] +
                      ["Log transform, standardised"] +
                      ["Standardised"] + ["Pass-through 0/1 flag"] +
                      ["One-hot, reference level dropped"] * 9),
    })
    st.dataframe(feature_dictionary, use_container_width=True, hide_index=True)

    X_train_ref, y_train_ref = load_training_reference()
    st.markdown('<div class="section-header">Training feature distributions</div>',
                unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    axes[0].hist(X_train_ref["Fare_Log"], bins=25, color=PRIMARY, alpha=0.8)
    axes[0].set_title("Fare_Log (standardised log fare)")
    survival_by_sex = pd.concat([X_train_ref, y_train_ref], axis=1) \
        .groupby("Sex_male")["Survived"].mean()
    axes[1].bar(["Female", "Male"], survival_by_sex.values, color=[PRIMARY, ACCENT])
    axes[1].set_title("Training survival rate by sex")
    axes[1].set_ylim(0, 1)
    survival_by_class = pd.concat([X_train_ref, y_train_ref], axis=1) \
        .groupby("Pclass")["Survived"].mean()
    axes[2].bar(["Class 3", "Class 2", "Class 1"], survival_by_class.sort_index().values,
                color=PRIMARY)
    axes[2].set_title("Training survival rate by class")
    axes[2].set_ylim(0, 1)
    st.pyplot(fig)
    plt.close(fig)

    st.info("Raw passenger fields are engineered into these features at inference "
            "time: Title comes from the name, HasCabin from the cabin flag and "
            "FamilyGroup from the numbers of siblings, spouses, parents and "
            "children aboard.")
