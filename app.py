import json
from decimal import Decimal
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.datasets import load_breast_cancer

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "best_model"

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🧪",
    layout="wide"
)
st.title("Breast Cancer Classification")
st.caption("Programming for AI · Project 3 · PyTorch + MLflow")
st.info(
    "Educational demonstration using dataset features. "
    "This model is not for medical diagnosis."
)

required_files = [
    OUTPUT / "model" / "MLmodel",
    OUTPUT / "scaler.joblib",
    OUTPUT / "results.json",
    OUTPUT / "features.json"
]

if not all(path.is_file() for path in required_files):
    st.error("Trained model files are missing. Run python train.py first.")
    st.stop()

results = json.loads((OUTPUT / "results.json").read_text())
features = json.loads((OUTPUT / "features.json").read_text())


@st.cache_resource
def load_artifacts(use_tracking_store):
    # Load the winning MLflow model. Use the exported copy if needed.
    warning = None
    if use_tracking_store:
        try:
            mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
            model = mlflow.pytorch.load_model(
                results["model_uri"], map_location="cpu"
            )
            source = "MLflow tracking store"
        except Exception:
            warning = "Local MLflow run could not be loaded. Using the exported model."
            model = mlflow.pytorch.load_model(
                str(OUTPUT / "model"), map_location="cpu"
            )
            source = "Exported MLflow model"
    else:
        model = mlflow.pytorch.load_model(
            str(OUTPUT / "model"), map_location="cpu"
        )
        source = "Exported MLflow model"

    model.eval()
    scaler = joblib.load(OUTPUT / "scaler.joblib")
    return model, scaler, source, warning


@st.cache_data
def get_feature_ranges(feature_names):
    # Dataset ranges are UI limits, not clinically valid limits.
    dataset = load_breast_cancer()
    if list(dataset.feature_names) != list(feature_names):
        raise ValueError("Dataset feature order does not match the trained model.")

    ranges = []
    for column in dataset.data.T:
        minimum = float(column.min())
        maximum = float(column.max())
        decimals = max(
            1,
            max(
                -Decimal(str(float(value))).as_tuple().exponent
                for value in column
            )
        )
        ranges.append((minimum, maximum, 10.0 ** -decimals, decimals))

    return ranges


DESCRIPTIONS = {
    "radius": "Size of the cell nucleus.",
    "texture": "Variation in texture.",
    "perimeter": "Length of the cell nucleus boundary.",
    "area": "Area enclosed by the boundary.",
    "smoothness": "Local variation in radius lengths.",
    "compactness": "Compactness of the shape.",
    "concavity": "Severity of inward curves along the boundary.",
    "concave points": "Number of inward-curving portions of the boundary.",
    "symmetry": "Symmetry of the shape.",
    "fractal dimension": "Complexity of the boundary."
}

feature_names = features["feature_names"]
feature_ranges = get_feature_ranges(feature_names)

st.sidebar.header("Model information")
has_store = (ROOT / "mlruns").is_dir()
use_store = st.sidebar.checkbox(
    "Load directly from local MLflow run",
    value=has_store,
    disabled=not has_store
)

model, scaler, source, warning = load_artifacts(use_store)
st.sidebar.caption("Model source: " + source)
st.sidebar.code(results["model_uri"])
if warning:
    st.sidebar.warning(warning)

prediction_tab, results_tab = st.tabs(
    ["Live prediction", "Experiment results"]
)


def reset_values():
    selected = st.session_state["sample_choice"]
    for i, value in enumerate(features["examples"][selected]):
        st.session_state[f"feature_{i}"] = float(value)


with prediction_tab:
    st.subheader("Live prediction")
    st.write("Choose a real dataset sample or adjust the features. Results update automatically.")

    sample_col, reset_col = st.columns([3, 1])

    with sample_col:
        example = st.selectbox(
            "Start with a real test sample",
            list(features["examples"]),
            key="sample_choice",
            on_change=reset_values
        )

    with reset_col:
        st.button(
            "Reset all values",
            on_click=reset_values,
            use_container_width=True
        )

    defaults = features["examples"][example]

    for i, value in enumerate(defaults):
        key = f"feature_{i}"
        if key not in st.session_state:
            st.session_state[key] = float(value)

    # Reserve space near the top for the automatically updated result.
    prediction_result = st.container()

    st.subheader("Input features")
    st.caption(
        "The slider ranges are taken from the dataset. "
        "Independently edited values may not describe a realistic sample."
    )

    groups = [
        ("Mean features — average measurements", 0, 10),
        ("Error features — standard errors", 10, 20),
        ("Worst features — mean of the three largest measurements", 20, 30)
    ]

    values = [0.0] * len(feature_names)

    for group_title, start, end in groups:
        with st.expander(group_title, expanded=(start == 0)):
            columns = st.columns(2)

            for i in range(start, end):
                name = feature_names[i]
                minimum, maximum, step, decimals = feature_ranges[i]
                base_name = (
                    name.removeprefix("mean ")
                    .removeprefix("worst ")
                    .removesuffix(" error")
                )

                with columns[(i - start) % 2]:
                    values[i] = st.slider(
                        name.title(),
                        min_value=minimum,
                        max_value=maximum,
                        step=step,
                        format=f"%.{decimals}f",
                        key=f"feature_{i}",
                        help=DESCRIPTIONS.get(base_name, "")
                    )

    # Apply the same scaler and trained model used during testing.
    raw = np.asarray([values], dtype=np.float64)

    with prediction_result:
        st.subheader("Prediction result")

        if not np.isfinite(raw).all():
            st.error("All input features must be finite numbers.")
        else:
            scaled = scaler.transform(raw)
            tensor = torch.tensor(scaled, dtype=torch.float32)

            with torch.no_grad():
                malignant = float(torch.sigmoid(model(tensor)).item())

            if not np.isfinite(malignant):
                st.error("The model returned an invalid score.")
            else:
                benign = 1.0 - malignant
                label = "Malignant" if malignant >= 0.5 else "Benign"

                if label == "Benign":
                    st.success("Predicted dataset label: Benign")
                else:
                    st.error("Predicted dataset label: Malignant")

                benign_col, malignant_col = st.columns(2)
                with benign_col:
                    st.metric("Benign score", f"{benign:.4%}")
                    st.progress(benign)
                with malignant_col:
                    st.metric("Malignant score", f"{malignant:.4%}")
                    st.progress(malignant)

                st.caption(
                    "Decision threshold: 50% malignant score. "
                    "These are model scores, not clinical risk estimates. "
                    "Displayed percentages are rounded."
                )


with results_tab:
    st.subheader("Best validation run")
    a, b, c, d = st.columns(4)

    a.metric("Test accuracy", f"{results['test_accuracy']:.2%}")
    b.metric("Best validation loss", f"{results['best_val_loss']:.4f}")
    c.metric("Best epoch", results["best_epoch"])
    d.metric("Hyperparameter runs", results["number_of_runs"])

    st.write("Chosen parameters:", {
        "Learning rate": results["learning_rate"],
        "Batch size": results["batch_size"],
        "Hidden neurons": results["hidden_size"]
    })

    st.image(
        str(OUTPUT / "loss_curve.png"),
        caption="Loss curves of the winning experiment."
    )

    evidence = results["overfitting_example"]

    if evidence:
        st.write(
            f"Possible overfitting: between epochs {evidence['best_epoch']} "
            f"and {evidence['later_epoch']}, training loss decreased while "
            "validation loss increased. Early stopping restored the best checkpoint."
        )
    else:
        st.write(
            "No later epoch met the defined overfitting pattern in this run. "
            "Dropout and early stopping were used to reduce overfitting risk."
        )

    st.subheader("Compare all runs")
    st.dataframe(
        pd.read_csv(OUTPUT / "run_comparison.csv"),
        use_container_width=True
    )

    st.subheader("Test confusion matrix")
    st.dataframe(
        pd.DataFrame(
            results["confusion_matrix"],
            index=["Actual benign", "Actual malignant"],
            columns=["Predicted benign", "Predicted malignant"]
        )
    )
