import copy
import itertools
import json
import random
import shutil
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from model import CancerModel, show_shapes

ROOT = Path(__file__).resolve().parent
TRACKING_DIR = ROOT / "mlruns"
OUTPUT_DIR = ROOT / "best_model"
SEED = 42
MAX_EPOCHS = 100
PATIENCE = 12
DROPOUT = 0.2

# Two options for each hyperparameter = 2 * 2 * 2 = 8 experiments.
LEARNING_RATES = [0.001, 0.01]
BATCH_SIZES = [16, 32]
HIDDEN_SIZES = [16, 32]


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def make_dataset(x, y):
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
    return TensorDataset(x, y)


def prepare_data():
    data = load_breast_cancer()
    x = data.data
    # Original sklearn labels: 0 malignant, 1 benign. Flip for our model.
    y = 1 - data.target  # 1 = malignant, 0 = benign

    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, random_state=SEED, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    # Fit preprocessing on training data only: avoid data leakage.
    scaler = StandardScaler()
    train_data = make_dataset(scaler.fit_transform(x_train), y_train)
    val_data = make_dataset(scaler.transform(x_val), y_val)
    test_data = make_dataset(scaler.transform(x_test), y_test)

    # Real dataset examples, for demonstrating the prediction app.
    examples = {}
    for label, name in [(0, "Benign"), (1, "Malignant")]:
        index = int(np.flatnonzero(y_test == label)[0])
        examples[name] = x_test[index].tolist()

    return train_data, val_data, test_data, scaler, list(data.feature_names), examples


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total_loss = 0.0

    for x, y in loader:
        optimizer.zero_grad()           # Clear previous gradients.
        logits = model(x)               # Forward pass.
        loss = loss_fn(logits, y)       # Compare outputs with labels.
        loss.backward()                 # Calculate gradients.
        optimizer.step()                # Update model weights.
        total_loss += loss.item() * len(x)

    return total_loss / len(loader.dataset)


def evaluate(model, loader, loss_fn):
    model.eval()  # Disable dropout.
    total_loss = 0.0
    predictions = []
    labels = []

    with torch.no_grad():  # Validation/test do not need gradients.
        for x, y in loader:
            logits = model(x)
            loss = loss_fn(logits, y)
            total_loss += loss.item() * len(x)

            probabilities = torch.sigmoid(logits)
            prediction = (probabilities >= 0.5).int()
            predictions.extend(prediction.flatten().tolist())
            labels.extend(y.int().flatten().tolist())

    accuracy = accuracy_score(labels, predictions)
    return total_loss / len(loader.dataset), float(accuracy), labels, predictions


def plot_loss(history, best_epoch):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history["epoch"], history["train_loss"], label="Training loss")
    ax.plot(history["epoch"], history["val_loss"], label="Validation loss")
    ax.axvline(best_epoch, linestyle="--", color="gray", label="Best checkpoint")
    ax.set(xlabel="Epoch", ylabel="BCE loss", title="Training vs Validation Loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def run_experiment(train_data, val_data, learning_rate, batch_size, hidden_size):
    set_seed()
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    model = CancerModel(hidden_size, DROPOUT)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    run_name = f"lr_{learning_rate}_batch_{batch_size}_hidden_{hidden_size}"
    best_val_loss = float("inf")
    best_weights = None
    best_epoch = 0
    best_val_accuracy = 0.0
    wait = 0
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_accuracy": []}

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "hidden_size": hidden_size,
            "max_epochs": MAX_EPOCHS,
            "dropout": DROPOUT,
            "patience": PATIENCE,
            "optimizer": "Adam",
            "loss": "BCEWithLogitsLoss",
            "seed": SEED,
            "train_samples": len(train_data),
            "val_samples": len(val_data),
        })

        for epoch in range(1, MAX_EPOCHS + 1):
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
            val_loss, val_accuracy, _, _ = evaluate(model, val_loader, loss_fn)

            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)

            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }, step=epoch)

            # Early stopping: remember the best validation checkpoint.
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_val_accuracy = val_accuracy
                best_weights = copy.deepcopy(model.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break

            if epoch == 1 or epoch % 10 == 0:
                print(f"  Epoch {epoch:3d}: train={train_loss:.4f}, "
                      f"val={val_loss:.4f}, val_acc={val_accuracy:.2%}")

        model.load_state_dict(best_weights)
        model.eval()
        mlflow.log_metrics({
            "best_val_loss": best_val_loss,
            "best_val_accuracy": best_val_accuracy,
            "best_epoch": best_epoch,
            "epochs_trained": len(history["epoch"])
        })

        fig = plot_loss(history, best_epoch)
        mlflow.log_figure(fig, "loss_curve.png")
        plt.close(fig)
        mlflow.log_dict(history, "loss_history.json")

        # TorchScript makes the trained PyTorch model portable.
        scripted_model = torch.jit.trace(model, torch.zeros(1, 30))
        mlflow.pytorch.log_model(
            scripted_model, artifact_path="model",
            pip_requirements=["torch==2.6.0", "mlflow==2.22.0"]
        )

        result = {
            "run_id": run.info.run_id,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "hidden_size": hidden_size,
            "best_val_loss": best_val_loss,
            "best_val_accuracy": best_val_accuracy,
            "best_epoch": best_epoch,
            "epochs_trained": len(history["epoch"])
        }
        return result, history


def main():
    set_seed()
    torch.set_num_threads(1)
    mlflow.set_tracking_uri(TRACKING_DIR.as_uri())
    mlflow.set_experiment("Breast Cancer Classification")

    train_data, val_data, test_data, scaler, feature_names, examples = prepare_data()
    print(f"Dataset split: train={len(train_data)}, validation={len(val_data)}, "
          f"test={len(test_data)}")

    results = []
    histories = {}
    grid = list(itertools.product(LEARNING_RATES, BATCH_SIZES, HIDDEN_SIZES))

    for number, (lr, batch, hidden) in enumerate(grid, 1):
        print(f"\nRun {number}/{len(grid)}: LR={lr}, Batch={batch}, Hidden={hidden}")
        result, history = run_experiment(train_data, val_data, lr, batch, hidden)
        results.append(result)
        histories[result["run_id"]] = history

    # Select using validation loss, never test accuracy.
    best = min(results, key=lambda r: r["best_val_loss"])
    run_id = best["run_id"]
    history = histories[run_id]
    model_uri = f"runs:/{run_id}/model"

    # Load the actual MLflow-logged model for the final test.
    model = mlflow.pytorch.load_model(model_uri, map_location="cpu")
    test_loader = DataLoader(test_data, batch_size=best["batch_size"])
    test_loss, test_accuracy, y_true, y_pred = evaluate(
        model, test_loader, nn.BCEWithLogitsLoss()
    )

    # Evidence of possible overfitting: after the best validation epoch,
    # find the clearest epoch with lower training loss but higher validation loss.
    i = best["best_epoch"] - 1
    evidence = max(
        (j for j in range(i + 1, len(history["epoch"]))
         if history["train_loss"][j] < history["train_loss"][i]
         and history["val_loss"][j] > history["val_loss"][i]),
        key=lambda j: history["val_loss"][j], default=None
    )

    summary = {
        **best,
        "model_uri": model_uri,
        "number_of_runs": len(grid),
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "test_samples": len(test_data),
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "overfitting_example": None if evidence is None else {
            "best_epoch": best["best_epoch"],
            "later_epoch": history["epoch"][evidence],
            "best_epoch_train_loss": history["train_loss"][i],
            "later_train_loss": history["train_loss"][evidence],
            "best_epoch_val_loss": history["val_loss"][i],
            "later_val_loss": history["val_loss"][evidence]
        }
    }

    # Save artifacts in the winning run. Test results belong only to this run.
    OUTPUT_DIR.mkdir(exist_ok=True)
    joblib.dump(scaler, OUTPUT_DIR / "scaler.joblib")
    (OUTPUT_DIR / "features.json").write_text(
        json.dumps({"feature_names": feature_names, "examples": examples}, indent=2)
    )
    (OUTPUT_DIR / "results.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(results).sort_values("best_val_loss").to_csv(
        OUTPUT_DIR / "run_comparison.csv", index=False
    )

    fig = plot_loss(history, best["best_epoch"])
    fig.savefig(OUTPUT_DIR / "loss_curve.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(history).to_csv(OUTPUT_DIR / "loss_history.csv", index=False)

    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("selected_best", "true")
        mlflow.log_metrics({"test_loss": test_loss, "test_accuracy": test_accuracy})
        for filename in ["scaler.joblib", "features.json", "results.json",
                         "run_comparison.csv", "loss_history.csv"]:
            mlflow.log_artifact(str(OUTPUT_DIR / filename))

    # Copy the exact MLflow-logged model to a portable deployment directory.
    downloaded = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri))
    target = OUTPUT_DIR / "model"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(downloaded, target)

    print("\nBest model batch shape trace:")
    show_shapes(model,
                next(iter(DataLoader(train_data, batch_size=best["batch_size"]))))
    print("\nBest run and test results:")
    print(json.dumps(summary, indent=2))
    print("\nMLflow UI: mlflow ui --backend-store-uri ./mlruns --port 5000")
    print("Web app: streamlit run app.py")


if __name__ == "__main__":
    main()
