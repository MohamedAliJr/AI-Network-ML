"""Train a multiclass Random Forest on CIC-IDS2017 flow CSVs.

First experiment: BENIGN, DDoS, PortScan. Keeps the same 10 features as the
original binary baseline, so later comparisons are easier to understand.

This is a teaching baseline: a random flow split can produce optimistic scores
because related traffic from the same capture can occur in both splits.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

DATA_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
]
CLASSES = ["BENIGN", "DDoS", "PortScan"]
MAX_FLOWS_PER_CLASS = 25_000  # For a manageable first experiment.
RANDOM_STATE = 42

# Exactly the same features as the original train_model.py.
FEATURES = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "SYN Flag Count",
    "ACK Flag Count",
]


def load_data():
    pieces = []
    for filename in DATA_FILES:
        path = DATA_DIR / filename
        if not path.is_file():
            raise SystemExit(
                f"Missing CSV: {path}\nDownload it into the data/ folder."
            )
        print(f"Loading {filename} ...")
        frame = pd.read_csv(path, low_memory=False)
        frame.columns = [col.strip() for col in frame.columns]
        frame = frame.loc[:, ~frame.columns.duplicated()]
        missing = [col for col in ["Label", *FEATURES] if col not in frame.columns]
        if missing:
            raise SystemExit(f"Missing columns in {filename}: {missing}")
        frame = frame[[*FEATURES, "Label"]].copy()
        frame["Label"] = frame["Label"].astype("string").str.strip()
        frame = frame[frame["Label"].isin(CLASSES)]
        pieces.append(frame)

    data = pd.concat(pieces, ignore_index=True)
    data = data.dropna(subset=["Label"])
    # Exact duplicate feature+label combinations can appear in captures.
    data = data.drop_duplicates(subset=[*FEATURES, "Label"])

    absent = [label for label in CLASSES if label not in set(data["Label"])]
    if absent:
        raise SystemExit(f"These classes have no examples: {absent}")

    # Balance training size for this first experiment without inventing data.
    parts = []
    for label in CLASSES:
        class_rows = data[data["Label"] == label]
        if len(class_rows) > MAX_FLOWS_PER_CLASS:
            class_rows = class_rows.sample(
                n=MAX_FLOWS_PER_CLASS, random_state=RANDOM_STATE
            )
        parts.append(class_rows)
    data = pd.concat(parts, ignore_index=True)
    print("Selected class counts:", data["Label"].value_counts().to_dict())

    X = data[FEATURES].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    if X.isna().all().any():
        raise SystemExit("One or more selected features are entirely missing.")
    y = data["Label"].astype(str)

    # Any pair of identical feature vectors with different labels is ambiguous.
    # Report its presence; a future experiment can analyze such conflicts.
    if X.fillna(-1e100).duplicated(keep=False).any():
        print("Note: Some flows have identical feature values; investigate potential data overlap.")
    return X, y


def main():
    X, y = load_data()
    if y.value_counts().min() < 5:
        raise SystemExit("Each class needs at least five examples for this demo.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Training: {len(X_train):,} flows | Testing: {len(X_test):,} flows")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=80,
            max_depth=18,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    report = classification_report(
        y_test, predictions, labels=CLASSES, digits=4, zero_division=0
    )
    print("\nClassification report:\n", report)
    RESULTS_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "classification_report_multiclass.txt").write_text(
        report, encoding="utf-8"
    )

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=CLASSES, display_labels=CLASSES, xticks_rotation=35
    )
    disp.ax_.set_title("Multiclass confusion matrix (flow-level test split)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix_multiclass.png", dpi=150)
    plt.close()

    importance = pd.Series(
        pipeline.named_steps["classifier"].feature_importances_,
        index=FEATURES,
    ).sort_values()
    plt.figure(figsize=(9, 5))
    importance.plot.barh()
    plt.title("Multiclass Random Forest feature importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "feature_importance_multiclass.png", dpi=150)
    plt.close()

    model_path = MODEL_DIR / "random_forest_multiclass.joblib"
    joblib.dump({
        "pipeline": pipeline,
        "features": FEATURES,
        "classes": CLASSES,
    }, model_path)
    print(f"\nSaved model: {model_path}")
    print(f"Saved results: {RESULTS_DIR}")
    print("Warning: random split within CIC-IDS2017 is an initial benchmark, not an independent network validation.")


if __name__ == "__main__":
    main()
