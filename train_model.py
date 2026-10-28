"""Train a baseline Random Forest: benign traffic vs suspicious traffic.

This is a teaching baseline. The first CSV contains BENIGN and DDoS flows,
so the result cannot yet be interpreted as a general-purpose IDS.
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
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent
CSV_PATH = ROOT / "data" / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
MODEL_PATH = ROOT / "models" / "random_forest.joblib"
RESULTS_DIR = ROOT / "results"
SAMPLE_LIMIT = 100_000  # Use fewer flows for a faster first experiment.

# Start with ten easy-to-explain traffic-flow features.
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


def main():
    if not CSV_PATH.is_file():
        raise SystemExit(f"Missing dataset: {CSV_PATH}\nDownload the CSV and place it in data/.")

    print("1/5 Loading the dataset...")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    df.columns = [column.strip() for column in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]

    missing = [column for column in ["Label", *FEATURES] if column not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")

    # Remove repeated feature/label combinations BEFORE splitting, to reduce leakage.
    df = df.dropna(subset=["Label"])
    df["Label"] = df["Label"].astype(str).str.strip()
    df = df[df["Label"] != ""]
    df = df.drop_duplicates(subset=[*FEATURES, "Label"])

    if len(df) > SAMPLE_LIMIT:
        df = df.sample(n=SAMPLE_LIMIT, random_state=42)

    print(f"2/5 Preparing {len(df):,} flows...")
    print("Labels:", df["Label"].value_counts().to_dict())
    y = (df["Label"].str.upper() != "BENIGN").astype(int)
    if y.nunique() != 2:
        raise SystemExit("This experiment needs both BENIGN and attack examples.")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    if X.isna().all().any():
        raise SystemExit("At least one required feature is entirely missing after cleaning.")

    # Both sets come from the same capture: use this as a baseline, NOT proof of generalization.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"3/5 Training on {len(X_train):,} flows; testing on {len(X_test):,} flows...")
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=80,
            max_depth=18,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X_train, y_train)

    print("4/5 Evaluating the model...")
    predictions = pipeline.predict(X_test)
    print("\nConfusion matrix [Normal, Attack]:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))
    print("\nClassification report:")
    print(classification_report(
        y_test, predictions, labels=[0, 1],
        target_names=["Normal", "Attack"], digits=4, zero_division=0
    ))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=[0, 1], display_labels=["Normal", "Attack"]
    )
    disp.ax_.set_title("Test confusion matrix")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    importances = pd.Series(
        pipeline.named_steps["classifier"].feature_importances_, index=FEATURES
    ).sort_values()
    plt.figure(figsize=(9, 5))
    importances.plot(kind="barh")
    plt.title("Random Forest feature importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "feature_importance.png", dpi=150)
    plt.close()

    joblib.dump({
        "pipeline": pipeline,
        "features": FEATURES,
        "target_mapping": {0: "BENIGN", 1: "ATTACK"},
    }, MODEL_PATH)
    print("5/5 Finished!")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved figures: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
