"""CIC-IDS2017: complete DDoS + PortScan datasets, deduplicate BEFORE stratified split.

A reproducible *within-dataset* 3-class Random Forest baseline. This is not
an independent-capture evaluation and cannot detect attack types never trained.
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
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

DATA_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
]
CLASSES = ["BENIGN", "DDoS", "PortScan"]
EXCLUDED = {
    "label", "flow id", "source ip", "destination ip", "src ip", "dst ip",
    "timestamp", "time stamp", "attack", "attack type", "class",
}
SEED = 42
TEST_SIZE = 0.20
N_TREES = 80
MAX_DEPTH = 18
PREFIX = "rf_stratified_dedup"


def discover_common_features():
    headers = []
    for filename in DATA_FILES:
        path = DATA_DIR / filename
        if not path.is_file():
            raise SystemExit(f"Missing CSV: {path}\nPut both original CSV files in data/.")
        headers.append([str(c).strip() for c in pd.read_csv(path, nrows=0).columns])

    common = set(headers[0]).intersection(headers[1])
    if "Label" not in common:
        raise SystemExit("Both CSV files must contain a 'Label' column.")
    features = [
        c for c in headers[0]
        if c in common and c.lower() not in EXCLUDED
        and not c.lower().startswith("unnamed:")
    ]
    return list(dict.fromkeys(features))


def read_data(candidate_features):
    frames = []
    for filename in DATA_FILES:
        print(f"Reading complete file: {filename}", flush=True)
        wanted = set(candidate_features + ["Label"])
        df = pd.read_csv(
            DATA_DIR / filename,
            usecols=lambda c: str(c).strip() in wanted,
            low_memory=False,
        )
        df.columns = [str(c).strip() for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()].copy()
        missing = wanted.difference(df.columns)
        if missing:
            raise SystemExit(f"Missing columns in {filename}: {sorted(missing)}")

        original_count = len(df)
        df["Label"] = df["Label"].astype("string").str.strip()
        df = df[df["Label"].isin(CLASSES)].copy()
        for col in candidate_features:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df[candidate_features] = df[candidate_features].replace([np.inf, -np.inf], np.nan)
        print(f"  Read {original_count:,} rows; retained {len(df):,} target-class rows.")
        frames.append(df[candidate_features + ["Label"]])

    combined = pd.concat(frames, ignore_index=True)
    counts = combined["Label"].value_counts().reindex(CLASSES, fill_value=0)
    print("\nOriginal class distribution (no sampling):\n" + counts.to_string())
    if (counts < 2).any():
        raise SystemExit("Each target class needs at least 2 examples.")
    return combined, counts


def deduplicate_before_split(data, candidate_features):
    # Select nonconstant numeric flow features; no class labels used here.
    # This feature-list determination uses the full data; for an external
    # benchmark, freeze this list using training data from a separate capture.
    features = [
        col for col in candidate_features
        if data[col].notna().any() and data[col].nunique(dropna=True) > 1
    ]
    dropped = [col for col in candidate_features if col not in features]
    if not features:
        raise SystemExit("No usable numeric features found.")
    print(f"\nNumeric candidate features: {len(candidate_features)}")
    print(f"Nonconstant usable features: {len(features)}")
    if dropped:
        print("Excluded constant/all-missing columns:", ", ".join(dropped))

    original_total = len(data)
    print("\nChecking identical feature vectors for conflicting labels...", flush=True)
    hashes = pd.util.hash_pandas_object(data[features], index=False)
    hash_and_label = pd.DataFrame({
        "key": hashes.to_numpy(dtype=np.uint64),
        "label": data["Label"].to_numpy(),
    })
    distinct_labels = hash_and_label.groupby("key", sort=False)["label"].nunique()
    conflicting_keys = distinct_labels.index[distinct_labels > 1]
    n_conflicting_keys = len(conflicting_keys)
    print(f"Feature fingerprints with conflicting labels: {n_conflicting_keys:,}")
    if n_conflicting_keys:
        # Discard ALL rows with an ambiguous input vector instead of silently
        # keeping an arbitrary class label. Hash collisions are extremely unlikely.
        bad = hashes.isin(conflicting_keys).to_numpy()
        print(f"Removing {int(bad.sum()):,} ambiguous rows (all copies).")
        data = data.loc[~bad].copy()

    before_dedup = len(data)
    before_counts = data["Label"].value_counts().reindex(CLASSES, fill_value=0)
    # Exact deduplication on the model's *input* features, not full CSV rows
    # and not labels. NaN feature values are treated as equal by pandas.
    unique_data = data.drop_duplicates(subset=features, keep="first").reset_index(drop=True)
    after_counts = unique_data["Label"].value_counts().reindex(CLASSES, fill_value=0)
    if (after_counts < 2).any():
        raise SystemExit("After deduplication, a class has fewer than 2 flows.")
    print(f"Exact duplicate feature rows removed: {before_dedup-len(unique_data):,}")
    print(f"Rows after deduplication: {len(unique_data):,}")
    print("\nAfter deduplication by class:\n" + after_counts.to_string())

    quality = {
        "candidate_features": len(candidate_features),
        "usable_features": len(features),
        "original_rows": original_total,
        "conflicting_fingerprints": n_conflicting_keys,
        "ambiguous_rows_removed": len(hashes) - before_dedup,
        "duplicates_removed": before_dedup - len(unique_data),
        "rows_after_dedup": len(unique_data),
    }
    return unique_data, features, quality, before_counts, after_counts


def train_and_evaluate(data, features):
    X = data[features]
    y = data["Label"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y,
    )
    print("\n80/20 STRATIFIED SPLIT (after deduplication):")
    print(f"Training: {len(X_train):,} | Testing: {len(X_test):,}")
    distribution = pd.DataFrame({
        "total_after_dedup": y.value_counts(),
        "train": y_train.value_counts(),
        "test": y_test.value_counts(),
    }).reindex(CLASSES).fillna(0).astype(int)
    print(distribution.to_string())
    distribution.to_csv(RESULTS_DIR / f"{PREFIX}_class_distribution.csv")

    # Sanity check: exact duplicate model inputs must never cross partitions.
    train_hashes = pd.util.hash_pandas_object(X_train, index=False)
    test_hashes = pd.util.hash_pandas_object(X_test, index=False)
    overlap = int(test_hashes.isin(train_hashes).sum())
    print(f"Identical train/test feature fingerprints: {overlap}")
    if overlap:
        raise SystemExit("Unexpected train/test duplicate overlap; investigate preprocessing.")

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=N_TREES,
            max_depth=MAX_DEPTH,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        )),
    ])
    print("\nTraining Random Forest...", flush=True)
    model.fit(X_train, y_train)
    print("Evaluating held-out test flows...", flush=True)
    predicted = model.predict(X_test)
    report = classification_report(y_test, predicted, labels=CLASSES, digits=4, zero_division=0)
    print("\nCLASSIFICATION REPORT:\n" + report)
    (RESULTS_DIR / f"{PREFIX}_classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_test, predicted, labels=CLASSES)
    print("Confusion matrix: actual classes = rows, predicted = columns")
    print(cm)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
        RESULTS_DIR / f"{PREFIX}_confusion_matrix.csv"
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False
    )
    ax.set_title("Random Forest — Dedup first, 80/20 stratified split")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{PREFIX}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    importances = pd.Series(
        model.named_steps["classifier"].feature_importances_, index=features,
        name="importance",
    ).sort_values(ascending=False)
    importances.to_csv(RESULTS_DIR / f"{PREFIX}_feature_importance.csv")
    fig, ax = plt.subplots(figsize=(10, 7))
    importances.head(20).sort_values().plot.barh(ax=ax)
    ax.set_title("Top 20 Random Forest feature importances")
    ax.set_xlabel("Importance (not causality)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{PREFIX}_top20_features.png", dpi=150)
    plt.close(fig)

    metrics = pd.DataFrame([
        {
            "class": cls,
            "precision": float(precision_score(y_test, predicted, labels=[cls], average="macro", zero_division=0)),
            "recall": float(recall_score(y_test, predicted, labels=[cls], average="macro", zero_division=0)),
            "f1": float(f1_score(y_test, predicted, labels=[cls], average="macro", zero_division=0)),
            "support": int((y_test == cls).sum()),
        }
        for cls in CLASSES
    ])
    metrics.to_csv(RESULTS_DIR / f"{PREFIX}_per_class_metrics.csv", index=False)
    accuracy = accuracy_score(y_test, predicted)
    macro_f1 = f1_score(y_test, predicted, labels=CLASSES, average="macro", zero_division=0)
    print(f"Accuracy: {accuracy:.4%} | Macro F1: {macro_f1:.4%}")

    model_file = MODEL_DIR / f"{PREFIX}.joblib"
    joblib.dump({
        "pipeline": model,
        "features": features,
        "classes": CLASSES,
        "method": "deduplicate exact model input features before stratified 80/20 split",
        "random_state": SEED,
        "note": "within-CIC-IDS2017 evaluation, not independent capture validation",
    }, model_file)
    print(f"\nSaved model: {model_file}")
    print(f"Saved reports and figures: {RESULTS_DIR}")
    print("NOTE: This RANDOM split may overestimate performance on new sessions/networks.")
    return distribution


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== FULL CIC-IDS2017: DEDUP FIRST -> STRATIFIED SPLIT -> RANDOM FOREST ===")
    candidate_features = discover_common_features()
    all_data, original_counts = read_data(candidate_features)
    clean_data, features, quality, before_counts, after_counts = deduplicate_before_split(
        all_data, candidate_features
    )
    quality["input_counts_per_class"] = original_counts.to_dict()
    quality["counts_after_conflicting_label_filter"] = before_counts.to_dict()
    quality["counts_after_dedup"] = after_counts.to_dict()
    (RESULTS_DIR / f"{PREFIX}_data_quality.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in quality.items())
        + "\nNote: This stratified split is within the same CIC-IDS2017 captures; "
          "it does not guarantee independence of hosts, sessions, or attack campaigns.\n",
        encoding="utf-8",
    )
    train_and_evaluate(clean_data, features)


if __name__ == "__main__":
    main()
