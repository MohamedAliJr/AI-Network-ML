"""CIC-IDS2017: full four-CSV, nine-class Random Forest benchmark.

Run from your existing phase1_ai_starter folder. Outputs go to
results/train_nine_class_dos/ (named after this program file).

Important: this is a within-CIC-IDS2017 evaluation. A random stratified
split cannot establish independent-session or real-network generalization.
"""

from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")  # Save images without opening a GUI window.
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
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results" / Path(__file__).stem

DATA_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
]
CLASSES = [
    "BENIGN", "DDoS", "PortScan", "FTP-Patator", "SSH-Patator",
    "DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest",
]
# This class exists in Wednesday's CSV but is deliberately excluded for now.
KNOWN_EXCLUDED_LABELS = {"Heartbleed"}
EXCLUDED_COLUMNS = {
    "label", "flow id", "source ip", "destination ip", "src ip", "dst ip",
    "timestamp", "time stamp", "attack", "attack type", "class",
}
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_TREES = 80
MAX_DEPTH = 18
MODEL_FILENAME = "rf_nine_class_dos.joblib"


def discover_shared_features():
    """Use the same set of candidate columns in all four CSV files."""
    header_lists = []
    missing_files = []
    for filename in DATA_FILES:
        file_path = DATA_DIR / filename
        if not file_path.is_file():
            missing_files.append(filename)
            continue
        headers = [str(col).strip() for col in pd.read_csv(file_path, nrows=0).columns]
        header_lists.append(headers)
    if missing_files:
        raise SystemExit(
            "Missing files in the data/ folder:\n  - " + "\n  - ".join(missing_files)
            + "\nDownload these original CSVs before running the script."
        )

    common = set.intersection(*(set(headers) for headers in header_lists))
    if "Label" not in common:
        raise SystemExit("All four CSV files need a 'Label' column (spaces are supported).")

    candidates = [
        col for col in header_lists[0]
        if col in common
        and col.lower() not in EXCLUDED_COLUMNS
        and not col.lower().startswith("unnamed:")
    ]
    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        raise SystemExit("No shared feature columns were found in the CSV files.")
    print(f"Shared feature candidates across all {len(DATA_FILES)} CSVs: {len(candidates):,}")
    return candidates


def read_all_rows(candidates):
    """Read all CSV rows without sampling; exclude only non-target attack labels."""
    wanted = set(candidates + ["Label"])
    frames = []
    csv_counts = {}
    for filename in DATA_FILES:
        print(f"Reading complete file: {filename}", flush=True)
        frame = pd.read_csv(
            DATA_DIR / filename,
            usecols=lambda col: str(col).strip() in wanted,
            low_memory=False,
        )
        frame.columns = [str(col).strip() for col in frame.columns]
        frame = frame.loc[:, ~frame.columns.duplicated()].copy()
        missing = wanted - set(frame.columns)
        if missing:
            raise SystemExit(f"Missing columns in {filename}: {sorted(missing)}")

        original_rows = len(frame)
        frame["Label"] = frame["Label"].astype("string").str.strip()
        label_counts = frame["Label"].value_counts(dropna=False)
        unexpected = sorted(
            set(frame["Label"].dropna().unique()) - set(CLASSES) - KNOWN_EXCLUDED_LABELS
        )
        if unexpected:
            raise SystemExit(
                f"Unexpected labels in {filename}: {unexpected}. "
                "Check the original CSV and decide explicitly how to handle these labels."
            )
        missing_label_rows = int(frame["Label"].isna().sum())
        if missing_label_rows:
            raise SystemExit(f"{filename} contains {missing_label_rows} missing labels.")

        # Keep BENIGN and eight target attacks. Do not relabel Heartbleed.
        frame = frame.loc[frame["Label"].isin(CLASSES)].copy()
        excluded = original_rows - len(frame)
        print(f"  Original: {original_rows:,}; included: {len(frame):,}; "
              f"excluded non-target labels: {excluded:,}", flush=True)
        # Numeric CICFlowMeter features; infinities become NaN for imputation.
        for col in candidates:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame[candidates] = frame[candidates].replace([np.inf, -np.inf], np.nan)
        csv_counts[filename] = {
            "total_rows": original_rows,
            "included_rows": len(frame),
            "excluded_rows": excluded,
            "labels": {str(k): int(v) for k, v in label_counts.items()},
        }
        print(f"  Loaded {original_rows:,} rows; labels: {dict(label_counts)}", flush=True)
        frames.append(frame[candidates + ["Label"]])

    combined = pd.concat(frames, ignore_index=True)
    original_counts = combined["Label"].value_counts().reindex(CLASSES, fill_value=0)
    print("\nINCLUDED COUNTS (no sampling, excluding Heartbleed):\n" + original_counts.to_string())
    if (original_counts < 2).any():
        raise SystemExit("Every class must contain at least 2 rows.")
    return combined, original_counts, csv_counts


def select_features_and_deduplicate(data, candidates):
    """Remove ambiguous feature vectors, then exact duplicates, BEFORE split."""
    features = [
        col for col in candidates
        if data[col].notna().any() and data[col].nunique(dropna=True) > 1
    ]
    dropped = [col for col in candidates if col not in features]
    if not features:
        raise SystemExit("No usable numeric features.")
    print(f"\nUsable nonconstant numeric features: {len(features)}")
    print(f"Excluded constant/all-missing columns: {dropped or 'none'}")

    print("\nChecking feature vectors with conflicting labels...", flush=True)
    fingerprints = pd.util.hash_pandas_object(data[features], index=False)
    fp_to_label = pd.DataFrame({
        "fingerprint": fingerprints.to_numpy(dtype=np.uint64),
        "label": data["Label"].to_numpy(),
    })
    n_distinct_labels = fp_to_label.groupby("fingerprint", sort=False)["label"].nunique()
    conflicting = n_distinct_labels.index[n_distinct_labels > 1]
    conflicting_vectors = len(conflicting)
    ambiguous_rows = 0
    if conflicting_vectors:
        bad = fingerprints.isin(conflicting).to_numpy()
        ambiguous_rows = int(bad.sum())
        data = data.loc[~bad].copy()
    print(f"Conflicting-label fingerprints: {conflicting_vectors:,}")
    print(f"Ambiguous rows removed: {ambiguous_rows:,}")

    before_dedup = len(data)
    # Deliberately deduplicate by INPUT features, not by CSV row or label.
    clean = data.drop_duplicates(subset=features, keep="first").reset_index(drop=True)
    duplicate_rows = before_dedup - len(clean)
    after_counts = clean["Label"].value_counts().reindex(CLASSES, fill_value=0)
    print(f"Exact duplicate feature vectors removed: {duplicate_rows:,}")
    print(f"Rows retained after cleaning: {len(clean):,}")
    print("\nCOUNTS AFTER CLEANING:\n" + after_counts.to_string())
    if (after_counts < 2).any():
        raise SystemExit("A class has fewer than 2 rows after cleaning.")
    # Note: a 64-bit fingerprint collision is extremely unlikely, but possible.
    quality = {
        "raw_rows": int(before_dedup + ambiguous_rows),
        "candidate_features": len(candidates),
        "usable_features": len(features),
        "excluded_features": dropped,
        "conflicting_feature_fingerprints": int(conflicting_vectors),
        "ambiguous_rows_removed": int(ambiguous_rows),
        "duplicate_feature_rows_removed": int(duplicate_rows),
        "rows_after_cleaning": len(clean),
        "counts_after_cleaning": {c: int(after_counts[c]) for c in CLASSES},
    }
    return clean, features, quality


def train_and_evaluate(clean, features, quality):
    X = clean[features]
    y = clean["Label"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    distribution = pd.DataFrame({
        "total_after_dedup": y.value_counts(),
        "train": y_train.value_counts(),
        "test": y_test.value_counts(),
    }).reindex(CLASSES).fillna(0).astype(int)
    print(f"\n80/20 STRATIFIED SPLIT: train={len(X_train):,}, test={len(X_test):,}")
    print(distribution.to_string())
    distribution.to_csv(RESULTS_DIR / "class_distribution.csv", index_label="class")

    # Confirm no identical feature row appears in both sets.
    train_hashes = pd.util.hash_pandas_object(X_train, index=False)
    test_hashes = pd.util.hash_pandas_object(X_test, index=False)
    overlaps = int(test_hashes.isin(train_hashes).sum())
    print(f"Identical train/test feature fingerprints: {overlaps}")
    if overlaps:
        raise SystemExit("Unexpected train/test feature overlap!")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("classifier", RandomForestClassifier(
            n_estimators=N_TREES,
            max_depth=MAX_DEPTH,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    print("\nTraining nine-class Random Forest...", flush=True)
    pipeline.fit(X_train, y_train)
    print("Evaluating held-out test flows...", flush=True)
    predictions = pipeline.predict(X_test)

    report = classification_report(
        y_test, predictions, labels=CLASSES, digits=4, zero_division=0
    )
    print("\nCLASSIFICATION REPORT:\n" + report)
    (RESULTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_test, predictions, labels=CLASSES)
    print("Confusion matrix (actual rows, predicted columns):")
    print(cm)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
        RESULTS_DIR / "confusion_matrix.csv", index_label="actual\\predicted"
    )
    fig, ax = plt.subplots(figsize=(13, 10))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False, xticks_rotation=45
    )
    ax.set_title("CIC-IDS2017: Random Forest — nine classes")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    metrics_dict = classification_report(
        y_test, predictions, labels=CLASSES, output_dict=True, zero_division=0
    )
    per_class = pd.DataFrame([
        {"class": cls, "precision": metrics_dict[cls]["precision"],
         "recall": metrics_dict[cls]["recall"], "f1": metrics_dict[cls]["f1-score"],
         "support": int(metrics_dict[cls]["support"])}
        for cls in CLASSES
    ])
    per_class.to_csv(RESULTS_DIR / "per_class_metrics.csv", index=False)
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, labels=CLASSES, average="macro", zero_division=0)
    print(f"\nAccuracy: {accuracy:.4%} | Macro F1: {macro_f1:.4%}")

    ranking = pd.Series(
        pipeline.named_steps["classifier"].feature_importances_,
        index=features,
        name="importance",
    ).sort_values(ascending=False)
    ranking.to_csv(RESULTS_DIR / "feature_importance.csv")
    fig, ax = plt.subplots(figsize=(10, 7))
    ranking.head(20).sort_values().plot.barh(ax=ax)
    ax.set_xlabel("Random Forest feature importance (not causality)")
    ax.set_title("Top 20 network-flow features")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "top20_features.png", dpi=160)
    plt.close(fig)

    model_path = MODEL_DIR / MODEL_FILENAME
    joblib.dump({
        "pipeline": pipeline,
        "features": features,
        "classes": CLASSES,
        "source_files": DATA_FILES,
        "random_state": RANDOM_STATE,
        "method": "deduplicate before 80/20 stratified split; all 4 CSVs, exclude Heartbleed",
        "note": "within-CIC-IDS2017 evaluation; independent testing still required",
    }, model_path)

    quality.update({
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_test_duplicate_fingerprints": overlaps,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "hyperparameters": {
            "n_estimators": N_TREES,
            "max_depth": MAX_DEPTH,
            "class_weight": "balanced_subsample",
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
        },
        "limitations": (
            "Stratified random sampling within CIC-IDS2017; related sessions and "
            "capture-specific patterns can span train/test. Do not infer performance "
            "on previously unseen network captures from these scores."
        ),
    })
    return model_path, quality


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== CIC-IDS2017 NINE-CLASS RANDOM FOREST (FOUR CSVs) ===")
    candidates = discover_shared_features()
    data, original_counts, source_info = read_all_rows(candidates)
    clean, features, quality = select_features_and_deduplicate(data, candidates)
    quality["original_class_counts"] = {c: int(original_counts[c]) for c in CLASSES}
    quality["source_files"] = source_info
    quality["feature_names"] = features
    # Save a data audit even if training is interrupted.
    (RESULTS_DIR / "data_quality.json").write_text(
        json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    model_path, quality = train_and_evaluate(clean, features, quality)
    (RESULTS_DIR / "data_quality.json").write_text(
        json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (RESULTS_DIR / "feature_names.txt").write_text(
        "\n".join(features) + "\n", encoding="utf-8"
    )
    print(f"\nSaved model: {model_path}")
    print(f"Saved results: {RESULTS_DIR}")
    print("NOTE: Random stratified testing remains within the same captures.")
    print("NOTE: Pay attention to per-class recall and F1, not just accuracy.")


if __name__ == "__main__":
    main()
