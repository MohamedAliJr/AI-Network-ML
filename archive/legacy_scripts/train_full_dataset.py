"""CIC-IDS2017: complete DDoS+PortScan CSVs, leakage-aware multiclass RF.

Loads every flow (no 25k limit), compares original 10 flow features against
all available numeric flow features using the SAME held-out block split.

The split reduces easy leakage, but it is NOT a true independent-capture test.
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
    f1_score,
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
ORIGINAL_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "SYN Flag Count", "ACK Flag Count",
]
# Do not accidentally learn the answer from labels or metadata.
EXCLUDED = {
    "label", "flow id", "source ip", "destination ip", "src ip", "dst ip",
    "timestamp", "time stamp", "attack", "attack type", "class",
}
RANDOM_STATE = 42
BLOCK_ROWS = 1000  # Keep adjacent flows together in train or test.
TEST_SIZE = 0.20
N_TREES = 80
MAX_DEPTH = 18


def column_names(filename):
    path = DATA_DIR / filename
    if not path.is_file():
        raise SystemExit(f"Missing dataset: {path}\nPut both CSVs in data/ first.")
    return [str(c).strip() for c in pd.read_csv(path, nrows=0).columns]


def get_common_features():
    headers = [column_names(name) for name in DATA_FILES]
    common = set(headers[0]).intersection(*map(set, headers[1:]))
    if "Label" not in common:
        raise SystemExit("The CSV files must both contain a Label column.")
    features = [
        col for col in headers[0]
        if col in common and col != "Label"
        and col.lower() not in EXCLUDED
        and not col.lower().startswith("unnamed:")
    ]
    features = list(dict.fromkeys(features))
    missing = [name for name in ORIGINAL_FEATURES if name not in features]
    if missing:
        raise SystemExit(f"Missing expected original features: {missing}")
    return features


def load_all_rows(features):
    frames = []
    desired_cols = set([*features, "Label"])
    for file_number, filename in enumerate(DATA_FILES):
        print(f"Reading ALL rows from: {filename}", flush=True)
        path = DATA_DIR / filename
        # usecols makes loading faster and avoids unnecessary string metadata.
        df = pd.read_csv(
            path, usecols=lambda name: name.strip() in desired_cols,
            low_memory=False,
        )
        df.columns = [str(c).strip() for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()].copy()
        if not desired_cols.issubset(df.columns):
            raise SystemExit(f"File is missing columns: {desired_cols - set(df.columns)}")
        df["Label"] = df["Label"].astype("string").str.strip()
        file_rows = len(df)
        # The number below is the ORIGINAL CSV row order, before filtering.
        df["_block"] = [
            f"{file_number}-{i // BLOCK_ROWS}" for i in range(file_rows)
        ]
        df = df[df["Label"].isin(CLASSES)].copy()
        for feat in features:
            df[feat] = pd.to_numeric(df[feat], errors="coerce")
        df[features] = df[features].replace([np.inf, -np.inf], np.nan)
        print(f"  Original rows: {file_rows:,} | included: {len(df):,}")
        frames.append(df[[*features, "Label", "_block"]])
    all_rows = pd.concat(frames, ignore_index=True)
    del frames
    print("\nAll included rows (NO sampling):")
    print(all_rows["Label"].value_counts().reindex(CLASSES, fill_value=0).to_string())
    if (all_rows["Label"].value_counts().reindex(CLASSES, fill_value=0) == 0).any():
        raise SystemExit("At least one required class was not found.")
    return all_rows


def partition_by_blocks(data):
    # Each block is approximately 1000 consecutive original CSV rows.
    # Blocks are stratified by their most frequent traffic label.
    block_labels = data.groupby("_block", sort=False)["Label"].agg(
        lambda labels: labels.value_counts().index[0]
    )
    counts = block_labels.value_counts()
    if (counts < 2).any():
        raise SystemExit(
            "Not enough time-order blocks for every class. Try BLOCK_ROWS=250."
        )
    train_blocks, test_blocks = train_test_split(
        block_labels.index.to_numpy(), test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=block_labels.to_numpy(),
    )
    is_train = data["_block"].isin(train_blocks).to_numpy()
    train_positions = np.flatnonzero(is_train)
    test_positions = np.flatnonzero(~is_train)
    assert set(train_blocks).isdisjoint(set(test_blocks))
    print(f"\nBlock split: {len(train_blocks)} train blocks, "
          f"{len(test_blocks)} test blocks")
    print(f"Before deduplication: {len(train_positions):,} train / "
          f"{len(test_positions):,} test rows")
    return train_positions, test_positions


def remove_duplicate_overlap(data, features, train_positions, test_positions):
    # Fingerprint over the full numeric feature vector (not the label).
    # Identical inputs must NOT appear in both training and test.
    print("\nChecking exact duplicate feature vectors ...", flush=True)
    fingerprints = pd.util.hash_pandas_object(
        data[features], index=False
    ).to_numpy(dtype=np.uint64)
    n_unique = len(np.unique(fingerprints))
    print(f"Unique feature fingerprints: {n_unique:,} / {len(data):,}")
    print(f"Repeated feature rows (beyond first): {len(data) - n_unique:,}")

    # Multiple labels for identical inputs are genuinely ambiguous.
    groups = pd.DataFrame({"fingerprint": fingerprints, "label": data["Label"]})
    conflicts = groups.groupby("fingerprint", sort=False)["label"].nunique()
    conflicting_fingerprints = int((conflicts > 1).sum())
    print(f"Feature fingerprints with conflicting labels: {conflicting_fingerprints:,}")
    del groups, conflicts

    # Also guard against duplicates in the 10-feature BASELINE input.
    # Otherwise a test row can look identical to the smaller model even when
    # other (expanded) features differ. Both models share the filtered test.
    baseline_hashes = pd.util.hash_pandas_object(
        data[ORIGINAL_FEATURES], index=False
    ).to_numpy(dtype=np.uint64)
    baseline_unique = len(np.unique(baseline_hashes))
    print(f"Unique BASELINE-10 feature fingerprints: {baseline_unique:,}")
    train_hashes = pd.Index(baseline_hashes[train_positions])
    test_hashes = pd.Index(baseline_hashes[test_positions])
    overlaps = test_hashes.isin(train_hashes.unique())
    overlap_n = int(overlaps.sum())
    test_positions = test_positions[~overlaps]
    print(f"Removed test rows identical to a training BASELINE-10 input: {overlap_n:,}")

    # Within each partition, retain one row for each (features, label) pair.
    # This prevents repeated records from disproportionately inflating scores.
    train_pairs = pd.MultiIndex.from_arrays(
        [fingerprints[train_positions], data["Label"].iloc[train_positions]]
    )
    test_pairs = pd.MultiIndex.from_arrays(
        [fingerprints[test_positions], data["Label"].iloc[test_positions]]
    )
    train_removed = int(train_pairs.duplicated().sum())
    test_removed = int(test_pairs.duplicated().sum())
    train_positions = train_positions[~train_pairs.duplicated()]
    test_positions = test_positions[~test_pairs.duplicated()]
    print(f"Removed repeated (features + label) rows within train: {train_removed:,}")
    print(f"Removed repeated (features + label) rows within test: {test_removed:,}")

    if len(test_positions) == 0:
        raise SystemExit("No test data remains after overlap removal.")
    counts_train = data["Label"].iloc[train_positions].value_counts().reindex(CLASSES, fill_value=0)
    counts_test = data["Label"].iloc[test_positions].value_counts().reindex(CLASSES, fill_value=0)
    print("\nClean training rows by class:\n" + counts_train.to_string())
    print("\nClean testing rows by class:\n" + counts_test.to_string())
    if (counts_train < 2).any() or (counts_test < 2).any():
        raise SystemExit(
            "A class has fewer than 2 rows after cleaning. Try BLOCK_ROWS=250 "
            "or use a different dataset for independent evaluation."
        )
    return train_positions, test_positions, {
        "loaded_rows": len(data),
        "unique_all_feature_vectors": n_unique,
        "unique_baseline_10_feature_vectors": baseline_unique,
        "conflicting_feature_vectors": conflicting_fingerprints,
        "overlap_test_removed": overlap_n,
        "train_duplicates_removed": train_removed,
        "test_duplicates_removed": test_removed,
        "train_counts": counts_train.to_dict(),
        "test_counts": counts_test.to_dict(),
    }


def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=N_TREES, max_depth=MAX_DEPTH,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])


def train_and_report(name, data, features, train_pos, test_pos):
    X_train = data.iloc[train_pos][features]
    X_test = data.iloc[test_pos][features]
    y_train = data["Label"].iloc[train_pos].astype(str)
    y_test = data["Label"].iloc[test_pos].astype(str)

    # Determine usable feature columns from the TRAINING set only.
    # We omit constant/all-missing features and let the imputer handle gaps.
    useful = [
        c for c in features
        if X_train[c].notna().any() and X_train[c].nunique(dropna=True) > 1
    ]
    if not useful:
        raise SystemExit(f"No usable features for {name}.")
    print(f"\n{name}: {len(useful)} usable features, "
          f"{len(X_train):,} training flows", flush=True)
    pipeline = make_model()
    pipeline.fit(X_train[useful], y_train)
    predicted = pipeline.predict(X_test[useful])
    report = classification_report(
        y_test, predicted, labels=CLASSES, digits=4, zero_division=0
    )
    print(f"\n{name} REPORT:\n{report}")
    (RESULTS_DIR / f"{name}_classification_report.txt").write_text(
        report, encoding="utf-8"
    )
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, predicted, labels=CLASSES, display_labels=CLASSES,
        xticks_rotation=25, cmap="Blues",
    )
    disp.ax_.set_title(f"{name}: block-held-out test")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{name}_confusion_matrix.png", dpi=140)
    plt.close()

    if name == "all_features":
        importance = pd.Series(
            pipeline.named_steps["classifier"].feature_importances_,
            index=useful,
        ).sort_values(ascending=False)
        importance.to_csv(RESULTS_DIR / "all_features_importance.csv", header=["importance"])
        importance.head(20).sort_values().plot.barh(figsize=(10, 7))
        plt.title("Random Forest: 20 most important flow features")
        plt.xlabel("Feature importance (not causality)")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "all_features_top20.png", dpi=140)
        plt.close()

    joblib.dump({
        "pipeline": pipeline,
        "features": useful,
        "classes": CLASSES,
        "evaluation": "grouped contiguous CSV blocks; test overlaps purged",
    }, MODEL_DIR / f"random_forest_{name}_full.joblib")

    return {
        "model": name,
        "features": len(useful),
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "accuracy": accuracy_score(y_test, predicted),
        "macro_f1": f1_score(y_test, predicted, labels=CLASSES, average="macro", zero_division=0),
        "DDoS_recall": recall_score(y_test, predicted, labels=["DDoS"], average="macro", zero_division=0),
        "PortScan_recall": recall_score(y_test, predicted, labels=["PortScan"], average="macro", zero_division=0),
    }


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    print("=== FULL CIC-IDS2017: 3-class Random Forest comparison ===")
    features = get_common_features()
    print(f"Shared candidate flow features: {len(features)}")
    data = load_all_rows(features)
    train_positions, test_positions = partition_by_blocks(data)
    train_positions, test_positions, quality = remove_duplicate_overlap(
        data, features, train_positions, test_positions
    )
    lines = [
        "CIC-IDS2017 full CSV data quality summary",
        *[f"{k}: {v}" for k, v in quality.items()],
        "",
        "NOTE: Block holdout + exact duplicate purge REDUCES overlap.",
        "It does NOT make separate captures, hosts or attack episodes independent.",
        "Further external testing is still necessary.",
    ]
    (RESULTS_DIR / "full_data_quality.txt").write_text("\n".join(lines), encoding="utf-8")

    scores = [
        train_and_report("ten_features", data, ORIGINAL_FEATURES, train_positions, test_positions),
        train_and_report("all_features", data, features, train_positions, test_positions),
    ]
    comparison = pd.DataFrame(scores)
    comparison.to_csv(RESULTS_DIR / "full_model_comparison.csv", index=False)
    print("\n=== FAIR COMPARISON ON SAME TEST ROWS ===")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved reports, charts and models in results/ and models/.")
    print("NOTE: Previous 99.83% is NOT directly comparable (different data and split).")
    print("NOTE: These scores remain same-dataset evaluations, not new-network validation.")


if __name__ == "__main__":
    main()
