"""Refit Test 16 from nine-class tuning and evaluate on its SAME held-out 15% split.

Place this file next to train_nine_class_dos.py in phase1_ai_starter/.
Uses the EXACT original nine-class data preparation and the tuning run's random
70/15/15 split (random_state=42). Refits on training+validation (85% of clean
flows), and evaluates on the remaining 15%. No new parameter search is done.

Output model:   models/rf_nine_class_test16.joblib
Output reports: results/train_nine_class_test16/

Caution: this held-out test split has already been inspected for Test 14.
It is comparable to Test 14's final_test metrics, but is not an independent
capture or a completely fresh final test set.
"""

from __future__ import annotations

import gc
import json
import time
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
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Reuse EXACTLY the same parsing, filtering, feature selection, and duplicate
# handling as the nine-class training + hyperparameter tuning scripts.
try:
    from train_nine_class_dos import (
        CLASSES,
        DATA_FILES,
        RANDOM_STATE,
        discover_shared_features,
        read_all_rows,
        select_features_and_deduplicate,
    )
except ImportError as exc:
    raise SystemExit(
        "Place train_nine_class_test16.py NEXT TO train_nine_class_dos.py "
        "in phase1_ai_starter/.\n"
        f"Details: {exc}"
    ) from exc

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / Path(__file__).stem
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "rf_nine_class_test16.joblib"

TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15
TEST_ID = "test16"
PARAMETERS = {
    "n_estimators": 80,
    "max_depth": 26,
    "min_samples_leaf": 4,
    "max_features": 0.5,
    "class_weight": "balanced_subsample",
}


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def hash_overlap(first: pd.DataFrame, second: pd.DataFrame) -> int:
    first_hash = pd.util.hash_pandas_object(first, index=False)
    second_hash = pd.util.hash_pandas_object(second, index=False)
    return int(second_hash.isin(first_hash).sum())


def make_report(y_true: pd.Series, y_pred: np.ndarray, features: list[str],
                pipeline: Pipeline, fit_seconds: float) -> dict:
    report = classification_report(
        y_true, y_pred, labels=CLASSES, zero_division=0, digits=4
    )
    (RESULTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    matrix = confusion_matrix(y_true, y_pred, labels=CLASSES)
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(
        RESULTS_DIR / "confusion_matrix.csv", index_label="actual/predicted"
    )
    fig, ax = plt.subplots(figsize=(13, 10))
    ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False, xticks_rotation=45
    )
    ax.set_title("Test 16 Random Forest — held-out test confusion matrix")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    class_report = classification_report(
        y_true, y_pred, labels=CLASSES, zero_division=0, output_dict=True
    )
    rows = [
        {
            "class": label,
            "precision": class_report[label]["precision"],
            "recall": class_report[label]["recall"],
            "f1_score": class_report[label]["f1-score"],
            "support": int(class_report[label]["support"]),
        }
        for label in CLASSES
    ]
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "per_class_metrics.csv", index=False)

    normal_idx = CLASSES.index("BENIGN")
    hulk_idx = CLASSES.index("DoS Hulk")
    normal_count = int(matrix[normal_idx].sum())
    false_hulk = int(matrix[normal_idx, hulk_idx])
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
        "benign_to_hulk_fp": false_hulk,
        "benign_to_hulk_rate": float(false_hulk / normal_count),
        "benign_false_alarms_all_attacks": int(normal_count - matrix[normal_idx, normal_idx]),
        "attacks_missed_as_benign": int(matrix[:, normal_idx].sum() - matrix[normal_idx, normal_idx]),
        "hulk_recall": float(class_report["DoS Hulk"]["recall"]),
        "ssh_recall": float(class_report["SSH-Patator"]["recall"]),
        "test_or_validation_flows": int(len(y_true)),
        "training_seconds": round(fit_seconds, 2),
    }
    save_json(RESULTS_DIR / "metrics.json", metrics)

    importance = pd.Series(
        pipeline.named_steps["classifier"].feature_importances_,
        index=features, name="importance"
    ).sort_values(ascending=False)
    importance.to_csv(RESULTS_DIR / "feature_importance.csv", header=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    importance.head(20).sort_values().plot.barh(ax=ax)
    ax.set_xlabel("Random Forest feature importance (not causality)")
    ax.set_title("Test 16: Top 20 features")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "top20_features.png", dpi=150)
    plt.close(fig)

    print("\n=== TEST 16 FINAL TEST REPORT ===")
    print(report)
    print(f"Accuracy: {metrics['accuracy']:.4%} | Macro F1: {metrics['macro_f1']:.4%}")
    print(f"BENIGN -> DoS Hulk false alarms: {false_hulk}")
    print(f"All BENIGN false alarms: {metrics['benign_false_alarms_all_attacks']}")
    print(f"Attack flows missed as BENIGN: {metrics['attacks_missed_as_benign']}")
    return metrics


def maybe_compare_with_test14(metrics: dict) -> None:
    # The original tuning script's final_test is the SAME stratified split,
    # and uses the same train+validation refit procedure.
    path = ROOT / "results" / "train_nine_class_tuned" / "final_test" / "metrics.json"
    if not path.is_file():
        print("Test 14 final metrics not found; skipping optional comparison.")
        return
    earlier = json.loads(path.read_text(encoding="utf-8"))
    if int(earlier.get("test_or_validation_flows", -1)) != int(metrics["test_or_validation_flows"]):
        print("WARNING: test sizes differ; cannot compare Test 14 and Test 16 directly.")
        return
    columns = [
        "accuracy", "macro_f1", "benign_to_hulk_fp", "benign_to_hulk_rate",
        "benign_false_alarms_all_attacks", "attacks_missed_as_benign", "hulk_recall", "ssh_recall",
    ]
    comparison = pd.DataFrame([
        {"model": "test14", **{k: earlier.get(k) for k in columns}},
        {"model": "test16", **{k: metrics.get(k) for k in columns}},
    ])
    comparison.to_csv(RESULTS_DIR / "test14_vs_test16.csv", index=False)
    print("\nComparison with Test 14 on the SAME held-out rows:")
    print(comparison.to_string(index=False))
    print("Note: this test split was previously examined for Test 14.")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("=== NINE-CLASS RANDOM FOREST — REFIT TEST 16 ===", flush=True)
    print(f"Parameters: {PARAMETERS} | random_state={RANDOM_STATE}")
    save_json(RESULTS_DIR / "parameters.json", {
        "test_id": TEST_ID, **PARAMETERS, "random_state": RANDOM_STATE, "n_jobs": -1,
        "train_share": 0.85, "test_share": 0.15,
    })

    candidates = discover_shared_features()
    raw, original_counts, csv_info = read_all_rows(candidates)
    clean, features, quality = select_features_and_deduplicate(raw, candidates)
    del raw
    gc.collect()

    # Guard against silent input-format drift: this is a 68-feature experiment.
    if len(features) != 68 or "Destination Port" not in features:
        raise SystemExit(
            f"Expected all 68 original features, including Destination Port; found {len(features)}. "
            "Check that the original four CSVs are unchanged."
        )
    previous_features_path = ROOT / "results" / "train_nine_class_tuned" / "feature_names.txt"
    if previous_features_path.is_file():
        previous_features = previous_features_path.read_text(encoding="utf-8").splitlines()
        if previous_features != features:
            raise SystemExit("The feature list differs from the tuning experiment; aborting comparison.")

    X = clean[features]
    y = clean["Label"].astype(str)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    # Reconstruct original train/validation counts for audit, even though we
    # now fit on BOTH partitions (85% of the clean dataset).
    positions = np.arange(len(y_trainval))
    tr_idx, val_idx = train_test_split(
        positions, test_size=VALIDATION_SIZE / (1.0 - TEST_SIZE),
        stratify=y_trainval, random_state=RANDOM_STATE,
    )
    train_classes = y_trainval.iloc[tr_idx].value_counts()
    validation_classes = y_trainval.iloc[val_idx].value_counts()
    del X, y, clean, positions, tr_idx, val_idx
    gc.collect()

    distribution = pd.DataFrame({
        "after_cleaning": y_trainval.value_counts().add(y_test.value_counts(), fill_value=0),
        "original_training_70pct": train_classes,
        "original_validation_15pct": validation_classes,
        "refit_training_85pct": y_trainval.value_counts(),
        "heldout_testing_15pct": y_test.value_counts(),
    }).reindex(CLASSES).fillna(0).astype(int)
    distribution.to_csv(RESULTS_DIR / "class_distribution.csv", index_label="class")
    print(f"\nRefit training+validation: {len(X_trainval):,} flows | "
          f"held-out test: {len(X_test):,} flows")
    print(distribution.to_string())
    overlaps = hash_overlap(X_trainval, X_test)
    print(f"Identical train/test feature vectors: {overlaps}")
    if overlaps:
        raise RuntimeError("Unexpected duplicate feature vectors across train/test.")

    quality.update({
        "original_class_counts": {c: int(original_counts[c]) for c in CLASSES},
        "source_files": csv_info,
        "feature_names": features,
        "refit_train_rows": len(X_trainval),
        "test_rows": len(X_test),
        "overlap_train_test_vectors": overlaps,
        "split": "Same 70/15/15 random-state-42 stratified split as tuning; refit on 85%, evaluate on 15%",
        "evaluation_caveat": "Test split previously evaluated for Test 14; both sets originate from CIC-IDS2017 captures. Independent-capture validation still needed.",
    })
    save_json(RESULTS_DIR / "data_quality.json", quality)
    (RESULTS_DIR / "feature_names.txt").write_text("\n".join(features) + "\n", encoding="utf-8")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("classifier", RandomForestClassifier(
            **PARAMETERS, random_state=RANDOM_STATE, n_jobs=-1
        )),
    ])
    print("\nTraining Test 16 on training + validation flows...", flush=True)
    start = time.perf_counter()
    pipeline.fit(X_trainval, y_trainval)
    training_seconds = time.perf_counter() - start
    print(f"Training completed in {training_seconds:.1f}s")
    print("Evaluating Test 16 on same 15% test split used for Test 14...", flush=True)
    predictions = pipeline.predict(X_test)
    metrics = make_report(y_test, predictions, features, pipeline, training_seconds)

    joblib.dump({
        "pipeline": pipeline,
        "features": features,
        "classes": CLASSES,
        "source_files": DATA_FILES,
        "random_state": RANDOM_STATE,
        "hyperparameters": PARAMETERS,
        "selected_test_id": TEST_ID,
        "method": "Deduplicate before stratified 70/15/15 split; refit on 85%; evaluate on 15%",
        "note": "Within-capture CIC-IDS2017 data; held-out test already used for Test 14, not fresh independent-network validation.",
    }, MODEL_PATH)
    maybe_compare_with_test14(metrics)
    (RESULTS_DIR / "summary.txt").write_text(
        f"Selected configuration: {TEST_ID}\n"
        f"Parameters: {PARAMETERS}\n"
        f"Features: {len(features)} (Destination Port retained)\n"
        f"Train+validation rows: {len(X_trainval):,}\n"
        f"Test rows: {len(X_test):,}\n"
        f"Accuracy: {metrics['accuracy']:.4%}\n"
        f"Macro F1: {metrics['macro_f1']:.4%}\n"
        f"BENIGN -> DoS Hulk false alarms: {metrics['benign_to_hulk_fp']}\n"
        f"Hulk recall: {metrics['hulk_recall']:.4%}\n"
        f"Model: {MODEL_PATH}\n"
        "Limitation: Same source captures; final split already examined for Test 14.\n",
        encoding="utf-8",
    )
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved reports: {RESULTS_DIR}")
    print("Your old models and tuning results were not modified.")


if __name__ == "__main__":
    main()
