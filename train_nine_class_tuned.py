"""Tune the existing nine-class CIC-IDS2017 Random Forest in ONE run.

Keep this file NEXT TO train_nine_class_dos.py in phase1_ai_starter/.
Uses the exact same four CSV files, target labels, numeric feature selection,
and pre-split feature-vector deduplication as the nine-class baseline.

Outputs: results/train_nine_class_tuned/test01/, test02/, ...
         results/train_nine_class_tuned/comparison.csv, best_configuration.json,
         results/train_nine_class_tuned/final_test/
Model:   models/rf_nine_class_tuned.joblib

Validation is used to select hyperparameters; final test is evaluated ONCE.
Within-capture stratified split is NOT an independent-network evaluation.
"""

from __future__ import annotations

import argparse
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
    recall_score,
)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.pipeline import Pipeline

# Reuse YOUR ORIGINAL preparation to keep exactly the same labels, 68 features,
# numeric cleaning, conflicting-label handling, and duplicate removal.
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
        "Place train_nine_class_tuned.py alongside train_nine_class_dos.py "
        "in your existing phase1_ai_starter folder.\n"
        f"Original error: {exc}"
    ) from exc

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / Path(__file__).stem
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "rf_nine_class_tuned.joblib"

# FULL GRID: 2 x 2 x 2 x 2 = 16 different configurations.
# Keep all 68 input features, including Destination Port.
# To ALSO tune tree count, change [80] to [80, 120] (32 configurations).
SEARCH_GRID = {
    "n_estimators": [80],
    "max_depth": [18, 26],
    "min_samples_leaf": [1, 4],
    "max_features": ["sqrt", 0.5],
    "class_weight": [None, "balanced_subsample"],
}

TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15
# Choose by highest validation macro F1, then fewer BENIGN->Hulk errors,
# then greater Hulk recall. This is not selection on the final test set.
SELECTION_RULE = "max validation macro_f1; then min benign_to_hulk_fp; then max hulk_recall"


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def check_overlap(left: pd.DataFrame, right: pd.DataFrame, label: str) -> None:
    left_hash = pd.util.hash_pandas_object(left, index=False)
    right_hash = pd.util.hash_pandas_object(right, index=False)
    overlaps = int(right_hash.isin(left_hash).sum())
    print(f"Identical feature vectors, {label}: {overlaps}")
    if overlaps:
        raise RuntimeError(f"Unexpected feature overlap: {label}")


def evaluate(y_true, y_pred, folder: Path, title: str) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_true, y_pred, labels=CLASSES, zero_division=0, digits=4)
    (folder / "classification_report.txt").write_text(report, encoding="utf-8")
    matrix = confusion_matrix(y_true, y_pred, labels=CLASSES)
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(
        folder / "confusion_matrix.csv", index_label="actual/predicted"
    )
    fig, ax = plt.subplots(figsize=(13, 10))
    ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False, xticks_rotation=45
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    per_class = classification_report(
        y_true, y_pred, labels=CLASSES, zero_division=0, output_dict=True
    )
    pd.DataFrame([
        {
            "class": label,
            "precision": per_class[label]["precision"],
            "recall": per_class[label]["recall"],
            "f1_score": per_class[label]["f1-score"],
            "support": int(per_class[label]["support"]),
        }
        for label in CLASSES
    ]).to_csv(folder / "per_class_metrics.csv", index=False)

    benign_index = CLASSES.index("BENIGN")
    hulk_index = CLASSES.index("DoS Hulk")
    benign_to_hulk_fp = int(matrix[benign_index, hulk_index])
    benign_false_alarms = int(matrix[benign_index, :].sum() - matrix[benign_index, benign_index])
    attacks_missed_as_benign = int(matrix[:, benign_index].sum() - matrix[benign_index, benign_index])
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
        "benign_to_hulk_fp": benign_to_hulk_fp,
        "benign_false_alarms_all_attacks": benign_false_alarms,
        "attacks_missed_as_benign": attacks_missed_as_benign,
        "benign_to_hulk_rate": float(benign_to_hulk_fp / matrix[benign_index, :].sum()),
        "hulk_recall": float(per_class["DoS Hulk"]["recall"]),
        "ssh_recall": float(per_class["SSH-Patator"]["recall"]),
        "test_or_validation_flows": int(len(y_true)),
    }
    save_json(folder / "metrics.json", metrics)
    return metrics


def train_rf(parameters: dict) -> RandomForestClassifier:
    return RandomForestClassifier(
        **parameters,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate many nine-class RF hyperparameter combinations.")
    parser.add_argument(
        "--max-tests", type=int, default=None,
        help="Optional limit for a trial run (e.g. --max-tests 3). Default: all 16 tests."
    )
    args = parser.parse_args()

    grid = list(ParameterGrid(SEARCH_GRID))
    if args.max_tests is not None:
        if args.max_tests < 1:
            parser.error("--max-tests must be positive")
        grid = grid[:args.max_tests]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== NINE-CLASS RANDOM FOREST TUNING: {len(grid)} COMBINATIONS ===", flush=True)
    print("Destination Port is INCLUDED in all configurations.")
    print("Reading and cleaning the complete CIC-IDS2017 data ...", flush=True)

    candidates = discover_shared_features()
    raw, original_counts, csv_info = read_all_rows(candidates)
    clean, features, quality = select_features_and_deduplicate(raw, candidates)
    del raw
    gc.collect()

    # One fixed, stratified 70/15/15 split shared by ALL configurations.
    X = clean[features]
    y = clean["Label"].astype(str)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=VALIDATION_SIZE / (1.0 - TEST_SIZE),
        stratify=y_trainval,
        random_state=RANDOM_STATE,
    )
    del clean, X, y
    gc.collect()
    print(f"\nSplit: training={len(X_train):,}, validation={len(X_val):,}, "
          f"untouched testing={len(X_test):,}")
    check_overlap(X_train, X_val, "train vs validation")
    check_overlap(X_train, X_test, "train vs test")
    check_overlap(X_val, X_test, "validation vs test")

    distribution = pd.DataFrame({
        "after_cleaning": y_trainval.value_counts().add(y_test.value_counts(), fill_value=0),
        "training": y_train.value_counts(),
        "validation": y_val.value_counts(),
        "testing": y_test.value_counts(),
    }).reindex(CLASSES).fillna(0).astype(int)
    distribution.to_csv(RESULTS_DIR / "class_distribution.csv", index_label="class")
    print("\nClass distribution:\n" + distribution.to_string())
    quality.update({
        "original_class_counts": {c: int(original_counts[c]) for c in CLASSES},
        "source_files": csv_info,
        "feature_names": features,
        "split": {"training": len(X_train), "validation": len(X_val), "testing": len(X_test)},
        "selection_rule": SELECTION_RULE,
        "limits": "Same CIC-IDS2017 captures; not an independent-network test.",
    })
    save_json(RESULTS_DIR / "data_quality.json", quality)
    (RESULTS_DIR / "feature_names.txt").write_text("\n".join(features) + "\n", encoding="utf-8")

    # Fit preprocessing on TRAINING ONLY, then reuse the *identical* transformed
    # inputs for every candidate. The test set is not transformed/predicted yet.
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_tr = imputer.fit_transform(X_train).astype(np.float32, copy=False)
    X_va = imputer.transform(X_val).astype(np.float32, copy=False)

    rows = []
    for test_num, params in enumerate(grid, start=1):
        test_id = f"test{test_num:02d}"
        test_dir = RESULTS_DIR / test_id
        test_dir.mkdir(parents=True, exist_ok=True)
        save_json(test_dir / "parameters.json", {
            **params, "random_state": RANDOM_STATE, "n_jobs": -1,
            "selection_data": "validation only",
        })
        print(f"\n[{test_num}/{len(grid)}] {test_id}: {params}", flush=True)
        model = train_rf(params)
        start = time.perf_counter()
        model.fit(X_tr, y_train)
        train_seconds = time.perf_counter() - start
        pred = model.predict(X_va)
        metrics = evaluate(y_val, pred, test_dir, f"{test_id}: validation confusion matrix")
        feature_importance = pd.Series(
            model.feature_importances_, index=features, name="importance"
        ).sort_values(ascending=False)
        feature_importance.to_csv(test_dir / "feature_importance.csv", header=True)
        (test_dir / "summary.txt").write_text(
            f"{test_id}\nParameters: {params}\n"
            f"Validation macro F1: {metrics['macro_f1']:.6%}\n"
            f"Validation BENIGN -> DoS Hulk false alarms: {metrics['benign_to_hulk_fp']}\n"
            f"Validation DoS Hulk recall: {metrics['hulk_recall']:.6%}\n",
            encoding="utf-8",
        )
        row = {
            "test_id": test_id,
            **params,
            "training_seconds": round(train_seconds, 2),
            **metrics,
        }
        rows.append(row)
        comparison = pd.DataFrame(rows)
        # Save after EACH test, so earlier results survive any interruption.
        comparison.to_csv(RESULTS_DIR / "comparison.csv", index=False)
        print(f"    Macro F1: {metrics['macro_f1']:.4%} | "
              f"BENIGN->Hulk: {metrics['benign_to_hulk_fp']} | "
              f"Hulk recall: {metrics['hulk_recall']:.4%} | "
              f"Train time: {train_seconds:.1f}s", flush=True)
        del model, pred
        gc.collect()

    # Select the winner using only VALIDATION results.
    comparison = pd.DataFrame(rows).sort_values(
        by=["macro_f1", "benign_to_hulk_fp", "hulk_recall", "accuracy"],
        ascending=[False, True, False, False],
        kind="mergesort",
    )
    comparison.insert(0, "validation_rank", range(1, len(comparison) + 1))
    comparison.to_csv(RESULTS_DIR / "comparison_ranked.csv", index=False)
    best_id = str(comparison.iloc[0]["test_id"])
    best_params = next(params for i, params in enumerate(grid, start=1) if f"test{i:02d}" == best_id)
    save_json(RESULTS_DIR / "best_configuration.json", {
        "test_id": best_id,
        "parameters": best_params,
        "validation_metrics": {k: float(comparison.iloc[0][k]) for k in [
            "macro_f1", "accuracy", "hulk_recall", "ssh_recall", "benign_to_hulk_rate"
        ]},
        "benign_to_hulk_fp": int(comparison.iloc[0]["benign_to_hulk_fp"]),
        "selection_rule": SELECTION_RULE,
        "note": "Selected using validation metrics; final test data not used to choose settings.",
    })
    print(f"\nBEST VALIDATION CONFIGURATION: {best_id} | {best_params}")

    # Compare with a fresh training run that uses the ORIGINAL hyperparameters
    # on the same training/validation rows. The old saved model cannot be
    # compared fairly here because it has seen these new holdout rows.
    baseline_params = {
        "n_estimators": 80, "max_depth": 18, "min_samples_leaf": 1,
        "max_features": "sqrt", "class_weight": "balanced_subsample",
    }
    baseline_row = next((row for row in rows if all(
        row[p] == v for p, v in baseline_params.items()
    )), None)
    if baseline_row is not None:
        comparison_fields = ["test_id", "macro_f1", "benign_to_hulk_fp", "hulk_recall", "accuracy"]
        baseline_vs_best = pd.DataFrame([
            {"configuration": "original_parameters", **{k: baseline_row[k] for k in comparison_fields}},
            {"configuration": "best_tuned", **{k: comparison.iloc[0][k] for k in comparison_fields}},
        ])
        baseline_vs_best.to_csv(RESULTS_DIR / "baseline_vs_best_validation.csv", index=False)
        print("Original vs best (SAME validation set):")
        print(baseline_vs_best.to_string(index=False))
    else:
        print("Original baseline settings were not among the limited tests; "
              "run without --max-tests to include them.")

    # Now—and only now—fit the winning configuration on TRAIN + VALIDATION.
    # The final testing set remains untouched until this step.
    del X_tr, X_va, imputer
    gc.collect()
    print("\nRefitting best configuration on training + validation flows...", flush=True)
    final_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("classifier", train_rf(best_params)),
    ])
    final_pipeline.fit(X_trainval, y_trainval)
    print("Evaluating ONCE on the untouched 15% testing set...", flush=True)
    final_predictions = final_pipeline.predict(X_test)
    final_dir = RESULTS_DIR / "final_test"
    final_metrics = evaluate(y_test, final_predictions, final_dir, "Final tuned RF — untouched test set")
    ranking = pd.Series(
        final_pipeline.named_steps["classifier"].feature_importances_,
        index=features, name="importance",
    ).sort_values(ascending=False)
    ranking.to_csv(final_dir / "feature_importance.csv", header=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ranking.head(20).sort_values().plot.barh(ax=ax)
    ax.set_xlabel("Random Forest feature importance (not causal)")
    ax.set_title("Final tuned model: top 20 features")
    fig.tight_layout()
    fig.savefig(final_dir / "top20_features.png", dpi=140)
    plt.close(fig)

    joblib.dump({
        "pipeline": final_pipeline,
        "features": features,
        "classes": CLASSES,
        "source_files": DATA_FILES,
        "random_state": RANDOM_STATE,
        "hyperparameters": best_params,
        "selected_test_id": best_id,
        "method": "Deduplicate before 70/15/15 stratified split; choose on validation; refit on train+val",
        "note": "Same-capture CIC-IDS2017 benchmark; independent-capture test still needed",
    }, MODEL_PATH)

    print("\n=== FINAL TEST RESULTS ===")
    print((final_dir / "classification_report.txt").read_text(encoding="utf-8"))
    print(f"Final accuracy: {final_metrics['accuracy']:.4%} | "
          f"Macro F1: {final_metrics['macro_f1']:.4%}")
    print(f"BENIGN -> DoS Hulk false alarms (NEW test split): "
          f"{final_metrics['benign_to_hulk_fp']}")
    print(f"\nSaved results: {RESULTS_DIR}")
    print(f"Saved best model: {MODEL_PATH}")
    print("CAUTION: Previous 111 false alarms were on a DIFFERENT test split; do not compare raw counts directly.")
    print("CAUTION: Same-capture scores are not evidence of performance on new networks.")


if __name__ == "__main__":
    main()
