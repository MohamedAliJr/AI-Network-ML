"""Diagnose BENIGN -> DoS Hulk errors from the SAVED nine-class Random Forest.

Copy this file alongside train_nine_class_dos.py. It imports the original data
preparation functions, recreates the deterministic 80/20 test split, loads the
existing model (NO retraining), verifies the saved confusion matrix when present,
and analyzes BENIGN flows mistakenly predicted as DoS Hulk.

Reports: results/analyze_hulk_false_positives/
"""

from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

import train_nine_class_dos as original

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / Path(__file__).stem
MODEL_PATH = ROOT / "models" / original.MODEL_FILENAME
PREVIOUS_MATRIX = ROOT / "results" / "train_nine_class_dos" / "confusion_matrix.csv"
BENIGN = "BENIGN"
ATTACK = "DoS Hulk"


def replay_test_set():
    """Reproduce EXACTLY the original training program's deterministic split."""
    print("1/5 Replaying the original CSV preparation (no training)...", flush=True)
    candidates = original.discover_shared_features()
    data, _, source_info = original.read_all_rows(candidates)
    clean, features, quality = original.select_features_and_deduplicate(data, candidates)
    y = clean["Label"].astype(str)
    X = clean[features]
    # Keep the same order, pandas types, and arguments as the original script.
    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=original.TEST_SIZE,
        stratify=y,
        random_state=original.RANDOM_STATE,
    )
    print(f"Reconstructed test set: {len(X_test):,} flows", flush=True)
    return data, source_info, X_test, y_test, features, quality


def load_model_and_verify(features, X_test, y_test):
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Model missing: {MODEL_PATH}\nRun train_nine_class_dos.py first.")
    print("2/5 Loading the SAVED Random Forest and predicting test flows...", flush=True)
    saved = joblib.load(MODEL_PATH)
    if not isinstance(saved, dict) or "pipeline" not in saved:
        raise SystemExit("Unexpected saved model format. Expected a dictionary with 'pipeline'.")
    if list(saved.get("features", [])) != list(features):
        raise SystemExit("Feature list differs from the saved model. Use the same original datasets and training script.")
    if saved.get("random_state") != original.RANDOM_STATE:
        raise SystemExit("Saved model random_state differs from the training script.")
    pipe = saved["pipeline"]
    predicted = pipe.predict(X_test)
    cm = confusion_matrix(y_test, predicted, labels=original.CLASSES)
    # Never claim to analyze the previous mistakes when predictions differ.
    if PREVIOUS_MATRIX.is_file():
        expected = pd.read_csv(PREVIOUS_MATRIX, index_col=0)
        expected = expected.reindex(index=original.CLASSES, columns=original.CLASSES)
        if expected.isna().any().any() or not np.array_equal(
            expected.to_numpy(dtype=np.int64), cm
        ):
            raise SystemExit(
                "STOP: reconstructed predictions do not match the saved original confusion matrix.\n"
                "The CSVs, model, training script, or library versions may have changed.\n"
                "No diagnosis has been saved: we must analyze the SAME held-out flows."
            )
        print("Confirmed: reconstructed confusion matrix matches the original exactly.")
    else:
        print("WARNING: Original confusion_matrix.csv missing; exact-run verification unavailable.")
        print("Predictions use the original split algorithm and the saved model, but are not independently verified.")
    return pipe, predicted, cm, PREVIOUS_MATRIX.is_file()


def make_provenance(data, sources, features, error_X):
    """Identify which source CSV each unique false-positive fingerprint came from.

    This uses the FIRST matching BENIGN row in the original concatenated input.
    'included_row_position' is an ordinal among included rows, NOT a raw CSV line.
    """
    if error_X.empty:
        return pd.DataFrame(columns=["source_file", "included_row_position"], index=error_X.index)
    print("3/5 Identifying which original CSVs contain the false positives...", flush=True)
    query_fps = pd.util.hash_pandas_object(error_X[features], index=False).to_numpy(dtype=np.uint64)
    orig_fps = pd.util.hash_pandas_object(data[features], index=False).to_numpy(dtype=np.uint64)
    included = np.isin(orig_fps, query_fps) & (data["Label"].to_numpy() == BENIGN)
    matching_positions = np.flatnonzero(included)
    first_by_hash = {}
    for pos in matching_positions:
        first_by_hash.setdefault(int(orig_fps[pos]), int(pos))
    indices = [first_by_hash.get(int(fp), -1) for fp in query_fps]
    file_ends = np.cumsum([sources[name]["included_rows"] for name in original.DATA_FILES])
    file_starts = np.r_[0, file_ends[:-1]]
    filenames = []
    local_positions = []
    for i in indices:
        if i < 0:
            filenames.append("unmatched")
            local_positions.append(-1)
        else:
            file_num = int(np.searchsorted(file_ends, i, side="right"))
            filenames.append(original.DATA_FILES[file_num])
            local_positions.append(int(i - file_starts[file_num]))
    return pd.DataFrame({
        "source_file": filenames,
        "included_row_position": local_positions,
    }, index=error_X.index)


def group_metrics(X_test, y_true, predictions, features, classifier):
    labels = y_true.to_numpy()
    false_positive_mask = (labels == BENIGN) & (predictions == ATTACK)
    correct_benign_mask = (labels == BENIGN) & (predictions == BENIGN)
    correct_hulk_mask = (labels == ATTACK) & (predictions == ATTACK)
    X_fp = X_test.loc[false_positive_mask]
    X_bn = X_test.loc[correct_benign_mask]
    X_hk = X_test.loc[correct_hulk_mask]

    ranking = pd.Series(
        classifier.feature_importances_, index=features, name="global_importance"
    )
    rows = []
    for feature in features:
        bn = X_bn[feature]
        fp = X_fp[feature]
        hk = X_hk[feature]
        bn_m = float(bn.median()) if bn.notna().any() else np.nan
        fp_m = float(fp.median()) if fp.notna().any() else np.nan
        hk_m = float(hk.median()) if hk.notna().any() else np.nan
        bn_iqr = float(bn.quantile(.75) - bn.quantile(.25)) if bn.notna().any() else np.nan
        # Normalize shifts by benign spread and a small data-scale floor.
        scale = max(bn_iqr if np.isfinite(bn_iqr) else 0,
                    (abs(bn_m) if np.isfinite(bn_m) else 0) * 1e-6, 1e-9)
        deviation = abs(fp_m - bn_m) / scale if np.isfinite(fp_m) and np.isfinite(bn_m) else np.nan
        is_closer = (abs(fp_m - hk_m) < abs(fp_m - bn_m)) if all(
            np.isfinite(k) for k in [fp_m, hk_m, bn_m]
        ) else False
        rows.append({
            "feature": feature,
            "correct_benign_median": bn_m,
            "false_positive_median": fp_m,
            "correct_hulk_median": hk_m,
            "correct_benign_q25": float(bn.quantile(.25)),
            "correct_benign_q75": float(bn.quantile(.75)),
            "false_positive_q25": float(fp.quantile(.25)),
            "false_positive_q75": float(fp.quantile(.75)),
            "correct_hulk_q25": float(hk.quantile(.25)),
            "correct_hulk_q75": float(hk.quantile(.75)),
            "distance_from_benign_in_benign_iqr": deviation,
            "false_positive_median_closer_to_hulk": is_closer,
            "global_importance": float(ranking[feature]),
        })
    comparison = pd.DataFrame(rows)
    # Priority is exploratory: features must matter to the forest AND differ
    # from ordinary benign values. It does NOT explain individual predictions.
    comparison["exploration_score"] = comparison["global_importance"] * np.minimum(
        comparison["distance_from_benign_in_benign_iqr"].fillna(0).clip(lower=0), 10
    )
    comparison.sort_values("exploration_score", ascending=False, inplace=True)
    return false_positive_mask, X_fp, X_bn, X_hk, comparison


def save_feature_plot(X_bn, X_fp, X_hk, comparison):
    if X_fp.empty:
        return False
    candidates = [f for f in comparison["feature"] if (
        X_fp[f].notna().sum() > 0 and X_bn[f].notna().sum() > 0 and X_hk[f].notna().sum() > 0
    )]
    selected = candidates[:4]
    if not selected:
        return False
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, feat in zip(axes.flat, selected):
        groups = [(X_bn, "Correct BENIGN"), (X_fp, "BENIGN -> Hulk"), (X_hk, "Correct Hulk")]
        for df, group_name in groups:
            values = df[feat].dropna().to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if len(values) > 5000:
                values = values[rng.choice(len(values), 5000, replace=False)]
            # Signed log makes mixed-magnitude features easier to compare.
            transformed = np.sign(values) * np.log1p(np.abs(values))
            if len(transformed):
                ax.hist(transformed, bins=40, alpha=.4, density=True, label=group_name)
        ax.set_title(feat, fontsize=10)
        ax.set_xlabel("signed log(1 + |feature value|)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)
    for ax in axes.flat[len(selected):]:
        ax.axis("off")
    fig.suptitle("Exploratory feature distributions; sample up to 5,000 per group")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "feature_comparison.png", dpi=160)
    plt.close(fig)
    return True


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== BENIGN -> DoS Hulk false-positive investigation ===", flush=True)
    data, sources, X_test, y_test, features, quality = replay_test_set()
    pipeline, predictions, matrix, verified = load_model_and_verify(features, X_test, y_test)
    model_classes = list(pipeline.named_steps["classifier"].classes_)
    for name in [BENIGN, ATTACK]:
        if name not in model_classes:
            raise SystemExit(f"Saved classifier does not support required class: {name}")
    fp_mask, X_fp, X_bn, X_hk, comparison = group_metrics(
        X_test, y_test, predictions, features, pipeline.named_steps["classifier"]
    )
    count = len(X_fp)
    normal_count = int((y_test.to_numpy() == BENIGN).sum())
    print(f"Identified {count:,} BENIGN -> DoS Hulk false positives among {normal_count:,} BENIGN test flows.")
    if count != 111:
        print("NOTE: Earlier reported experiment had 111 such cases. Verify the original output if unexpected.")
    print("4/5 Computing prediction confidence and comparing flow features...", flush=True)
    if count:
        probabilities = pipeline.predict_proba(X_fp)
        benign_p = probabilities[:, model_classes.index(BENIGN)]
        hulk_p = probabilities[:, model_classes.index(ATTACK)]
        chosen_confidence = probabilities.max(axis=1)
    else:
        benign_p = hulk_p = chosen_confidence = np.empty(0, dtype=float)
    confidence = pd.DataFrame({
        "cleaned_dataset_index": X_fp.index.to_numpy(),
        "actual_label": BENIGN,
        "predicted_label": ATTACK,
        "probability_BENIGN": benign_p,
        "probability_DoS_Hulk": hulk_p,
        "probability_predicted_class": chosen_confidence,
    }, index=X_fp.index)
    provenance = make_provenance(data, sources, features, X_fp)
    confidence = confidence.join(provenance)
    confidence.to_csv(RESULTS_DIR / "prediction_confidence.csv", index=False)
    output = confidence.join(X_fp)
    output.to_csv(RESULTS_DIR / "false_positives.csv", index=False)
    comparison.to_csv(RESULTS_DIR / "feature_comparison.csv", index=False)
    created_plot = save_feature_plot(X_bn, X_fp, X_hk, comparison)

    by_source = confidence["source_file"].value_counts().to_dict() if count else {}
    confidence_summary = {
        "median_hulk_probability": float(np.median(hulk_p)) if count else None,
        "min_hulk_probability": float(hulk_p.min()) if count else None,
        "max_hulk_probability": float(hulk_p.max()) if count else None,
        "hulk_probability_over_0_9": int(np.count_nonzero(hulk_p >= .90)),
    }
    summary = {
        "saved_original_confusion_matrix_matched": verified,
        "original_model_path": str(MODEL_PATH),
        "test_flows": int(len(X_test)),
        "benign_test_flows": normal_count,
        "benign_misclassified_as_hulk": count,
        "benign_to_hulk_rate_pct": (100 * count / normal_count) if normal_count else None,
        "correct_benign_comparison_flows": int(len(X_bn)),
        "correct_hulk_comparison_flows": int(len(X_hk)),
        "sources_of_false_positives": {str(k): int(v) for k, v in by_source.items()},
        "confidence": confidence_summary,
        "graph_generated": created_plot,
        "notes": [
            "This analysis reuses the saved model; it does not train or modify it.",
            "Feature medians and global feature importance show associations, not causes or individual SHAP explanations.",
            "The source row position is within included target-class rows; not necessarily the physical CSV line.",
            "The original split includes potentially correlated same-capture flows, so conclusions are provisional.",
            "Class probabilities from Random Forest may not be calibrated real-world probabilities.",
        ],
    }
    (RESULTS_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary_lines = [
        "BENIGN -> DoS Hulk false-positive investigation",
        "=" * 55,
        f"Reproduced the original saved confusion matrix: {verified}",
        f"Test flows: {len(X_test):,}",
        f"BENIGN test flows: {normal_count:,}",
        f"BENIGN -> DoS Hulk: {count:,} ({100 * count / normal_count:.4f}% of normal test flows)",
        f"Correct BENIGN comparison flows: {len(X_bn):,}",
        f"Correct DoS Hulk comparison flows: {len(X_hk):,}",
        "", "False-positive source CSVs:",
    ]
    summary_lines += [f"  {file_name}: {n:,}" for file_name, n in by_source.items()] or ["  No matching flows."]
    summary_lines += ["", "Random Forest confidence for incorrect Hulk predictions:"]
    if count:
        summary_lines += [
            f"  DoS Hulk probability: median {np.median(hulk_p):.3f}; min {hulk_p.min():.3f}; max {hulk_p.max():.3f}",
            f"  Hulk probability >= 90%: {np.count_nonzero(hulk_p >= .90):,} / {count:,}",
        ]
    summary_lines += ["", "Top features to inspect (descriptive differences, not causal explanations):"]
    for _, r in comparison.head(10).iterrows():
        summary_lines.append(
            f"  {r['feature']}: BENIGN median={r['correct_benign_median']:.5g}, "
            f"false-positive median={r['false_positive_median']:.5g}, "
            f"Hulk median={r['correct_hulk_median']:.5g}, "
            f"global importance={r['global_importance']:.4f}"
        )
    summary_lines += [
        "", "CAUTIONS:",
        "  - This diagnostic does not retrain the model or establish causation.",
        "  - Global feature importance is not a SHAP explanation for a particular flow.",
        "  - Model probabilities are not necessarily calibrated.",
        "  - Same-capture test flows can be correlated even after deduplication.",
    ]
    (RESULTS_DIR / "analysis_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("5/5 Finished. Reports saved in:", RESULTS_DIR)
    print("Top feature candidates:", ", ".join(comparison["feature"].head(5)))
    print("Source counts:", by_source)
    if count:
        print(f"Median predicted DoS Hulk probability on these errors: {np.median(hulk_p):.3f}")
    print("Open analysis_summary.txt, feature_comparison.csv, and feature_comparison.png first.")
    print("The original rf_nine_class_dos.joblib was NOT modified.")


if __name__ == "__main__":
    main()
