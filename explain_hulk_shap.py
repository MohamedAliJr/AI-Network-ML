r"""Explain selected BENIGN -> DoS Hulk false positives of the SAVED RF model.

Requires previously generated results/analyze_hulk_false_positives/false_positives.csv
and models/rf_nine_class_dos.joblib. Does NOT retrain the classifier.

Install SHAP with:  .\.venv\Scripts\python.exe -m pip install shap
Outputs are written to results/explain_hulk_shap/.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'models' / 'rf_nine_class_dos.joblib'
FP_PATH = ROOT / 'results' / 'analyze_hulk_false_positives' / 'false_positives.csv'
OUTPUT = ROOT / 'results' / Path(__file__).stem
MAX_FLOWS = 15  # Start with 15 representative false alarms; raise to 111 later.
TARGET = 'DoS Hulk'


def main():
    if not MODEL_PATH.exists():
        raise SystemExit(f'Cannot find saved model: {MODEL_PATH}')
    if not FP_PATH.exists():
        raise SystemExit(f'Cannot find false-positive file: {FP_PATH}\nRun analyze_hulk_false_positives.py first.')

    saved = joblib.load(MODEL_PATH)
    if not isinstance(saved, dict) or 'pipeline' not in saved or 'features' not in saved:
        raise SystemExit('Unexpected saved model format. Expected the 9-class training script output.')

    pipeline = saved['pipeline']
    features = list(saved['features'])
    classifier = pipeline.named_steps['classifier']
    imputer = pipeline.named_steps['imputer']
    classes = list(classifier.classes_)
    if TARGET not in classes:
        raise SystemExit(f'{TARGET} is missing from the trained classes.')

    data = pd.read_csv(FP_PATH)
    if data.empty:
        raise SystemExit('The false-positive CSV is empty. No SHAP explanation needed.')
    missing = set(features) - set(data.columns)
    if missing:
        raise SystemExit(f'Missing model input columns: {sorted(missing)}')
    if 'actual_label' in data and (data['actual_label'] != 'BENIGN').any():
        raise SystemExit('Unexpected actual labels: expected all BENIGN.')

    # Spread selections across the model's DoS Hulk scores (low to high).
    if 'probability_DoS_Hulk' in data:
        data = data.sort_values('probability_DoS_Hulk', kind='stable')
    selected = data.iloc[np.unique(np.linspace(0, len(data)-1, num=min(MAX_FLOWS, len(data)), dtype=int))].copy()
    X = selected[features]

    predicted = pipeline.predict(X)
    if not np.all(predicted == TARGET):
        raise SystemExit('The saved model does not predict DoS Hulk for every selected record. Stop and verify artifacts.')
    probabilities = pipeline.predict_proba(X)[:, classes.index(TARGET)]

    # The classifier was trained on imputed data, so explain the exact
    # numbers seen by its decision trees (same order as model features).
    X_imputed = pd.DataFrame(imputer.transform(X), columns=features, index=X.index)
    print(f'Explaining {len(selected)} of {len(data)} BENIGN -> DoS Hulk flows...')
    explainer = shap.TreeExplainer(classifier, feature_perturbation='tree_path_dependent')
    explanations = explainer(X_imputed)
    class_exp = explanations[..., classes.index(TARGET)]

    # scikit-learn RandomForestClassifier tree outputs are class probabilities.
    reconstructed = class_exp.base_values + class_exp.values.sum(axis=1)
    if not np.allclose(reconstructed, probabilities, rtol=1e-4, atol=1e-5):
        raise SystemExit('SHAP values did not reconstruct model probability; check SHAP compatibility.')

    OUTPUT.mkdir(parents=True, exist_ok=True)
    shap_values = pd.DataFrame(class_exp.values, columns=features)
    shap_values.insert(0, 'cleaned_dataset_index', selected.get('cleaned_dataset_index', pd.Series(X.index)).to_numpy())
    shap_values.insert(1, 'probability_DoS_Hulk', probabilities)
    shap_values.to_csv(OUTPUT / 'shap_contributions_by_flow.csv', index=False)

    top = (pd.DataFrame({
        'feature': features,
        'mean_abs_shap_for_hulk': np.abs(class_exp.values).mean(axis=0),
        'mean_signed_shap_for_hulk': class_exp.values.mean(axis=0),
    }).sort_values('mean_abs_shap_for_hulk', ascending=False))
    top.to_csv(OUTPUT / 'top_shap_features.csv', index=False)

    shap.plots.bar(class_exp, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(OUTPUT / 'shap_summary.png', dpi=160, bbox_inches='tight')
    plt.close('all')

    # Choose low, middle and high-score examples for detailed waterfall plots.
    for position in sorted(set([0, len(X)//2, len(X)-1])):
        shap.plots.waterfall(class_exp[position], max_display=12, show=False)
        plt.tight_layout()
        plt.savefig(OUTPUT / f'waterfall_flow_{position+1}.png', dpi=160, bbox_inches='tight')
        plt.close('all')

    (OUTPUT / 'README_RESULTS.txt').write_text(
        f'Explained {len(selected)} / {len(data)} false positives.\n'
        'SHAP target: DoS Hulk (multiclass Random Forest output).\n'
        'Positive values push the model toward DoS Hulk; negative values push away.\n'
        'Tree-path-dependent explanations are model explanations, not proof of causation.\n'
        'Graphs summarize the selected subset, not necessarily all 111 false alarms.\n', encoding='utf-8'
    )
    print('Top features for the selected false alarms:')
    print(top.head(10).to_string(index=False))
    print(f'Finished. Saved outputs in: {OUTPUT}')
    print('The trained Random Forest has NOT been modified.')


if __name__ == '__main__':
    main()
