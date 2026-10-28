# Phase 1 — AI Network Anomaly Detection (starter)

This is an educational **supervised baseline** for CIC-IDS2017. It identifies whether a flow is `BENIGN` or `DDoS`/attack in the Friday afternoon DDoS capture. It is **not yet** a general anomaly detector or real-time IDS.

## 1. Download one dataset file

Get `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` (about 77 MB):

- Original publisher: https://www.unb.ca/cic/datasets/ids-2017.html
- Convenient community-hosted single CSV: https://huggingface.co/datasets/San0160/CICIDS-2017/blob/main/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv

Save the file in this project's `data/` folder, keeping its original filename.

## 2. Open in VS Code (Windows PowerShell terminal)

Open the **phase1_ai_starter** folder in VS Code. Run:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Using the venv's Python directly avoids PowerShell activation-policy issues.

For VS Code's Run Python File control: choose `Python: Select Interpreter` from the Command Palette and select `.venv\Scripts\python.exe`.

## 3. Inspect and train

```powershell
.\.venv\Scripts\python.exe inspect_dataset.py
.\.venv\Scripts\python.exe train_model.py
```

The training script prints the class counts, a confusion matrix, precision, recall, and F1-score. It also saves:

- `models/random_forest.joblib` — trained model and selected feature names
- `results/confusion_matrix.png` — performance chart
- `results/feature_importance.png` — feature contribution overview

## 4. What happens inside the code?

1. Read labeled CSV flows from CIC-IDS2017.
2. Select ten numerical network-flow features and remove exact duplicate feature/label rows.
3. Convert missing/infinite values to NaN; impute missing features using the *training* data median.
4. Make an 80% training / 20% test split with similar class proportions.
5. Train a `RandomForestClassifier` and predict the held-out flows.
6. Save evaluation graphics and the model.

## Important limitations

- These two classes come from **one capture**. A high test score does not establish that the model generalizes to new network environments or other attack categories.
- This is **supervised attack detection**, not Isolation Forest anomaly detection. Implement unsupervised anomaly detection as the next experiment.
- Use different dates/captures and additional attack categories in later experiments. Investigate label leakage and duplicates in all CSVs.
- Do not upload large datasets to GitHub. The `.gitignore` keeps CSVs and trained model artifacts out of the repo.
- Loading `.joblib` from an untrusted party is unsafe: only load your own trained model files.

## Reference

Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*. ICISSP.
