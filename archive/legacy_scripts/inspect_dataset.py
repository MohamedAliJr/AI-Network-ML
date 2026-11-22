"""Inspect the CIC-IDS2017 CSV before training a model."""
from pathlib import Path
import pandas as pd

CSV_PATH = Path(__file__).parent / "data" / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

if not CSV_PATH.is_file():
    raise SystemExit(f"Dataset not found: {CSV_PATH}\nPlace the downloaded CSV inside the data folder.")

df = pd.read_csv(CSV_PATH, low_memory=False)
df.columns = [column.strip() for column in df.columns]
df = df.loc[:, ~df.columns.duplicated()]

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
if "Label" not in df.columns:
    raise SystemExit("Missing Label column. Check that this is a CIC-IDS2017 labeled CSV.")
print("\nClass counts:\n", df["Label"].astype("string").str.strip().value_counts(dropna=False).to_string())
print("\nFirst 12 feature names:\n", "\n ".join(df.columns.drop("Label")[:12]))
print("\nFirst few rows (selected columns):")
preview = [column for column in ["Flow Duration", "Total Fwd Packets", "Flow Bytes/s", "Label"] if column in df.columns]
print(df[preview].head(5).to_string(index=False))
