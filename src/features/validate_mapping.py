
"""
Validate feature mapping against CIC-IDS2017 columns.

This checks feature names and mapping consistency.
It does NOT validate calculations or units.
"""

import csv
from collections import Counter
from pathlib import Path

from .feature_mapping import (
    CANDIDATE_FEATURES,
    EXCLUDED_FEATURES,
    LIVE_CONVERSIONS,
    REQUIRES_VALIDATION,
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    BASE_DIR / "data" / "Tuesday-WorkingHours.pcap_ISCX.csv"
)


def main():
    with DATASET_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        columns = [
            name.strip()
            for name in next(csv.reader(file))
        ]

    numerical_columns = [
        name for name in columns if name != "Label"
    ]

    counts = Counter(numerical_columns)

    duplicates = {
        name: count
        for name, count in counts.items()
        if count > 1
    }

    dataset_features = set(numerical_columns)

    mapped = set(CANDIDATE_FEATURES)
    excluded = set(EXCLUDED_FEATURES)

    unmapped = dataset_features - mapped - excluded
    unknown = (mapped | excluded) - dataset_features
    overlap = mapped & excluded
    invalid_conversions = set(LIVE_CONVERSIONS) - mapped
    invalid_validation = REQUIRES_VALIDATION - mapped

    print("FEATURE MAPPING VALIDATION")
    print("=" * 55)

    print(f"Numerical columns: {len(numerical_columns)}")
    print(f"Unique feature names: {len(dataset_features)}")
    print(f"Candidate mappings: {len(mapped)}")
    print(f"Excluded features: {len(excluded)}")

    print(f"\nDuplicate columns: {duplicates}")
    print(f"Unmapped features: {sorted(unmapped)}")
    print(f"Unknown features: {sorted(unknown)}")
    print(f"Mapped/excluded overlap: {sorted(overlap)}")
    print(f"Invalid conversions: {sorted(invalid_conversions)}")
    print(f"Invalid validation entries: {sorted(invalid_validation)}")

    problems = [
        unmapped,
        unknown,
        overlap,
        invalid_conversions,
        invalid_validation,
    ]

    print("\n" + "=" * 55)

    if any(problems):
        print("RESULT: FAILED")
        raise SystemExit(1)

    print("RESULT: PASSED")
    print("All dataset feature names are accounted for.")
    print("Feature calculations are NOT yet approved.")


if __name__ == "__main__":
    main()
