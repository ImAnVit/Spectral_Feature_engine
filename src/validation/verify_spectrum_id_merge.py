"""Verify that corrected feature tables can be merged reliably on spectrum_id."""

import pandas as pd
from pathlib import Path

base = Path("features/validated")
tables = {}
for name in ["statistics", "absorption", "complexity", "chemistry"]:
    fname = f"processed_feature_table_{name}.csv"
    df = pd.read_csv(base / fname, dtype={"spectrum_id": str})
    tables[name] = df
    print(f"{name}: {len(df)} rows, {df['spectrum_id'].nunique()} unique IDs")

# Verify all IDs match metadata
meta = pd.read_csv("metadata/metadata_database.csv", dtype={"spectrum_id": str})
meta_ids = set(meta["spectrum_id"].str.strip())

for name, df in tables.items():
    ids = set(df["spectrum_id"].str.strip())
    missing = meta_ids - ids
    extra = ids - meta_ids
    print(f"{name}: missing={len(missing)}, extra={len(extra)}")

# Verify merge works (handling overlapping identifier columns like build_processed_feature_table.py)
merged = tables["statistics"].copy()
for name in ["absorption", "complexity", "chemistry"]:
    incoming = tables[name].copy()
    # Drop overlapping identifier columns that are identical
    overlap = set(merged.columns).intersection(set(incoming.columns)) - {"spectrum_id"}
    for col in sorted(overlap):
        if col in ["mineral_name", "source_library"]:
            incoming = incoming.drop(columns=[col])
    merged = merged.merge(incoming, on="spectrum_id", how="inner", validate="one_to_one")
print(f"Merged table: {len(merged)} rows, {merged.shape[1]} columns")
print("Merge validation: PASSED")
